import pandas as pd
import numpy as np
import psycopg2
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import RobustScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2

import matplotlib.pyplot as plt

# ============================================================================
# DATABASE CONNECTION
# ============================================================================

def connect_to_database():
    """Membuat koneksi ke PostgreSQL database"""
    try:
        conn = psycopg2.connect(
            host="localhost",
            port="5433",
            database="arm_db",
            user="admin",
            password="admin"
        )
        print("✓ Koneksi database berhasil!")
        return conn
    except Exception as e:
        print(f"✗ Error koneksi database: {e}")
        return None

def load_data_from_db(conn):
    """Load data dari database"""
    query = """
    SELECT tanggal, nama_gudang, nama_wilayah, nama_produk, jumlah_terjual
    FROM public.penjualan_harian_semen
    ORDER BY tanggal
    """
    try:
        df = pd.read_sql(query, conn)
        print(f"✓ Data berhasil dimuat: {len(df)} baris")
        return df
    except Exception as e:
        print(f"✗ Error loading data: {e}")
        return None

# ============================================================================
# DATA PREPROCESSING
# ============================================================================

def analyze_data(df):
    """Analisis data"""
    print("\n" + "="*70)
    print("ANALISIS DATA")
    print("="*70)
    
    df['tanggal'] = pd.to_datetime(df['tanggal'])
    
    print(f"\nTotal Records: {len(df):,}")
    print(f"Rentang Tanggal: {df['tanggal'].min()} s/d {df['tanggal'].max()}")
    print(f"Jumlah Hari Unik: {df['tanggal'].nunique()}")
    print(f"Total Penjualan: {df['jumlah_terjual'].sum():,.2f}")
    print(f"Rata-rata: {df['jumlah_terjual'].mean():,.2f}")
    print(f"Std Dev: {df['jumlah_terjual'].std():,.2f}")
    
    df_daily = df.groupby('tanggal').agg({'jumlah_terjual': 'sum'}).reset_index()
    print(f"\nSetelah Agregasi Harian: {len(df_daily)} hari")
    
    return df_daily

def preprocess_data(df):
    """Preprocessing data"""
    print("\n=== PREPROCESSING DATA ===")
    
    df['tanggal'] = pd.to_datetime(df['tanggal'])
    df_daily = df.groupby('tanggal').agg({'jumlah_terjual': 'sum'}).reset_index()
    df_daily = df_daily.sort_values('tanggal').reset_index(drop=True)
    
    # Fill missing dates
    date_range = pd.date_range(start=df_daily['tanggal'].min(), 
                                end=df_daily['tanggal'].max(), freq='D')
    df_complete = pd.DataFrame({'tanggal': date_range})
    df_daily = df_complete.merge(df_daily, on='tanggal', how='left')
    df_daily['jumlah_terjual'].fillna(0, inplace=True)
    
    # Time features
    df_daily['hari_dalam_minggu'] = df_daily['tanggal'].dt.dayofweek
    df_daily['bulan'] = df_daily['tanggal'].dt.month
    
    # Lag features
    for lag in [1, 7]:
        df_daily[f'lag_{lag}'] = df_daily['jumlah_terjual'].shift(lag)
    
    # Rolling mean
    df_daily['rolling_mean_7'] = df_daily['jumlah_terjual'].rolling(window=7).mean()
    
    df_daily = df_daily.dropna().reset_index(drop=True)
    
    print(f"✓ Data selesai: {len(df_daily)} hari")
    return df_daily

def create_sequences(data, window_size):
    """Membuat sequences untuk LSTM"""
    X, y = [], []
    for i in range(len(data) - window_size):
        X.append(data[i:i + window_size])
        y.append(data[i + window_size, 0])
    return np.array(X), np.array(y)

def prepare_data_for_model(df, window_size=7, test_size=0.2):
    """Prepare data untuk training"""
    print(f"\n=== PREPARING DATA (Window: {window_size}) ===")
    
    feature_cols = ['jumlah_terjual', 'hari_dalam_minggu', 'bulan', 
                    'lag_1', 'lag_7', 'rolling_mean_7']
    data = df[feature_cols].values
    
    scaler = RobustScaler()
    data_scaled = scaler.fit_transform(data)
    
    X, y = create_sequences(data_scaled, window_size)
    
    split_idx = int(len(X) * (1 - test_size))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    print(f"✓ Train: {len(X_train)}, Test: {len(X_test)}")
    
    target_scaler = RobustScaler()
    target_scaler.fit(df[['jumlah_terjual']].values)
    
    return X_train, X_test, y_train, y_test, scaler, target_scaler

# ============================================================================
# MODEL
# ============================================================================

def build_lstm_model(input_shape, learning_rate=0.001):
    """Build LSTM model"""
    model = Sequential([
        LSTM(32, activation='tanh', return_sequences=True, 
             input_shape=input_shape, kernel_regularizer=l2(0.01)),
        Dropout(0.3),
        LSTM(16, activation='tanh', kernel_regularizer=l2(0.01)),
        Dropout(0.3),
        Dense(8, activation='relu'),
        Dense(1)
    ])
    
    optimizer = Adam(learning_rate=learning_rate, clipnorm=1.0)
    model.compile(optimizer=optimizer, loss='huber', metrics=['mae'])
    return model

def train_model(X_train, X_test, y_train, y_test, 
                batch_size=32, learning_rate=0.001, 
                epochs=100, patience=20, min_delta=0.001):
    """Train model"""
    
    print(f"\n{'='*60}")
    print(f"TRAINING - Batch: {batch_size}, LR: {learning_rate}")
    print(f"{'='*60}")
    
    model = build_lstm_model(
        input_shape=(X_train.shape[1], X_train.shape[2]),
        learning_rate=learning_rate
    )
    
    early_stop = EarlyStopping(
        monitor='val_loss', patience=patience, 
        min_delta=min_delta, restore_best_weights=True, verbose=1
    )
    
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss', factor=0.5, 
        patience=patience//2, min_lr=1e-7, verbose=1
    )
    
    history = model.fit(
        X_train, y_train,
        batch_size=batch_size,
        epochs=epochs,
        validation_data=(X_test, y_test),
        callbacks=[early_stop, reduce_lr],
        verbose=1
    )
    
    return model, history

def evaluate_model(model, X_test, y_test, target_scaler):
    """Evaluate model with improved metrics"""
    print("\n=== EVALUASI MODEL ===")
    
    y_pred_scaled = model.predict(X_test, verbose=0).flatten()
    
    y_test_original = target_scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
    y_pred_original = target_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
    y_pred_original = np.maximum(y_pred_original, 0)
    
    mae = mean_absolute_error(y_test_original, y_pred_original)
    rmse = np.sqrt(mean_squared_error(y_test_original, y_pred_original))
    r2 = r2_score(y_test_original, y_pred_original)
    
    # MAPE with threshold to avoid extreme values
    threshold = np.percentile(y_test_original, 10)  # Ignore bottom 10%
    mask = y_test_original > threshold
    
    if mask.sum() > 0:
        mape = np.mean(np.abs((y_test_original[mask] - y_pred_original[mask]) / 
                              y_test_original[mask])) * 100
    else:
        mape = 999
    
    # Alternative accuracy: based on R²
    accuracy_r2 = r2 * 100
    accuracy_mape = max(-999, 100 - mape)
    
    # Weighted accuracy (prioritas R²)
    accuracy = (accuracy_r2 * 0.7) + (accuracy_mape * 0.3) if accuracy_mape > 0 else accuracy_r2
    
    print(f"MAE: {mae:,.2f}")
    print(f"RMSE: {rmse:,.2f}")
    print(f"R² Score: {r2:.4f} ({accuracy_r2:.2f}%)")
    print(f"MAPE (filtered): {mape:.2f}%")
    print(f"{'✓' if accuracy > 50 else '⚠️'} AKURASI OVERALL: {accuracy:.2f}%")
    
    # Mean Percentage Error (bukan absolute)
    mpe = np.mean((y_test_original[mask] - y_pred_original[mask]) / y_test_original[mask]) * 100
    print(f"MPE (bias): {mpe:.2f}% {'(overpredict)' if mpe < 0 else '(underpredict)'}")
    
    return {
        'mae': mae, 'rmse': rmse, 'r2': r2, 
        'mape': mape, 'accuracy': accuracy,
        'y_test': y_test_original, 'y_pred': y_pred_original
    }

# ============================================================================
# GRID SEARCH
# ============================================================================

def grid_search(X_train, X_test, y_train, y_test, target_scaler):
    """Grid search hyperparameters"""
    
    print("\n" + "="*70)
    print("HYPERPARAMETER GRID SEARCH")
    print("="*70)
    
    param_grid = {
        'batch_size': [64, 128, 256],
        'learning_rate': [0.001, 0.0005],
        'patience': [5, 10, 15],
        'min_delta': [ 0.0001]
    }
    
    results = []
    best_accuracy = -999999
    best_params = None
    best_model = None
    best_metrics = None
    
    total = len(param_grid['batch_size']) * len(param_grid['learning_rate']) * \
            len(param_grid['patience']) * len(param_grid['min_delta'])
    
    print(f"\nTotal kombinasi: {total}\n")
    
    iteration = 0
    
    for bs in param_grid['batch_size']:
        for lr in param_grid['learning_rate']:
            for p in param_grid['patience']:
                for md in param_grid['min_delta']:
                    iteration += 1
                    print(f"\n{'='*70}")
                    print(f"Iterasi {iteration}/{total}")
                    print(f"{'='*70}")
                    
                    try:
                        model, history = train_model(
                            X_train, X_test, y_train, y_test,
                            batch_size=bs, learning_rate=lr,
                            epochs=150, patience=p, min_delta=md
                        )
                        
                        metrics = evaluate_model(model, X_test, y_test, target_scaler)
                        
                        result = {
                            'batch_size': bs, 'learning_rate': lr,
                            'patience': p, 'min_delta': md,
                            'accuracy': metrics['accuracy'],
                            'mae': metrics['mae'], 'rmse': metrics['rmse'],
                            'r2': metrics['r2'], 'mape': metrics['mape']
                        }
                        results.append(result)
                        
                        if metrics['accuracy'] > best_accuracy:
                            best_accuracy = metrics['accuracy']
                            best_params = result.copy()
                            best_model = model
                            best_metrics = metrics
                        
                        print(f"✓ Selesai - Accuracy: {metrics['accuracy']:.2f}%")
                        
                    except Exception as e:
                        print(f"✗ Error: {e}")
                        continue
    
    # Print hasil
    if len(results) > 0:
        df_results = pd.DataFrame(results)
        df_results = df_results.sort_values('accuracy', ascending=False)
        
        print("\n" + "="*70)
        print("GRID SEARCH SELESAI!")
        print("="*70)
        print("\nTOP 5 KOMBINASI:")
        print(df_results.head().to_string(index=False))
        
        if best_params is not None:
            print("\n" + "="*70)
            print("BEST HYPERPARAMETERS:")
            print("="*70)
            for key, value in best_params.items():
                print(f"{key}: {value}")
        
        df_results.to_csv('hyperparameter_results.csv', index=False)
        print("\n✓ Saved to 'hyperparameter_results.csv'")
        
        return best_model, best_params, df_results, best_metrics
    else:
        print("\n✗ Tidak ada hasil!")
        return None, None, None, None

# ============================================================================
# VISUALIZATION
# ============================================================================

def plot_history(history):
    """Plot training history"""
    fig, ax = plt.subplots(1, 2, figsize=(15, 5))
    
    ax[0].plot(history.history['loss'], label='Train')
    ax[0].plot(history.history['val_loss'], label='Val')
    ax[0].set_title('Loss')
    ax[0].legend()
    ax[0].grid(True)
    
    ax[1].plot(history.history['mae'], label='Train')
    ax[1].plot(history.history['val_mae'], label='Val')
    ax[1].set_title('MAE')
    ax[1].legend()
    ax[1].grid(True)
    
    plt.tight_layout()
    plt.show()

def plot_predictions(y_test, y_pred):
    """Plot predictions with detailed analysis"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    
    # 1. Time series comparison
    axes[0, 0].plot(y_test, label='Actual', marker='o', markersize=3, linewidth=2)
    axes[0, 0].plot(y_pred, label='Predicted', marker='x', markersize=3, linewidth=2)
    axes[0, 0].set_title('Actual vs Predicted Sales', fontsize=12, fontweight='bold')
    axes[0, 0].set_xlabel('Time Steps')
    axes[0, 0].set_ylabel('Sales')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Scatter plot
    axes[0, 1].scatter(y_test, y_pred, alpha=0.5, s=30)
    max_val = max(y_test.max(), y_pred.max())
    axes[0, 1].plot([0, max_val], [0, max_val], 'r--', lw=2, label='Perfect Prediction')
    axes[0, 1].set_xlabel('Actual Sales')
    axes[0, 1].set_ylabel('Predicted Sales')
    axes[0, 1].set_title('Prediction Scatter Plot', fontsize=12, fontweight='bold')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Error distribution
    errors = y_pred - y_test
    axes[1, 0].hist(errors, bins=30, edgecolor='black', alpha=0.7)
    axes[1, 0].axvline(x=0, color='r', linestyle='--', linewidth=2, label='Zero Error')
    axes[1, 0].set_xlabel('Prediction Error')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].set_title('Error Distribution', fontsize=12, fontweight='bold')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Percentage error
    pct_errors = ((y_pred - y_test) / y_test) * 100
    pct_errors = np.clip(pct_errors, -100, 100)  # Clip extreme values
    axes[1, 1].plot(pct_errors, marker='o', markersize=3, linewidth=1)
    axes[1, 1].axhline(y=0, color='r', linestyle='--', linewidth=2)
    axes[1, 1].set_xlabel('Time Steps')
    axes[1, 1].set_ylabel('Percentage Error (%)')
    axes[1, 1].set_title('Percentage Error Over Time', fontsize=12, fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # Print statistics
    print("\n" + "="*70)
    print("PREDICTION STATISTICS")
    print("="*70)
    print(f"Mean Error: {errors.mean():,.2f}")
    print(f"Std Error: {errors.std():,.2f}")
    print(f"Max Overpredict: {errors.max():,.2f}")
    print(f"Max Underpredict: {errors.min():,.2f}")
    print(f"Mean Absolute % Error: {np.abs(pct_errors).mean():.2f}%")
    print(f"Within ±20% accuracy: {(np.abs(pct_errors) <= 20).sum() / len(pct_errors) * 100:.1f}%")
    print(f"Within ±50% accuracy: {(np.abs(pct_errors) <= 50).sum() / len(pct_errors) * 100:.1f}%")

# ============================================================================
# MAIN
# ============================================================================

def main():
    """Main function"""
    
    print("\n" + "="*70)
    print("PREDIKSI PENJUALAN SEMEN - HYPERPARAMETER TUNING")
    print("="*70)
    
    # Connect & load
    conn = connect_to_database()
    if conn is None:
        return
    
    df = load_data_from_db(conn)
    conn.close()
    
    if df is None or len(df) == 0:
        print("✗ Data kosong!")
        return
    
    # Analyze & preprocess
    df_daily = analyze_data(df)
    df_processed = preprocess_data(df)
    
    # Prepare data
    window_size = 7
    X_train, X_test, y_train, y_test, scaler, target_scaler = prepare_data_for_model(
        df_processed, window_size=window_size, test_size=0.2
    )
    
    # Choose mode
    print("\n" + "="*70)
    print("PILIH MODE:")
    print("1. Quick Test")
    print("2. Grid Search")
    print("="*70)
    
    mode = input("\nPilih (1/2): ").strip()
    
    if mode == "1":
        print("\n=== QUICK TEST ===")
        model, history = train_model(
            X_train, X_test, y_train, y_test,
            batch_size=32, learning_rate=0.001,
            epochs=150, patience=20, min_delta=0.001
        )
        
        metrics = evaluate_model(model, X_test, y_test, target_scaler)
        plot_history(history)
        plot_predictions(metrics['y_test'], metrics['y_pred'])
        
    elif mode == "2":
        print("\n=== GRID SEARCH ===")
        best_model, best_params, results_df, best_metrics = grid_search(
            X_train, X_test, y_train, y_test, target_scaler
        )
        
        if best_metrics is not None:
            plot_predictions(best_metrics['y_test'], best_metrics['y_pred'])
        else:
            print("\n⚠️  Tidak ada model yang bagus. Coba:")
            print("   1. Periksa kualitas data")
            print("   2. Kurangi window_size ke 3 atau 5")
            print("   3. Tambah lebih banyak data training")
    else:
        print("✗ Pilihan tidak valid!")
    
    print("\n" + "="*70)
    print("SELESAI!")
    print("="*70)

if __name__ == "__main__":
    main()