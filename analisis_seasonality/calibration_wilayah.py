# 1. KONEKSI DATABASE

import psycopg2
import pandas as pd

def connect_to_database():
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

# 2. GET SALES DATA (Penjualan per gudang per produk)

def get_sales_data(conn):
    query = """
        SELECT 
            tanggal AS posting_date,
            nama_gudang,
            nama_produk AS material,
            jumlah_terjual
        FROM 
            public.penjualan_jateng2
        WHERE
            jumlah_terjual > 0
            AND tanggal IS NOT NULL
        ORDER BY tanggal
    """

    try:
        df = pd.read_sql(query, conn)
        df['posting_date'] = pd.to_datetime(df['posting_date'])
        print(f"✓ Data berhasil diambil: {len(df):,} baris
")
        return df
    except Exception as e:
        print(f"✗ Error query: {e}")
        return None

# LSTM Forecasting for Wilayah and Gudang (Jawa Tengah 1)
# ---------------------------------------------------------
# Pipeline: preprocessing, sequence generator, model builder, training, k-fold time series

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import TimeSeriesSplit
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import EarlyStopping
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------------
# contoh data
# tanggal | gudang | produk | jumlah_terjual | wilayah

data = pd.DataFrame({
    'tanggal': ["2025-01-18"]*6,
    'gudang': ["JEPARA"]*6,
    'produk': ["ATAP FIBER STARFLEX", "MORTAR MORTAR INDO", "SEMEN SG ZAK 40KG", 
               "SEMEN SG ZAK 50KG", "SEMEN SM ZAK40KG", "SEMEN SM ZAK 50KG"],
    'jumlah_terjual': [343, 15, 100, 1276, 300, 260],
    'wilayah': ["JAWA TENGAH 1"]*6
})

data['tanggal'] = pd.to_datetime(data['tanggal'])

# ---------------------------------------------------------
# === MODEL KHUSUS WILAYAH JAWA TENGAH 2 ===
# Bagian ini hanya fokus pada kalibrasi wilayah tanpa gudang

# 5. FUNGSI BANGUN MODEL
# ---------------------------------------------------------
def build_lstm(input_shape):
    model = Sequential()
    model.add(LSTM(64, activation='tanh', return_sequences=False, input_shape=input_shape))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mse')
    return model

# ---------------------------------------------------------
# 6. PIPELINE TRAINING + K-FOLD
# ---------------------------------------------------------
def train_kfold(df, lookback=7, n_splits=3, title="MODEL"):
    df = df.sort_values('tanggal')
    values = df['jumlah_terjual'].values.reshape(-1,1)

    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(values)

    X, y = make_window(scaled, lookback)
    X = X.reshape((X.shape[0], X.shape[1], 1))

    tscv = TimeSeriesSplit(n_splits=n_splits)

    fold = 1
    results = []

    for train_idx, test_idx in tscv.split(X):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        model = build_lstm((lookback,1))
        es = EarlyStopping(patience=10, restore_best_weights=True)

        model.fit(X_train, y_train, epochs=50, verbose=0, callbacks=[es])

        pred = model.predict(X_test)
        test_loss = np.mean((y_test - pred)**2)

        results.append(test_loss)

        print(f"Fold {fold} - MSE: {test_loss}")
        fold += 1

    print(f"\n===== RESULT {title} =====")
    print(f"Rata-rata MSE: {np.mean(results)}")
    print(f"Std MSE: {np.std(results)}\n")

# ---------------------------------------------------------
# 7. TRAIN MODEL WILAYAH JAWA TENGAH 2 SAJA
# ---------------------------------------------------------
print("\n=== KALIBRASI WILAYAH JAWA TENGAH 2 ===")
calibrate_lstm_wilayah_jateng2(data, wilayah_name="JAWA TENGAH 2")

# 4. K-FOLD CALIBRATION SETUP (TimeSeriesSplit)

from sklearn.model_selection import TimeSeriesSplit

# Fungsi untuk K-Fold khusus time series

def create_timeseries_folds(df, n_splits=5):
    tscv = TimeSeriesSplit(n_splits=n_splits)
    folds = []

    for train_index, test_index in tscv.split(df):
        train_df = df.iloc[train_index]
        test_df = df.iloc[test_index]
        folds.append((train_df, test_df))

    print(f"✓ Total fold dibuat: {n_splits}")
    return folds

# 5. FUNGSI KALIBRASI LSTM UNTUK WILAYAH JATENG 2

import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import EarlyStopping

# Membuat sequence untuk LSTM

def create_sequences(data, seq_len=30):
    X, y = [], []
    for i in range(len(data) - seq_len):
        X.append(data[i:i + seq_len])
        y.append(data[i + seq_len])
    return np.array(X), np.array(y)

# Fungsi kalibrasi LSTM untuk wilayah JAWA TENGAH 2

def calibrate_lstm_wilayah_jateng2(df, wilayah_name="JAWA TENGAH 2", n_splits=5, seq_len=30):
    print(f"
=== KALIBRASI MODEL LSTM UNTUK WILAYAH: {wilayah_name} ===")

    wilayah_df = df[df['wilayah'] == wilayah_name].copy()
    wilayah_df = wilayah_df.groupby('posting_date')['jumlah_terjual'].sum().reset_index()

    print(f"Total data wilayah: {len(wilayah_df)} baris")

    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(wilayah_df[['jumlah_terjual']])

    folds = create_timeseries_folds(wilayah_df, n_splits=n_splits)

    fold_results = []

    for i, (train_df, test_df) in enumerate(folds):
        print(f"--- Fold {i+1} ---")

        train_scaled = scaler.fit_transform(train_df[['jumlah_terjual']])
        test_scaled = scaler.transform(test_df[['jumlah_terjual']])

        X_train, y_train = create_sequences(train_scaled, seq_len)
        X_test, y_test = create_sequences(test_scaled, seq_len)

        X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
        X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

        model = Sequential([
            LSTM(64, return_sequences=False, activation='tanh'),
            Dense(1)
        ])

        model.compile(optimizer='adam', loss='mse')

        es = EarlyStopping(monitor='loss', patience=5, restore_best_weights=True)

        model.fit(X_train, y_train, epochs=50, batch_size=16, verbose=0, callbacks=[es])

        preds = model.predict(X_test)
        preds_inv = scaler.inverse_transform(preds)
        actual_inv = scaler.inverse_transform(y_test)

        mape = np.mean(np.abs((actual_inv - preds_inv) / actual_inv)) * 100
        fold_results.append(mape)

        print(f"MAPE Fold {i+1}: {mape:.2f}%")

    print(f"=== HASIL AKHIR KALIBRASI WILAYAH {wilayah_name} ===")
    print(f"Rata-rata MAPE: {np.mean(fold_results):.2f}%")
    return fold_results
