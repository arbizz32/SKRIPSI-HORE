"""
main.py
Main pipeline untuk LSTM forecasting dengan hyperparameter tuning
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Import custom modules
from database import connect_to_database, get_sales_data, save_results_to_db
from preprocessing import TimeSeriesPreprocessor
from lstm_model import LSTMForecaster
from hyperparameter_tuning import HyperparameterTuner
from utils import ResultSaver

class LSTMForecastPipeline:
    """Main pipeline untuk LSTM forecasting"""
    
    def __init__(self, n_splits: int = 5, output_dir: str = 'results'):
        """
        Inisialisasi pipeline
        
        Args:
            n_splits: Jumlah fold untuk K-Fold CV
            output_dir: Directory untuk menyimpan hasil
        """
        self.preprocessor = TimeSeriesPreprocessor()
        self.tuner = HyperparameterTuner(n_splits=n_splits)
        self.saver = ResultSaver(output_dir=output_dir)
        self.conn = None
        
    def connect_db(self):
        """Connect ke database"""
        self.conn = connect_to_database()
        return self.conn is not None
    
    def load_data(self):
        """Load data dari database"""
        if self.conn is None:
            print("✗ Belum terkoneksi ke database!")
            return None
        return get_sales_data(self.conn)
    
    def run_hyperparameter_tuning(self, 
                                  df: pd.DataFrame,
                                  gudang: str,
                                  material: str,
                                  max_combinations: int = 100) -> dict:
        """
        Menjalankan hyperparameter tuning
        
        Args:
            df: DataFrame raw data
            gudang: Nama gudang
            material: Nama material
            max_combinations: Maksimum kombinasi parameter
            
        Returns:
            best_params: Parameter terbaik
        """
        print(f"\n{'='*60}")
        print(f"🎯 Hyperparameter Tuning untuk: {gudang} - {material}")
        print(f"{'='*60}\n")
        
        # Prepare data
        df_prepared = self.preprocessor.prepare_data(df, gudang, material)
        
        if len(df_prepared) < 50:
            print(f"⚠ Data terlalu sedikit ({len(df_prepared)} baris), minimal 50 baris")
            return None
        
        print(f"📊 Total data points: {len(df_prepared)}")
        
        # Normalize data
        data = df_prepared['jumlah_terjual'].values
        normalized_data = self.preprocessor.normalize_data(data)
        
        # Run grid search
        best_params = self.tuner.grid_search(
            normalized_data, 
            max_combinations=max_combinations
        )
        
        # Get top 10 results
        top_results = self.tuner.get_top_n_results(10)
        
        # Save tuning results
        self.saver.save_tuning_results(
            self.tuner.results,
            best_params,
            gudang,
            material
        )
        
        # Print top 3 results
        print(f"\n📊 Top 3 Hasil Terbaik:")
        print(f"{'='*60}")
        for i, result in enumerate(top_results[:3], 1):
            print(f"\nRank {i}:")
            print(f"  MSE:  {result['mse']:.4f}")
            print(f"  MAE:  {result['mae']:.4f}")
            print(f"  MAPE: {result['mape']:.2f}%")
            print(f"  Params: {result['params']}")
        
        return best_params
    
    def train_final_model(self,
                         df: pd.DataFrame,
                         gudang: str,
                         material: str,
                         best_params: dict) -> tuple:
        """
        Training model final dengan parameter terbaik
        
        Args:
            df: DataFrame raw data
            gudang: Nama gudang
            material: Nama material
            best_params: Parameter terbaik dari tuning
            
        Returns:
            forecaster, df_prepared, normalized_data
        """
        print(f"\n{'='*60}")
        print(f"🎓 Training Final Model")
        print(f"{'='*60}\n")
        
        # Prepare data
        df_prepared = self.preprocessor.prepare_data(df, gudang, material)
        data = df_prepared['jumlah_terjual'].values
        normalized_data = self.preprocessor.normalize_data(data)
        
        # Create sequences
        X, y = self.preprocessor.create_sequences(
            normalized_data, 
            best_params['window_size']
        )
        
        # Split data
        X_train, X_test, y_train, y_test = self.preprocessor.split_data(X, y)
        
        # Build model
        forecaster = LSTMForecaster(window_size=best_params['window_size'])
        forecaster.build_model(
            lstm_units_1=best_params['lstm_units_1'],
            lstm_units_2=best_params['lstm_units_2'],
            dropout_rate=best_params['dropout_rate'],
            learning_rate=best_params['learning_rate']
        )
        
        # Train model
        print("⏳ Training model...")
        history = forecaster.train(
            X_train, y_train,
            X_test, y_test,
            epochs=best_params['epochs'],
            batch_size=best_params['batch_size'],
            patience=best_params['patience'],
            min_delta=best_params['min_delta'],
            verbose=1
        )
        
        print("✓ Training selesai!")
        
        return forecaster, df_prepared, normalized_data
    
    def make_predictions(self,
                        forecaster: LSTMForecaster,
                        df_prepared: pd.DataFrame,
                        normalized_data: np.ndarray,
                        best_params: dict,
                        n_future: int = 30) -> pd.DataFrame:
        """
        Membuat prediksi untuk n_future hari ke depan
        
        Args:
            forecaster: Trained LSTM model
            df_prepared: DataFrame prepared
            normalized_data: Data normalized
            best_params: Parameter terbaik
            n_future: Jumlah hari prediksi
            
        Returns:
            df_predictions: DataFrame berisi prediksi
        """
        print(f"\n📈 Membuat prediksi untuk {n_future} hari ke depan...")
        
        window_size = best_params['window_size']
        
        # Get last window for prediction
        last_window = normalized_data[-window_size:].reshape(1, window_size, 1)
        
        predictions = []
        current_window = last_window.copy()
        
        # Predict future values
        for i in range(n_future):
            pred = forecaster.predict(current_window)
            predictions.append(pred[0, 0])
            
            # Update window
            current_window = np.append(current_window[:, 1:, :], 
                                      pred.reshape(1, 1, 1), 
                                      axis=1)
        
        # Inverse transform predictions
        predictions = np.array(predictions).reshape(-1, 1)
        predictions_original = self.preprocessor.inverse_transform(predictions)
        
        # Create prediction dates
        last_date = df_prepared['tanggal'].max()
        prediction_dates = [last_date + timedelta(days=i+1) for i in range(n_future)]
        
        # Create DataFrame
        df_predictions = pd.DataFrame({
            'date': prediction_dates,
            'predicted_value': predictions_original.flatten()
        })
        
        print("✓ Prediksi selesai!")
        
        return df_predictions
    
    def evaluate_model(self,
                      forecaster: LSTMForecaster,
                      df_prepared: pd.DataFrame,
                      normalized_data: np.ndarray,
                      best_params: dict) -> dict:
        """
        Evaluasi model pada test set
        
        Args:
            forecaster: Trained model
            df_prepared: DataFrame prepared
            normalized_data: Normalized data
            best_params: Best parameters
            
        Returns:
            metrics: Dictionary metrics
        """
        print(f"\n📊 Evaluasi Model...")
        
        # Create sequences
        X, y = self.preprocessor.create_sequences(
            normalized_data,
            best_params['window_size']
        )
        
        # Split data
        _, X_test, _, y_test = self.preprocessor.split_data(X, y)
        
        # Predict on test set
        y_pred = forecaster.predict(X_test)
        
        # Inverse transform
        y_test_original = self.preprocessor.inverse_transform(y_test)
        y_pred_original = self.preprocessor.inverse_transform(y_pred)
        
        # Calculate metrics
        mse = np.mean((y_test_original - y_pred_original) ** 2)
        mae = np.mean(np.abs(y_test_original - y_pred_original))
        
        mask = y_test_original != 0
        if np.any(mask):
            mape = np.mean(np.abs((y_test_original[mask] - y_pred_original[mask]) / 
                                 y_test_original[mask])) * 100
        else:
            mape = float('inf')
        
        metrics = {
            'mse': float(mse),
            'mae': float(mae),
            'mape': float(mape)
        }
        
        print(f"\n📊 Hasil Evaluasi:")
        print(f"  MSE:  {mse:.4f}")
        print(f"  MAE:  {mae:.4f}")
        print(f"  MAPE: {mape:.2f}%")
        
        return metrics
    
    def run_full_pipeline(self,
                         gudang: str,
                         material: str,
                         max_combinations: int = 100,
                         n_future: int = 30):
        """
        Menjalankan full pipeline
        
        Args:
            gudang: Nama gudang
            material: Nama material
            max_combinations: Maksimum kombinasi parameter tuning
            n_future: Jumlah hari prediksi
        """
        print(f"\n{'='*60}")
        print(f"🚀 LSTM FORECASTING PIPELINE")
        print(f"{'='*60}\n")
        
        # 1. Connect to database
        if not self.connect_db():
            return
        
        # 2. Load data
        df = self.load_data()
        if df is None:
            return
        
        # 3. Hyperparameter tuning
        best_params = self.run_hyperparameter_tuning(
            df, gudang, material, max_combinations
        )
        
        if best_params is None:
            return
        
        # 4. Train final model
        forecaster, df_prepared, normalized_data = self.train_final_model(
            df, gudang, material, best_params
        )
        
        # 5. Evaluate model
        metrics = self.evaluate_model(
            forecaster, df_prepared, normalized_data, best_params
        )
        
        # 6. Make predictions
        df_predictions = self.make_predictions(
            forecaster, df_prepared, normalized_data, best_params, n_future
        )
        
        # 7. Save forecast results
        self.saver.save_forecast_results(
            df_predictions, metrics, best_params, gudang, material
        )
        
        # 8. Save to database (optional)
        # Prepare results for database
        df_for_db = df_predictions.copy()
        df_for_db['nama_gudang'] = gudang
        df_for_db['material'] = material
        df_for_db['forecast_date'] = df_for_db['date']
        df_for_db['actual_value'] = None  # belum ada actual
        df_for_db['mae'] = metrics['mae']
        df_for_db['mape'] = metrics['mape']
        df_for_db['mse'] = metrics['mse']
        df_for_db['best_params'] = str(best_params)
        
        save_results_to_db(self.conn, df_for_db)
        
        print(f"\n{'='*60}")
        print(f"✅ PIPELINE SELESAI!")
        print(f"{'='*60}\n")
        
        # Close connection
        if self.conn:
            self.conn.close()
            print("✓ Koneksi database ditutup")

# Example usage
if __name__ == "__main__":
    # Inisialisasi pipeline
    pipeline = LSTMForecastPipeline(n_splits=5, output_dir='results')
    
    # Run full pipeline untuk satu gudang-material
    pipeline.run_full_pipeline(
        gudang='BANJARNEGARA',  # Ganti dengan nama gudang yang sesuai
        material='SEMEN SM ZAK40KG',      # Ganti dengan nama material yang sesuai
        max_combinations=50,      # Batasi kombinasi untuk testing
        n_future=30               # Prediksi 30 hari ke depan
    )