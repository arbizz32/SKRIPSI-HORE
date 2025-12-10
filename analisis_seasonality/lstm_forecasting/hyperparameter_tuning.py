"""
hyperparameter_tuning.py
Module untuk kalibrasi hyperparameter dengan K-Fold CV
"""

import numpy as np
from sklearn.model_selection import TimeSeriesSplit
from itertools import product
from typing import Dict, List, Tuple
from lstm_model import LSTMForecaster
from preprocessing import TimeSeriesPreprocessor
import warnings
warnings.filterwarnings('ignore')

class HyperparameterTuner:
    """Class untuk tuning hyperparameter LSTM"""
    
    def __init__(self, n_splits: int = 5):
        """
        Inisialisasi tuner
        
        Args:
            n_splits: Jumlah fold untuk K-Fold CV
        """
        self.n_splits = n_splits
        self.tscv = TimeSeriesSplit(n_splits=n_splits)
        self.best_params = None
        self.best_score = float('inf')
        self.results = []
        
    def define_param_grid(self) -> Dict[str, List]:
        """
        Definisi parameter grid untuk search
        
        Returns:
            param_grid: Dictionary parameter
        """
        param_grid = {
            'window_size': [7],
            'epochs': [150],
            'learning_rate': [0.001, 0.0001],
            'batch_size': [16],
            'lstm_units_1': [50],
            'lstm_units_2': [25],
            'dropout_rate': [0.1],
            'patience': [10],
            'min_delta': [0.0001]
        }
        return param_grid
    
    def calculate_metrics(self, y_true: np.ndarray, 
                         y_pred: np.ndarray) -> Tuple[float, float, float]:
        """
        Menghitung metrics evaluasi
        
        Args:
            y_true: Nilai aktual
            y_pred: Nilai prediksi
            
        Returns:
            mse, mae, mape: Metrics
        """
        mse = np.mean((y_true - y_pred) ** 2)
        mae = np.mean(np.abs(y_true - y_pred))
        
        # MAPE dengan handling zero values
        mask = y_true != 0
        if np.any(mask):
            mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
        else:
            mape = float('inf')
        
        return mse, mae, mape
    
    def cross_validate(self, 
                      data: np.ndarray,
                      params: Dict) -> Tuple[float, float, float]:
        """
        Cross validation dengan TimeSeriesSplit
        
        Args:
            data: Data time series yang sudah dinormalisasi
            params: Dictionary parameter untuk model
            
        Returns:
            avg_mse, avg_mae, avg_mape: Average metrics dari CV
        """
        preprocessor = TimeSeriesPreprocessor()
        window_size = params['window_size']
        
        # Create sequences
        X, y = preprocessor.create_sequences(data, window_size)
        
        if len(X) < self.n_splits + 1:
            return float('inf'), float('inf'), float('inf')
        
        mse_scores = []
        mae_scores = []
        mape_scores = []
        
        # K-Fold Cross Validation
        for train_idx, val_idx in self.tscv.split(X):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            # Build and train model
            forecaster = LSTMForecaster(window_size=window_size)
            forecaster.build_model(
                lstm_units_1=params['lstm_units_1'],
                lstm_units_2=params['lstm_units_2'],
                dropout_rate=params['dropout_rate'],
                learning_rate=params['learning_rate']
            )
            
            forecaster.train(
                X_train, y_train,
                X_val, y_val,
                epochs=params['epochs'],
                batch_size=params['batch_size'],
                patience=params['patience'],
                min_delta=params['min_delta'],
                verbose=0
            )
            
            # Predict and evaluate
            y_pred = forecaster.predict(X_val)
            mse, mae, mape = self.calculate_metrics(y_val, y_pred)
            
            mse_scores.append(mse)
            mae_scores.append(mae)
            mape_scores.append(mape)
        
        return np.mean(mse_scores), np.mean(mae_scores), np.mean(mape_scores)
    
    def grid_search(self, data: np.ndarray, 
                   param_grid: Dict = None,
                   max_combinations: int = 100) -> Dict:
        """
        Grid search untuk mencari hyperparameter terbaik
        
        Args:
            data: Data time series normalized
            param_grid: Parameter grid (optional)
            max_combinations: Maksimum kombinasi yang akan dicoba
            
        Returns:
            best_params: Dictionary parameter terbaik
        """
        if param_grid is None:
            param_grid = self.define_param_grid()
        
        # Generate all combinations
        keys = param_grid.keys()
        values = param_grid.values()
        param_combinations = [dict(zip(keys, v)) for v in product(*values)]
        
        # Limit combinations jika terlalu banyak
        if len(param_combinations) > max_combinations:
            print(f"⚠ Total kombinasi: {len(param_combinations)}, dibatasi ke {max_combinations}")
            np.random.seed(42)
            indices = np.random.choice(len(param_combinations), max_combinations, replace=False)
            param_combinations = [param_combinations[i] for i in indices]
        
        print(f"🔍 Memulai grid search dengan {len(param_combinations)} kombinasi parameter...")
        
        # Search
        for i, params in enumerate(param_combinations, 1):
            print(f"\r⏳ Progress: {i}/{len(param_combinations)} kombinasi...", end='')
            
            avg_mse, avg_mae, avg_mape = self.cross_validate(data, params)
            
            result = {
                'params': params.copy(),
                'mse': avg_mse,
                'mae': avg_mae,
                'mape': avg_mape
            }
            self.results.append(result)
            
            # Update best params berdasarkan MSE
            if avg_mse < self.best_score:
                self.best_score = avg_mse
                self.best_params = params.copy()
        
        print("\n✓ Grid search selesai!")
        print(f"\n📊 Best MSE: {self.best_score:.4f}")
        print(f"📊 Best Parameters: {self.best_params}")
        
        return self.best_params
    
    def get_top_n_results(self, n: int = 10) -> List[Dict]:
        """
        Mendapatkan top N hasil terbaik
        
        Args:
            n: Jumlah top results
            
        Returns:
            top_results: List dictionary hasil terbaik
        """
        sorted_results = sorted(self.results, key=lambda x: x['mse'])
        return sorted_results[:n]