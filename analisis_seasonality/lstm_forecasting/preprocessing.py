"""
preprocessing.py
Module untuk preprocessing data time series
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from typing import Tuple, List

class TimeSeriesPreprocessor:
    """Class untuk preprocessing data time series"""
    
    def __init__(self):
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        
    def prepare_data(self, df: pd.DataFrame, 
                    gudang: str, 
                    material: str) -> pd.DataFrame:
        """
        Mempersiapkan data untuk satu kombinasi gudang-material
        
        Args:
            df: DataFrame raw data
            gudang: Nama gudang
            material: Nama material/produk
            
        Returns:
            df_filtered: DataFrame yang sudah difilter dan diagregasi
        """
        # Filter data
        df_filtered = df[
            (df['nama_gudang'] == gudang) & 
            (df['material'] == material)
        ].copy()
        
        # Agregasi per hari
        df_filtered = df_filtered.groupby('posting_date').agg({
            'jumlah_terjual': 'sum'
        }).reset_index()
        
        # Sort by date
        df_filtered = df_filtered.sort_values('posting_date')
        
        return df_filtered
    
    def create_sequences(self, data: np.ndarray, 
                        window_size: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Membuat sequences untuk LSTM
        
        Args:
            data: Array data yang sudah dinormalisasi
            window_size: Ukuran window untuk sequence
            
        Returns:
            X, y: Input sequences dan target values
        """
        X, y = [], []
        
        for i in range(len(data) - window_size):
            X.append(data[i:i + window_size])
            y.append(data[i + window_size])
        
        return np.array(X), np.array(y)
    
    def normalize_data(self, data: np.ndarray) -> np.ndarray:
        """
        Normalisasi data menggunakan MinMaxScaler
        
        Args:
            data: Array data asli
            
        Returns:
            normalized_data: Array data yang sudah dinormalisasi
        """
        return self.scaler.fit_transform(data.reshape(-1, 1))
    
    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        """
        Kembalikan data ke skala asli
        
        Args:
            data: Array data yang dinormalisasi
            
        Returns:
            original_scale_data: Data dalam skala asli
        """
        return self.scaler.inverse_transform(data.reshape(-1, 1))
    
    def split_data(self, X: np.ndarray, y: np.ndarray, 
                   test_size: float = 0.2) -> Tuple[np.ndarray, ...]:
        """
        Split data menjadi train dan test
        
        Args:
            X: Input sequences
            y: Target values
            test_size: Proporsi data test
            
        Returns:
            X_train, X_test, y_train, y_test
        """
        split_idx = int(len(X) * (1 - test_size))
        
        X_train = X[:split_idx]
        X_test = X[split_idx:]
        y_train = y[:split_idx]
        y_test = y[split_idx:]
        
        return X_train, X_test, y_train, y_test