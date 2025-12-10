"""
lstm_model.py
Module untuk arsitektur LSTM model
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from typing import Dict

class LSTMForecaster:
    """Class untuk model LSTM forecasting"""
    
    def __init__(self, window_size: int):
        """
        Inisialisasi LSTM Forecaster
        
        Args:
            window_size: Ukuran window input
        """
        self.window_size = window_size
        self.model = None
        
    def build_model(self, 
                   lstm_units_1: int = 50,
                   lstm_units_2: int = 50,
                   dropout_rate: float = 0.2,
                   learning_rate: float = 0.001) -> Sequential:
        """
        Membangun arsitektur LSTM model
        
        Args:
            lstm_units_1: Jumlah units LSTM layer pertama
            lstm_units_2: Jumlah units LSTM layer kedua
            dropout_rate: Dropout rate
            learning_rate: Learning rate optimizer
            
        Returns:
            model: Compiled Keras model
        """
        model = Sequential([
            LSTM(lstm_units_1, 
                 return_sequences=True, 
                 input_shape=(self.window_size, 1)),
            Dropout(dropout_rate),
            
            LSTM(lstm_units_2, return_sequences=False),
            Dropout(dropout_rate),
            
            Dense(25, activation='relu'),
            Dense(1)
        ])
        
        optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
        model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])
        
        self.model = model
        return model
    
    def train(self, 
             X_train, y_train,
             X_val, y_val,
             epochs: int = 100,
             batch_size: int = 32,
             patience: int = 10,
             min_delta: float = 0.0001,
             verbose: int = 0):
        """
        Training model dengan early stopping
        
        Args:
            X_train: Training input
            y_train: Training target
            X_val: Validation input
            y_val: Validation target
            epochs: Maksimum epochs
            batch_size: Batch size
            patience: Early stopping patience
            min_delta: Minimum perubahan untuk early stopping
            verbose: Verbosity level
            
        Returns:
            history: Training history
        """
        early_stop = EarlyStopping(
            monitor='val_loss',
            patience=patience,
            min_delta=min_delta,
            restore_best_weights=True,
            verbose=verbose
        )
        
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stop],
            verbose=verbose
        )
        
        return history
    
    def predict(self, X):
        """
        Melakukan prediksi
        
        Args:
            X: Input data
            
        Returns:
            predictions: Hasil prediksi
        """
        return self.model.predict(X, verbose=0)
    
    def evaluate(self, X, y):
        """
        Evaluasi model
        
        Args:
            X: Input data
            y: Target data
            
        Returns:
            loss, mae: Loss dan MAE
        """
        return self.model.evaluate(X, y, verbose=0)