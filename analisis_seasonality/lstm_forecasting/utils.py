"""
utils.py
Module untuk utility functions (save/load results)
"""

import json
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Tuple, List, Dict, Optional


class ResultSaver:
    """Class untuk menyimpan hasil forecasting"""
    
    def __init__(self, output_dir: str = 'results'):
        """
        Inisialisasi result saver
        
        Args:
            output_dir: Directory untuk menyimpan hasil
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def save_to_json(self, data: Dict, filename: str) -> str:
        """
        Simpan data ke JSON file
        
        Args:
            data: Dictionary data
            filename: Nama file
            
        Returns:
            filepath: Path file yang disimpan
        """
        filepath = self.output_dir / filename
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=4, ensure_ascii=False, default=str)
        
        print(f"✓ Hasil disimpan ke JSON: {filepath}")
        return str(filepath)
    
    def save_to_csv(self, df: pd.DataFrame, filename: str) -> str:
        """
        Simpan DataFrame ke CSV file
        
        Args:
            df: DataFrame
            filename: Nama file
            
        Returns:
            filepath: Path file yang disimpan
        """
        filepath = self.output_dir / filename
        df.to_csv(filepath, index=False, encoding='utf-8')
        
        print(f"✓ Hasil disimpan ke CSV: {filepath}")
        return str(filepath)
    
    def save_tuning_results(self, 
                           results: List[Dict],
                           best_params: Dict,
                           gudang: str,
                           material: str) -> Tuple[str, str]:
        """
        Simpan hasil tuning hyperparameter
        
        Args:
            results: List hasil tuning
            best_params: Parameter terbaik
            gudang: Nama gudang
            material: Nama material
            
        Returns:
            json_path, csv_path: Path file yang disimpan
        """
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # Prepare data untuk JSON
        json_data = {
            'gudang': gudang,
            'material': material,
            'timestamp': timestamp,
            'best_params': best_params,
            'top_10_results': results[:10]
        }
        
        # Prepare data untuk CSV
        df_results = pd.DataFrame([
            {
                **r['params'],
                'mse': r['mse'],
                'mae': r['mae'],
                'mape': r['mape']
            }
            for r in results
        ])
        
        # Add metadata columns
        df_results['gudang'] = gudang
        df_results['material'] = material
        df_results['timestamp'] = timestamp
        
        # Sort by MSE
        df_results = df_results.sort_values('mse').reset_index(drop=True)
        
        # Save files
        json_filename = f'tuning_{gudang}_{material}_{timestamp}.json'
        csv_filename = f'tuning_{gudang}_{material}_{timestamp}.csv'
        
        json_path = self.save_to_json(json_data, json_filename)
        csv_path = self.save_to_csv(df_results, csv_filename)
        
        return json_path, csv_path
    
    def save_forecast_results(self,
                             predictions: pd.DataFrame,
                             metrics: Dict,
                             best_params: Dict,
                             gudang: str,
                             material: str) -> Tuple[str, str]:
        """
        Simpan hasil forecasting final
        
        Args:
            predictions: DataFrame prediksi
            metrics: Dictionary metrics
            best_params: Parameter terbaik yang digunakan
            gudang: Nama gudang
            material: Nama material
            
        Returns:
            json_path, csv_path: Path file yang disimpan
        """
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # Prepare JSON data
        json_data = {
            'gudang': gudang,
            'material': material,
            'timestamp': timestamp,
            'best_params': best_params,
            'metrics': metrics,
            'predictions': predictions.to_dict('records')
        }
        
        # Add metadata to predictions DataFrame
        predictions_with_meta = predictions.copy()
        predictions_with_meta['gudang'] = gudang
        predictions_with_meta['material'] = material
        predictions_with_meta['timestamp'] = timestamp
        
        # Save files
        json_filename = f'forecast_{gudang}_{material}_{timestamp}.json'
        csv_filename = f'forecast_{gudang}_{material}_{timestamp}.csv'
        
        json_path = self.save_to_json(json_data, json_filename)
        csv_path = self.save_to_csv(predictions_with_meta, csv_filename)
        
        return json_path, csv_path
    
    def load_from_json(self, filename: str) -> Dict:
        """
        Load data dari JSON file
        
        Args:
            filename: Nama file
            
        Returns:
            data: Dictionary data
        """
        filepath = self.output_dir / filename
        
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        print(f"✓ Data berhasil dimuat dari: {filepath}")
        return data
    
    def load_from_csv(self, filename: str) -> pd.DataFrame:
        """
        Load data dari CSV file
        
        Args:
            filename: Nama file
            
        Returns:
            df: DataFrame
        """
        filepath = self.output_dir / filename
        df = pd.read_csv(filepath)
        
        print(f"✓ Data berhasil dimuat dari: {filepath}")
        return df