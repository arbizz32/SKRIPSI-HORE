import psycopg2
import pandas as pd
from typing import Optional

def connect_to_database() -> Optional[psycopg2.extensions.connection]:
    """
    Membuat koneksi ke database PostgreSQL
    
    Returns:
        conn: Connection object atau None jika gagal
    """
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

def get_sales_data(conn: psycopg2.extensions.connection) -> Optional[pd.DataFrame]:
    """
    Mengambil data penjualan dari database
    
    Args:
        conn: Connection object ke database
        
    Returns:
        df: DataFrame berisi data penjualan atau None jika gagal
    """
    query = """
    SELECT tanggal, nama_gudang, nama_wilayah, nama_produk, jumlah_terjual
    FROM public.penjualan_harian_semen
    ORDER BY tanggal
    """
    
    try:
        df = pd.read_sql(query, conn)
        df['tanggal'] = pd.to_datetime(df['tanggal'])
        print(f"✓ Data berhasil diambil: {len(df):,} baris\n")
        return df
    except Exception as e:
        print(f"✗ Error query: {e}")
        return None

def save_results_to_db(conn: psycopg2.extensions.connection, 
                       results: pd.DataFrame, 
                       table_name: str = 'lstm_forecast_results') -> bool:
    """
    Menyimpan hasil forecasting ke database
    
    Args:
        conn: Connection object
        results: DataFrame hasil forecasting
        table_name: Nama tabel tujuan
        
    Returns:
        bool: True jika berhasil, False jika gagal
    """
    try:
        cursor = conn.cursor()
        
        # Create table if not exists
        create_table_query = f"""
        CREATE TABLE IF NOT EXISTS {table_name} (
            id SERIAL PRIMARY KEY,
            nama_gudang VARCHAR(255),
            material VARCHAR(255),
            forecast_date DATE,
            predicted_value FLOAT,
            actual_value FLOAT,
            mae FLOAT,
            mape FLOAT,
            mse FLOAT,
            best_params JSONB,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
        cursor.execute(create_table_query)
        
        # Insert data
        for _, row in results.iterrows():
            insert_query = f"""
            INSERT INTO {table_name} 
            (nama_gudang, material, forecast_date, predicted_value, 
             actual_value, mae, mape, mse, best_params)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            """
            cursor.execute(insert_query, (
                row.get('nama_gudang'),
                row.get('material'),
                row.get('forecast_date'),
                row.get('predicted_value'),
                row.get('actual_value'),
                row.get('mae'),
                row.get('mape'),
                row.get('mse'),
                psycopg2.extras.Json(row.get('best_params', {}))
            ))
        
        conn.commit()
        cursor.close()
        print(f"✓ Hasil berhasil disimpan ke database tabel '{table_name}'")
        return True
        
    except Exception as e:
        print(f"✗ Error menyimpan ke database: {e}")
        conn.rollback()
        return False