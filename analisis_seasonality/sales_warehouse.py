import pandas as pd
import psycopg2
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Set style untuk visualisasi
plt.style.use('seaborn-v0_8-darkgrid')

# ========================================
# 1. KONEKSI DATABASE
# ========================================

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

# ========================================
# 2. GET SALES DATA
# ========================================

def get_sales_data(conn):
    query = """
        SELECT 
            s.posting_date,
            s.plant,
            s.material,
            b.nama_gudang,
            b.nama_wilayah
        FROM 
            public.mv_sales s
        LEFT JOIN 
            public.dim_branch b ON s.plant = b.kode_gudang
        WHERE 
            s.posting_date IS NOT NULL
            AND s.quantity > 0
    """

    try:
        df = pd.read_sql(query, conn)
        df['posting_date'] = pd.to_datetime(df['posting_date'])
        df = df.rename(columns={'nama_wilayah': 'wilayah'})
        print(f"✓ Data berhasil diambil: {len(df):,} baris\n")
        return df
    except Exception as e:
        print(f"✗ Error query: {e}")
        return None


# ========================================
# 3. ANALISIS JUMLAH PRODUK PER BULAN
# ========================================

def analyze_products_by_month(df, selected_region=None):
    """
    Analisis jumlah produk yang terjual per bulan di setiap gudang
    
    Parameters:
    - df: DataFrame sales
    - selected_region: Nama wilayah (None untuk semua wilayah)
    """
    
    # Filter wilayah jika dipilih
    if selected_region:
        df_filtered = df[df['wilayah'].str.upper() == selected_region.upper()].copy()
        if df_filtered.empty:
            print(f"✗ Tidak ada data untuk wilayah: {selected_region}")
            return None
        print("="*100)
        print(f"JUMLAH PRODUK YANG TERJUAL PER BULAN - WILAYAH: {selected_region.upper()}")
        print("="*100)
    else:
        df_filtered = df.copy()
        print("="*100)
        print("JUMLAH PRODUK YANG TERJUAL PER BULAN - SEMUA WILAYAH")
        print("="*100)
    
    # Extract tahun dan bulan
    df_filtered['tahun'] = df_filtered['posting_date'].dt.year
    df_filtered['bulan'] = df_filtered['posting_date'].dt.month
    df_filtered['nama_bulan'] = df_filtered['posting_date'].dt.strftime('%B')
    df_filtered['periode'] = df_filtered['posting_date'].dt.strftime('%Y-%m')
    
    # Agregasi jumlah produk per gudang per bulan
    summary = df_filtered.groupby(['wilayah', 'plant', 'nama_gudang', 'tahun', 'bulan', 'nama_bulan', 'periode']).agg(
        jumlah_produk=('material', 'nunique')
    ).reset_index()
    
    # Urutkan berdasarkan wilayah, gudang, dan periode
    summary = summary.sort_values(['wilayah', 'plant', 'tahun', 'bulan'])
    
    # Tampilkan per wilayah dan gudang
    current_region = None
    current_plant = None
    
    for row in summary.itertuples():
        # Print header wilayah jika berganti
        if current_region != row.wilayah:
            if current_region is not None:
                print("\n")
            
            current_region = row.wilayah
            print(f"\n🌍 WILAYAH: {row.wilayah}")
            print("─" * 100)
        
        # Print header gudang jika berganti
        if current_plant != row.plant:
            current_plant = row.plant
            print(f"\n🏪 GUDANG: {row.plant} - {row.nama_gudang}")
            print("─" * 100)
            
            header = f"{'Periode':<10} | {'Bulan':<12} | {'Jumlah Produk':>15}"
            print(header)
            print("─" * len(header))
        
        print(
            f"{row.periode:<10} | "
            f"{row.nama_bulan:<12} | "
            f"{row.jumlah_produk:>15,}"
        )
    
    print("\n" + "="*100 + "\n")
    
    return summary


# ========================================
# 4. VISUALISASI LINE CHART
# ========================================

def create_line_chart(summary, selected_region=None):
    """
    Membuat line chart jumlah produk per bulan untuk setiap gudang
    
    Parameters:
    - summary: DataFrame hasil analisis
    - selected_region: Nama wilayah
    """
    
    if summary is None or summary.empty:
        print("✗ Tidak ada data untuk divisualisasikan")
        return
    
    # Hitung jumlah gudang unik
    warehouses = summary['plant'].unique()
    num_warehouses = len(warehouses)
    
    # Setup figure
    fig, axes = plt.subplots(num_warehouses, 1, figsize=(14, 5 * num_warehouses))
    
    # Jika hanya 1 gudang, axes bukan array
    if num_warehouses == 1:
        axes = [axes]
    
    # Warna untuk line
    colors = plt.cm.tab10(range(num_warehouses))
    
    # Plot untuk setiap gudang
    for idx, plant in enumerate(warehouses):
        ax = axes[idx]
        
        # Filter data untuk gudang ini
        plant_data = summary[summary['plant'] == plant].copy()
        gudang_name = plant_data['nama_gudang'].iloc[0]
        
        # Plot line chart
        ax.plot(plant_data['periode'], plant_data['jumlah_produk'], 
                marker='o', linewidth=2, markersize=8, 
                color=colors[idx], label=f'{plant} - {gudang_name}')
        
        # Tambahkan nilai di setiap titik
        for _, row in plant_data.iterrows():
            ax.text(row['periode'], row['jumlah_produk'], 
                   f"{int(row['jumlah_produk'])}", 
                   ha='center', va='bottom', fontsize=9)
        
        # Konfigurasi axis
        ax.set_xlabel('Periode', fontsize=11, fontweight='bold')
        ax.set_ylabel('Jumlah Produk', fontsize=11, fontweight='bold')
        ax.set_title(f'Trend Jumlah Produk - {plant} ({gudang_name})', 
                    fontsize=13, fontweight='bold', pad=15)
        ax.legend(loc='upper left', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # Rotasi label x-axis
        ax.tick_params(axis='x', rotation=45)
        
        # Set y-axis mulai dari 0
        ax.set_ylim(bottom=0)
    
    # Judul keseluruhan
    if selected_region:
        fig.suptitle(f'Trend Jumlah Produk Terjual per Bulan - Wilayah {selected_region.upper()}', 
                    fontsize=16, fontweight='bold', y=0.995)
    else:
        fig.suptitle('Trend Jumlah Produk Terjual per Bulan - Semua Wilayah', 
                    fontsize=16, fontweight='bold', y=0.995)
    
    plt.tight_layout()
    
    # Simpan gambar
    if selected_region:
        filename = f"trend_produk_{selected_region.replace(' ', '_')}.png"
    else:
        filename = "trend_produk_semua_wilayah.png"
    
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"✓ Grafik berhasil disimpan: {filename}")
    
    plt.show()


# ========================================
# 5. VISUALISASI PERBANDINGAN GUDANG
# ========================================

def create_comparison_chart(summary, selected_region=None):
    """
    Membuat line chart perbandingan semua gudang dalam satu grafik
    
    Parameters:
    - summary: DataFrame hasil analisis
    - selected_region: Nama wilayah
    """
    
    if summary is None or summary.empty:
        print("✗ Tidak ada data untuk divisualisasikan")
        return
    
    # Setup figure
    plt.figure(figsize=(16, 8))
    
    # Warna untuk setiap gudang
    warehouses = summary['plant'].unique()
    colors = plt.cm.tab10(range(len(warehouses)))
    
    # Plot untuk setiap gudang
    for idx, plant in enumerate(warehouses):
        plant_data = summary[summary['plant'] == plant].copy()
        gudang_name = plant_data['nama_gudang'].iloc[0]
        
        plt.plot(plant_data['periode'], plant_data['jumlah_produk'], 
                marker='o', linewidth=2.5, markersize=8, 
                color=colors[idx], label=f'{plant} - {gudang_name}')
    
    # Konfigurasi grafik
    plt.xlabel('Periode', fontsize=13, fontweight='bold')
    plt.ylabel('Jumlah Produk', fontsize=13, fontweight='bold')
    
    if selected_region:
        plt.title(f'Perbandingan Jumlah Produk Terjual per Gudang - Wilayah {selected_region.upper()}', 
                 fontsize=15, fontweight='bold', pad=20)
    else:
        plt.title('Perbandingan Jumlah Produk Terjual per Gudang - Semua Wilayah', 
                 fontsize=15, fontweight='bold', pad=20)
    
    plt.legend(loc='best', fontsize=10, framealpha=0.9)
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.ylim(bottom=0)
    
    plt.tight_layout()
    
    # Simpan gambar
    if selected_region:
        filename = f"perbandingan_gudang_{selected_region.replace(' ', '_')}.png"
    else:
        filename = "perbandingan_gudang_semua_wilayah.png"
    
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"✓ Grafik perbandingan berhasil disimpan: {filename}")
    
    plt.show()


# ========================================
# 6. MAIN PROGRAM
# ========================================

def main():
    conn = connect_to_database()
    if conn is None:
        return

    df = get_sales_data(conn)
    if df is None:
        return

    # ============================================
    # PILIH WILAYAH
    # ============================================
    
    print("Pilih wilayah untuk analisis:")
    print("(Ketik nama wilayah)")
    print("(Ketik 'ALL' untuk melihat semua wilayah)")
    print()
    
    # OPSI 1: Set langsung di kode (untuk mode otomatis)
    user_input = "JAWA TENGAH 2"  # Ganti dengan wilayah yang diinginkan atau "ALL"
    
    # OPSI 2: Input manual (uncomment untuk mode interaktif)
    # user_input = input("Pilihan Anda: ").strip()
    
    print(f">> Pilihan: {user_input}\n")
    
    # Proses input
    if user_input.upper() == "ALL":
        selected_region = None
    else:
        selected_region = user_input
    
    # ============================================
    # JALANKAN ANALISIS
    # ============================================
    
    result = analyze_products_by_month(df, selected_region)
    
    # ============================================
    # BUAT VISUALISASI
    # ============================================
    
    if result is not None:
        print("\n📊 Membuat visualisasi...")
        
        # Chart 1: Line chart per gudang (terpisah)
        create_line_chart(result, selected_region)
        
        # Chart 2: Line chart perbandingan (gabungan)
        create_comparison_chart(result, selected_region)
        
        print("\n✓ Semua visualisasi selesai dibuat!\n")
    
    conn.close()


if __name__ == "__main__":
    main()