import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.backends.backend_pdf import PdfPages
import psycopg2
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Konfigurasi plotting
plt.rcParams['figure.figsize'] = (16, 10)
plt.rcParams['font.size'] = 10
plt.style.use('seaborn-v0_8-whitegrid')

# ========================================
# 1. KONEKSI DATABASE
# ========================================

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

# ========================================
# 2. MENGAMBIL DATA DARI DATABASE
# ========================================

def get_sales_data_from_penjualan_harian2(conn):
    """
    Mengambil data dari tabel penjualan_harian2
    Hanya data yang lengkap (tidak NULL)
    """
    
    query = """
    SELECT 
        tanggal,
        idtransaksi,
        nama_gudang,
        nama_wilayah,
        nama_produk,
        jumlah_terjual
    FROM 
        public.penjualan_harian2
    WHERE 
        tanggal IS NOT NULL
        AND nama_wilayah IS NOT NULL
        AND nama_wilayah != 'Wilayah Tidak Diketahui'
        AND nama_gudang IS NOT NULL
        AND nama_gudang != 'Gudang Tidak Diketahui'
        AND nama_produk IS NOT NULL
        AND nama_produk != 'Produk Tidak Diketahui'
        AND jumlah_terjual > 0
    ORDER BY 
        tanggal, nama_wilayah, nama_produk
    """
    
    try:
        df = pd.read_sql(query, conn)
        df['tanggal'] = pd.to_datetime(df['tanggal'])
        print(f"✓ Data berhasil diambil: {len(df):,} baris")
        print(f"✓ Rentang tanggal: {df['tanggal'].min().date()} s/d {df['tanggal'].max().date()}")
        print(f"✓ Jumlah wilayah: {df['nama_wilayah'].nunique()}")
        print(f"✓ Jumlah produk: {df['nama_produk'].nunique()}")
        return df
    except Exception as e:
        print(f"✗ Error mengambil data: {e}")
        return None

# ========================================
# 3. PREPROCESSING DATA
# ========================================

def prepare_weekly_data(df):
    """
    Agregasi data per minggu, per wilayah, per produk
    """
    
    # Tambahkan kolom minggu
    df['year_week'] = df['tanggal'].dt.to_period('W')
    df['week_start'] = df['year_week'].apply(lambda x: x.start_time)
    
    # Agregasi per minggu per wilayah per produk
    weekly_sales = df.groupby(['week_start', 'nama_wilayah', 'nama_produk']).agg({
        'jumlah_terjual': 'sum',
        'idtransaksi': 'count'
    }).reset_index()
    
    weekly_sales.columns = ['week_start', 'nama_wilayah', 'nama_produk', 
                           'total_quantity', 'total_transactions']
    
    print(f"\n✓ Data mingguan siap: {len(weekly_sales):,} baris")
    print(f"✓ Rentang minggu: {weekly_sales['week_start'].min().date()} s/d {weekly_sales['week_start'].max().date()}")
    
    return weekly_sales

# ========================================
# 4. FILTER TOP PRODUCTS PER REGION
# ========================================

def get_top_products_per_region(weekly_data, top_n=10):
    """
    Mendapatkan top N produk per wilayah berdasarkan total penjualan
    """
    
    # Total penjualan per wilayah per produk
    product_totals = weekly_data.groupby(['nama_wilayah', 'nama_produk'])['total_quantity'].sum().reset_index()
    
    # Ambil top N per wilayah
    top_products = {}
    for region in product_totals['nama_wilayah'].unique():
        region_data = product_totals[product_totals['nama_wilayah'] == region]
        top_n_products = region_data.nlargest(top_n, 'total_quantity')['nama_produk'].tolist()
        top_products[region] = top_n_products
        print(f"✓ Wilayah {region}: {len(top_n_products)} produk teratas")
    
    return top_products

# ========================================
# 5. VISUALISASI PER WILAYAH
# ========================================

def create_region_visualization(weekly_data, region_name, top_products, output_dir='output'):
    """
    Membuat visualisasi penjualan mingguan untuk satu wilayah
    dengan multiple products dalam satu chart
    """
    
    # Filter data untuk wilayah ini dan produk top
    region_data = weekly_data[
        (weekly_data['nama_wilayah'] == region_name) & 
        (weekly_data['nama_produk'].isin(top_products))
    ].copy()
    
    if len(region_data) == 0:
        print(f"⚠ Tidak ada data untuk wilayah {region_name}")
        return None
    
    # Pivot data untuk plotting
    pivot_data = region_data.pivot_table(
        index='week_start',
        columns='nama_produk',
        values='total_quantity',
        fill_value=0
    )
    
    # Buat figure
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(18, 12))
    fig.suptitle(f'Analisis Penjualan Mingguan - Wilayah {region_name}', 
                 fontsize=18, fontweight='bold', y=0.995)
    
    # ========== PLOT 1: Line Chart (Semua Produk) ==========
    colors = plt.cm.tab20(np.linspace(0, 1, len(pivot_data.columns)))
    
    for idx, product in enumerate(pivot_data.columns):
        ax1.plot(pivot_data.index, pivot_data[product], 
                marker='o', label=product, linewidth=2, 
                markersize=4, color=colors[idx], alpha=0.8)
    
    ax1.set_title(f'Tren Penjualan Produk (Top {len(top_products)})', 
                  fontsize=14, fontweight='bold', pad=15)
    ax1.set_xlabel('Minggu', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Jumlah Terjual', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.legend(bbox_to_anchor=(1.02, 1), loc='upper left', 
              fontsize=9, framealpha=0.9)
    
    # Format x-axis
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%d %b %Y'))
    ax1.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    # ========== PLOT 2: Stacked Bar Chart ==========
    pivot_data.plot(kind='bar', stacked=True, ax=ax2, 
                   color=colors, width=0.8, alpha=0.8)
    
    ax2.set_title(f'Komposisi Penjualan Mingguan (Stacked)', 
                  fontsize=14, fontweight='bold', pad=15)
    ax2.set_xlabel('Minggu', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Jumlah Terjual', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3, linestyle='--', axis='y')
    ax2.legend(bbox_to_anchor=(1.02, 1), loc='upper left', 
              fontsize=9, framealpha=0.9)
    
    # Format x-axis labels
    week_labels = [d.strftime('%d %b') for d in pivot_data.index]
    ax2.set_xticklabels(week_labels, rotation=45, ha='right')
    
    # Tambahkan statistik
    total_sales = pivot_data.sum().sum()
    avg_weekly = pivot_data.sum(axis=1).mean()
    
    stats_text = f'Total Penjualan: {total_sales:,.0f} unit | Rata-rata Mingguan: {avg_weekly:,.0f} unit/minggu'
    fig.text(0.5, 0.96, stats_text, ha='center', fontsize=11, 
            style='italic', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    # Simpan file
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    filename = f"{output_dir}/weekly_sales_{region_name.replace(' ', '_')}.png"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"✓ Visualisasi disimpan: {filename}")
    
    plt.close()
    return filename

# ========================================
# 6. VISUALISASI PERBANDINGAN ANTAR WILAYAH
# ========================================

def create_region_comparison(weekly_data, output_dir='output'):
    """
    Membuat visualisasi perbandingan total penjualan antar wilayah
    """
    
    # Agregasi per minggu per wilayah
    weekly_by_region = weekly_data.groupby(['week_start', 'nama_wilayah'])['total_quantity'].sum().reset_index()
    
    # Pivot untuk plotting
    pivot_region = weekly_by_region.pivot(
        index='week_start',
        columns='nama_wilayah',
        values='total_quantity'
    ).fillna(0)
    
    # Buat figure
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(18, 12))
    fig.suptitle('Perbandingan Penjualan Antar Wilayah', 
                 fontsize=18, fontweight='bold', y=0.995)
    
    # ========== PLOT 1: Line Chart ==========
    colors = plt.cm.Set3(np.linspace(0, 1, len(pivot_region.columns)))
    
    for idx, region in enumerate(pivot_region.columns):
        ax1.plot(pivot_region.index, pivot_region[region], 
                marker='o', label=region, linewidth=2.5, 
                markersize=5, color=colors[idx], alpha=0.8)
    
    ax1.set_title('Tren Penjualan Mingguan Per Wilayah', 
                  fontsize=14, fontweight='bold', pad=15)
    ax1.set_xlabel('Minggu', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Total Jumlah Terjual', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.legend(fontsize=11, framealpha=0.9, loc='best')
    
    # Format x-axis
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%d %b %Y'))
    ax1.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    # ========== PLOT 2: Bar Chart - Total Per Wilayah ==========
    total_by_region = pivot_region.sum().sort_values(ascending=True)
    
    ax2.barh(total_by_region.index, total_by_region.values, 
            color=colors[:len(total_by_region)], alpha=0.8, edgecolor='black')
    
    ax2.set_title('Total Penjualan Per Wilayah (Seluruh Periode)', 
                  fontsize=14, fontweight='bold', pad=15)
    ax2.set_xlabel('Total Jumlah Terjual', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3, linestyle='--', axis='x')
    
    # Tambahkan nilai di bar
    for i, v in enumerate(total_by_region.values):
        ax2.text(v, i, f' {v:,.0f}', va='center', fontsize=10, fontweight='bold')
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    # Simpan file
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    filename = f"{output_dir}/weekly_sales_comparison_all_regions.png"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"✓ Visualisasi perbandingan disimpan: {filename}")
    
    plt.close()
    return filename

# ========================================
# 7. LAPORAN STATISTIK
# ========================================

def generate_statistics_report(weekly_data, top_products_dict):
    """
    Membuat laporan statistik per wilayah
    """
    
    print("\n" + "="*80)
    print("LAPORAN STATISTIK PENJUALAN MINGGUAN PER WILAYAH")
    print("="*80)
    
    for region in sorted(weekly_data['nama_wilayah'].unique()):
        region_data = weekly_data[weekly_data['nama_wilayah'] == region]
        
        print(f"\n{'WILAYAH: ' + region:-^80}")
        
        # Statistik umum
        total_sales = region_data['total_quantity'].sum()
        total_weeks = region_data['week_start'].nunique()
        avg_weekly = total_sales / total_weeks if total_weeks > 0 else 0
        total_products = region_data['nama_produk'].nunique()
        
        print(f"  Total Penjualan      : {total_sales:>15,.0f} unit")
        print(f"  Jumlah Minggu        : {total_weeks:>15,} minggu")
        print(f"  Rata-rata Mingguan   : {avg_weekly:>15,.2f} unit/minggu")
        print(f"  Jumlah Produk        : {total_products:>15,} produk")
        
        # Top 5 produk
        if region in top_products_dict:
            print(f"\n  Top 5 Produk Terlaris:")
            top_5 = region_data.groupby('nama_produk')['total_quantity'].sum().nlargest(5)
            for idx, (product, sales) in enumerate(top_5.items(), 1):
                print(f"    {idx}. {product[:50]:<50} : {sales:>10,.0f} unit")
        
        # Minggu terbaik
        best_week = region_data.groupby('week_start')['total_quantity'].sum().idxmax()
        best_week_sales = region_data.groupby('week_start')['total_quantity'].sum().max()
        print(f"\n  Minggu Terbaik       : {best_week.date()} ({best_week_sales:,.0f} unit)")
    
    print("\n" + "="*80 + "\n")

# ========================================
# 8. FILTER WILAYAH BERDASARKAN PENJUALAN
# ========================================

def get_top_regions(weekly_data, top_n=5):
    """Mendapatkan top N wilayah berdasarkan total penjualan"""
    region_totals = weekly_data.groupby('nama_wilayah')['total_quantity'].sum().sort_values(ascending=False)
    top_regions = region_totals.head(top_n).index.tolist()
    
    print(f"\n{'TOP ' + str(top_n) + ' WILAYAH TERLARIS':-^80}")
    for idx, region in enumerate(top_regions, 1):
        total = region_totals[region]
        percentage = (total / region_totals.sum()) * 100
        print(f"   {idx}. {region:<30} : {total:>12,.0f} unit ({percentage:>5.1f}%)")
    print("-" * 80)
    
    return top_regions

def filter_regions_by_threshold(weekly_data, min_sales=10000):
    """Filter wilayah dengan total penjualan di atas threshold"""
    region_totals = weekly_data.groupby('nama_wilayah')['total_quantity'].sum()
    qualified_regions = region_totals[region_totals >= min_sales].sort_values(ascending=False)
    
    print(f"\n{'WILAYAH DENGAN PENJUALAN >= ' + f'{min_sales:,}' + ' UNIT':-^80}")
    for idx, (region, total) in enumerate(qualified_regions.items(), 1):
        print(f"   {idx}. {region:<30} : {total:>12,.0f} unit")
    print(f"\n✓ Total wilayah memenuhi kriteria: {len(qualified_regions)} wilayah")
    print("-" * 80)
    
    return qualified_regions.index.tolist()

def choose_regions_interactively(weekly_data):
    """Memilih wilayah secara interaktif"""
    region_totals = weekly_data.groupby('nama_wilayah')['total_quantity'].sum().sort_values(ascending=False)
    
    print(f"\n{'DAFTAR SEMUA WILAYAH':-^80}")
    regions_list = []
    for idx, (region, total) in enumerate(region_totals.items(), 1):
        print(f"   {idx}. {region:<30} : {total:>12,.0f} unit")
        regions_list.append(region)
    print("-" * 80)
    
    print("\nMasukkan nomor wilayah yang ingin divisualisasikan (pisahkan dengan koma)")
    print("Contoh: 1,3,5  atau  1-5  untuk range")
    choice = input("Pilihan Anda: ").strip()
    
    selected_regions = []
    try:
        if '-' in choice:
            # Range selection
            start, end = map(int, choice.split('-'))
            selected_regions = regions_list[start-1:end]
        else:
            # Individual selection
            indices = [int(x.strip()) for x in choice.split(',')]
            selected_regions = [regions_list[i-1] for i in indices if 0 < i <= len(regions_list)]
    except Exception as e:
        print(f"✗ Input tidak valid: {e}")
        return []
    
    print(f"\n✓ Wilayah yang dipilih: {', '.join(selected_regions)}")
    return selected_regions

# ========================================
# 9. FUNGSI UTAMA
# ========================================

def main():
    """
    Fungsi utama untuk menjalankan analisis dan visualisasi
    """
    
    print("\n" + "="*80)
    print("VISUALISASI PENJUALAN PRODUK PER WILAYAH (MINGGUAN)")
    print("Sumber Data: tabel penjualan_harian2")
    print("="*80 + "\n")
    
    # Step 1: Koneksi database
    print("[1/8] Menghubungkan ke database...")
    conn = connect_to_database()
    if not conn:
        return
    
    # Step 2: Ambil data
    print("\n[2/8] Mengambil data dari tabel penjualan_harian2...")
    df = get_sales_data_from_penjualan_harian2(conn)
    if df is None or len(df) == 0:
        print("✗ Tidak ada data yang ditemukan atau semua data tidak lengkap")
        conn.close()
        return
    
    # Step 3: Prepare data mingguan
    print("\n[3/8] Memproses data mingguan...")
    weekly_data = prepare_weekly_data(df)
    
    # Step 4: Get top products per region
    print("\n[4/8] Mengidentifikasi produk terlaris per wilayah...")
    top_n_products = int(input("Masukkan jumlah produk teratas per wilayah (default: 10): ") or "10")
    top_products_dict = get_top_products_per_region(weekly_data, top_n=top_n_products)
    
    # Step 5: Pilih mode filter wilayah
    print("\n[5/8] Memilih wilayah untuk divisualisasikan...")
    print("\nPilih mode filter wilayah:")
    print("  1. Top N wilayah terlaris")
    print("  2. Wilayah dengan penjualan >= threshold tertentu")
    print("  3. Pilih wilayah secara manual")
    print("  4. Semua wilayah (default)")
    
    mode = input("\nPilihan Anda (1/2/3/4): ").strip() or "4"
    
    selected_regions = []
    
    if mode == "1":
        # Top N wilayah
        top_n_regions = int(input("Berapa wilayah teratas yang ingin ditampilkan? (default: 5): ") or "5")
        selected_regions = get_top_regions(weekly_data, top_n=top_n_regions)
        
    elif mode == "2":
        # Threshold
        threshold = int(input("Masukkan minimum total penjualan (default: 10000): ") or "10000")
        selected_regions = filter_regions_by_threshold(weekly_data, min_sales=threshold)
        
    elif mode == "3":
        # Manual selection
        selected_regions = choose_regions_interactively(weekly_data)
        if not selected_regions:
            print("✗ Tidak ada wilayah yang dipilih")
            conn.close()
            return
            
    else:
        # Semua wilayah
        selected_regions = weekly_data['nama_wilayah'].unique().tolist()
        print(f"\n✓ Mode: Visualisasi SEMUA wilayah ({len(selected_regions)} wilayah)")
    
    # Step 6: Generate statistics report (hanya untuk wilayah terpilih)
    print("\n[6/8] Membuat laporan statistik...")
    filtered_data = weekly_data[weekly_data['nama_wilayah'].isin(selected_regions)]
    filtered_products_dict = {k: v for k, v in top_products_dict.items() if k in selected_regions}
    generate_statistics_report(filtered_data, filtered_products_dict)
    
    # Step 7: Create visualizations per region
    print(f"\n[7/8] Membuat visualisasi per wilayah ({len(selected_regions)} wilayah)...")
    output_dir = 'output_weekly_sales'
    
    for idx, region in enumerate(selected_regions, 1):
        if region in top_products_dict:
            print(f"\n  [{idx}/{len(selected_regions)}] Memproses wilayah: {region}")
            create_region_visualization(weekly_data, region, top_products_dict[region], output_dir)
        else:
            print(f"\n  ⚠ Wilayah {region} tidak memiliki data produk")
    
    # Step 8: Create comparison visualization (hanya wilayah terpilih)
    print("\n[8/8] Membuat visualisasi perbandingan antar wilayah...")
    create_region_comparison(filtered_data, output_dir)
    
    # Tutup koneksi
    conn.close()
    
    print("\n" + "="*80)
    print("✓ ANALISIS DAN VISUALISASI SELESAI!")
    print(f"✓ Jumlah wilayah yang divisualisasikan: {len(selected_regions)}")
    print(f"✓ Semua file disimpan di folder: {output_dir}/")
    print("="*80 + "\n")

# ========================================
# JALANKAN PROGRAM
# ========================================

if __name__ == "__main__":
    main()