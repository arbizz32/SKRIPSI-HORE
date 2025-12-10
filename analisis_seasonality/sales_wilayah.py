import pandas as pd
import psycopg2
import warnings
warnings.filterwarnings('ignore')

# ================================================================
# 1. KONEKSI DATABASE
# ================================================================
def connect_db():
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

# ================================================================
# 2. GET SALES DATA
# ================================================================
def get_sales_data(conn):
    query = """
        SELECT 
            s.material,
            s.quantity,
            b.nama_wilayah as wilayah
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
        print(f"✓ Data berhasil diambil: {len(df):,} baris\n")
        return df
    except Exception as e:
        print(f"✗ Error query: {e}")
        return None

# ================================================================
# 3. RINGKASAN PRODUK PER WILAYAH
# ================================================================
def print_product_summary(df):
    print("\n" + "="*80)
    print(" RINGKASAN PRODUK TERJUAL PER WILAYAH")
    print("="*80)

    # Agregasi per wilayah
    summary = df.groupby('wilayah').agg({
        'material': 'nunique',
        'quantity': 'sum'
    })

    summary.columns = ['Jumlah Produk', 'Total Quantity']
    summary = summary.sort_values('Jumlah Produk', ascending=False)

    print(summary.to_string())

    print("\n" + "="*80)
    print("TOTAL KESELURUHAN")
    print("="*80)
    print(f"Total Produk Unik : {df['material'].nunique():>20,}")
    print(f"Total Quantity    : {df['quantity'].sum():>20,.0f}")
    print(f"Total Wilayah     : {df['wilayah'].nunique():>20,}")
    print("="*80 + "\n")

# ================================================================
# 4. DETAIL PRODUK PER WILAYAH DENGAN QUANTITY
# ================================================================
def print_product_detail_by_region(df):
    print("\n" + "="*100)
    print(" DETAIL PRODUK TERJUAL PER WILAYAH")
    print("="*100)

    # Agregasi per wilayah dan produk
    product_detail = df.groupby(['wilayah', 'material']).agg({
        'quantity': 'sum'
    }).reset_index()
    
    product_detail.columns = ['wilayah', 'material', 'total_quantity']
    product_detail = product_detail.sort_values(['wilayah', 'total_quantity'], ascending=[True, False])

    # Tampilkan per wilayah
    current_region = None

    for row in product_detail.itertuples():
        # Print header wilayah jika berganti
        if current_region != row.wilayah:
            if current_region is not None:
                print("─" * 100)
                # Print subtotal wilayah sebelumnya
                region_subtotal = product_detail[product_detail['wilayah'] == current_region]['total_quantity'].sum()
                print(f"{'SUBTOTAL ' + current_region:<30} | {'':<20} | {region_subtotal:>20,.0f}")
                print("\n")

            current_region = row.wilayah
            print(f"\n🌍 WILAYAH: {row.wilayah}")
            print("─" * 100)

            header = f"{'No':<6} | {'Kode Produk':<20} | {'Total Quantity':>20}"
            print(header)
            print("─" * len(header))

        # Hitung nomor urut per wilayah
        region_products = product_detail[product_detail['wilayah'] == row.wilayah]
        idx = region_products[region_products['material'] == row.material].index[0]
        no = region_products.index.get_loc(idx) + 1

        print(
            f"{no:<6} | "
            f"{row.material:<20} | "
            f"{row.total_quantity:>20,.0f}"
        )

    # Print subtotal untuk wilayah terakhir
    if current_region is not None:
        print("─" * 100)
        region_subtotal = product_detail[product_detail['wilayah'] == current_region]['total_quantity'].sum()
        print(f"{'SUBTOTAL ' + current_region:<30} | {'':<20} | {region_subtotal:>20,.0f}")

    print("\n" + "="*100 + "\n")

# ================================================================
# 5. DAFTAR PRODUK PER WILAYAH (COMPACT DENGAN QUANTITY)
# ================================================================
def print_product_list_compact(df):
    print("\n" + "="*100)
    print(" DAFTAR PRODUK PER WILAYAH")
    print("="*100)

    # Ambil daftar produk unik per wilayah dengan quantity
    for region in sorted(df['wilayah'].unique()):
        region_data = df[df['wilayah'] == region]
        
        # Agregasi quantity per produk
        products_qty = region_data.groupby('material')['quantity'].sum().sort_values(ascending=False)
        total_qty = products_qty.sum()

        print(f"\n🌍 WILAYAH: {region}")
        print(f"   Jumlah Produk: {len(products_qty)} | Total Quantity: {total_qty:,.0f}")
        print("─" * 100)

        header = f"   {'Kode Produk':<20} | {'Quantity':>15}"
        print(header)
        print("   " + "─" * (len(header) - 3))

        # Tampilkan produk dengan quantity
        for product, qty in products_qty.items():
            print(f"   {product:<20} | {qty:>15,.0f}")

    print("\n" + "="*100 + "\n")

# ================================================================
# 6. TOP PRODUK PER WILAYAH BERDASARKAN QUANTITY
# ================================================================
def print_top_products_by_region(df, top_n=10):
    print("\n" + "="*100)
    print(f" TOP {top_n} PRODUK BERDASARKAN QUANTITY PER WILAYAH")
    print("="*100)

    # Agregasi per wilayah dan produk
    product_qty = df.groupby(['wilayah', 'material']).agg({
        'quantity': 'sum'
    }).reset_index()

    product_qty.columns = ['wilayah', 'material', 'total_quantity']

    # Tampilkan top produk per wilayah
    for region in sorted(df['wilayah'].unique()):
        region_data = product_qty[product_qty['wilayah'] == region].copy()
        region_data = region_data.sort_values('total_quantity', ascending=False).head(top_n)

        print(f"\n🌍 WILAYAH: {region}")
        print("─" * 100)

        header = f"{'Rank':<6} | {'Kode Produk':<20} | {'Total Quantity':>20}"
        print(header)
        print("─" * len(header))

        for idx, row in enumerate(region_data.itertuples(), 1):
            print(
                f"{idx:<6} | "
                f"{row.material:<20} | "
                f"{row.total_quantity:>20,.0f}"
            )

    print("\n" + "="*100 + "\n")

# ================================================================
# 7. MAIN PROGRAM
# ================================================================
def main():
    print("\n--- ANALISIS PRODUK TERJUAL BERDASARKAN WILAYAH ---\n")

    conn = connect_db()
    if not conn:
        return

    df = get_sales_data(conn)
    if df is None or df.empty:
        print("Tidak ada data.")
        return

    # Ringkasan produk per wilayah
    print_product_summary(df)

    print("\n✓ Analisis selesai!\n")

    conn.close()


if __name__ == "__main__":
    main()

