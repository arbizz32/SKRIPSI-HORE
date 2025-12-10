import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller, acf, pacf
from scipy import stats, signal
import psycopg2
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

def connect_db():
    """Koneksi ke database"""
    try:
        conn = psycopg2.connect(
            host="localhost", port="5433", 
            database="arm_db", user="admin", password="admin"
        )
        print("✓ Koneksi berhasil!")
        return conn
    except Exception as e:
        print(f"✗ Error: {e}")
        return None

def get_sales_data(conn, product_code=None, warehouse_code=None):
    """Ambil data penjualan"""
    query = """
    SELECT 
        posting_date,
        material,
        plant,
        quantity,
        amount
    FROM mv_sales
    WHERE posting_date IS NOT NULL AND quantity > 0
    """
    
    if product_code:
        query += f" AND material = '{product_code}'"
    if warehouse_code:
        query += f" AND plant = '{warehouse_code}'"
    
    query += " ORDER BY posting_date"
    
    try:
        df = pd.read_sql(query, conn)
        df['posting_date'] = pd.to_datetime(df['posting_date'])
        print(f"✓ Data diambil: {len(df):,} transaksi")
        print(f"✓ Periode: {df['posting_date'].min().date()} s/d {df['posting_date'].max().date()}")
        return df
    except Exception as e:
        print(f"✗ Error: {e}")
        return None

def prepare_timeseries(df, freq='M', agg_col='quantity'):
    """Siapkan data time series"""
    df_copy = df.copy()
    
    if freq == 'M':
        df_copy['period'] = df_copy['posting_date'].dt.to_period('M')
    elif freq == 'W':
        df_copy['period'] = df_copy['posting_date'].dt.to_period('W')
    elif freq == 'D':
        df_copy['period'] = df_copy['posting_date'].dt.to_period('D')
    
    ts_data = df_copy.groupby('period')[agg_col].sum().reset_index()
    ts_data['period'] = ts_data['period'].dt.to_timestamp()
    ts_data = ts_data.set_index('period')
    
    # Isi missing values
    if freq == 'M':
        ts_data = ts_data.asfreq('MS', fill_value=0)
    elif freq == 'W':
        ts_data = ts_data.asfreq('W', fill_value=0)
    elif freq == 'D':
        ts_data = ts_data.asfreq('D', fill_value=0)
    
    print(f"✓ Time series siap: {len(ts_data)} periode")
    return ts_data

def analyze_trend(ts_data, column='quantity'):
    """Analisis TREND"""
    print("\n" + "="*70)
    print("ANALISIS TREND")
    print("="*70)
    
    results = {}
    
    # 1. Linear Regression Trend
    X = np.arange(len(ts_data)).reshape(-1, 1)
    y = ts_data[column].values
    
    from sklearn.linear_model import LinearRegression
    model = LinearRegression()
    model.fit(X, y)
    
    trend_line = model.predict(X)
    slope = model.coef_[0]
    r_squared = model.score(X, y)
    
    results['slope'] = slope
    results['r_squared'] = r_squared
    results['trend_line'] = trend_line
    
    # Interpretasi trend
    if abs(slope) < np.std(y) * 0.01:
        trend_type = "STABIL (No Trend)"
        trend_strength = "Lemah"
    elif slope > 0:
        trend_type = "NAIK (Upward Trend)"
        trend_strength = "Kuat" if r_squared > 0.5 else "Sedang" if r_squared > 0.3 else "Lemah"
    else:
        trend_type = "TURUN (Downward Trend)"
        trend_strength = "Kuat" if r_squared > 0.5 else "Sedang" if r_squared > 0.3 else "Lemah"
    
    results['trend_type'] = trend_type
    results['trend_strength'] = trend_strength
    
    # 2. Mann-Kendall Trend Test (non-parametric)
    def mann_kendall_test(data):
        n = len(data)
        s = 0
        for i in range(n-1):
            for j in range(i+1, n):
                s += np.sign(data[j] - data[i])
        
        var_s = n * (n - 1) * (2 * n + 5) / 18
        
        if s > 0:
            z = (s - 1) / np.sqrt(var_s)
        elif s < 0:
            z = (s + 1) / np.sqrt(var_s)
        else:
            z = 0
        
        p_value = 2 * (1 - stats.norm.cdf(abs(z)))
        return z, p_value
    
    mk_z, mk_p = mann_kendall_test(y)
    results['mk_statistic'] = mk_z
    results['mk_pvalue'] = mk_p
    
    has_trend = mk_p < 0.05
    
    # Print hasil
    print(f"\n1. Linear Regression:")
    print(f"   - Slope: {slope:.4f}")
    print(f"   - R-squared: {r_squared:.4f}")
    print(f"   - Trend: {trend_type}")
    print(f"   - Kekuatan: {trend_strength}")
    
    print(f"\n2. Mann-Kendall Test:")
    print(f"   - Z-statistic: {mk_z:.4f}")
    print(f"   - P-value: {mk_p:.4f}")
    print(f"   - Trend Signifikan: {'YA' if has_trend else 'TIDAK'} (α=0.05)")
    
    results['has_trend'] = has_trend
    return results

def analyze_seasonality(ts_data, column='quantity', period=12):
    """Analisis SEASONALITY"""
    print("\n" + "="*70)
    print("ANALISIS SEASONALITY")
    print("="*70)
    
    results = {}
    
    if len(ts_data) < 2 * period:
        print(f"\n⚠ Data terlalu sedikit (minimal {2*period} periode)")
        results['sufficient_data'] = False
        return results
    
    results['sufficient_data'] = True
    
    # 1. Seasonal Decomposition
    try:
        decomposition = seasonal_decompose(
            ts_data[column], 
            model='additive', 
            period=period,
            extrapolate_trend='freq'
        )
        
        seasonal_strength = np.var(decomposition.seasonal) / np.var(decomposition.resid + decomposition.seasonal)
        results['seasonal_strength'] = seasonal_strength
        results['decomposition'] = decomposition
        
        print(f"\n1. Seasonal Decomposition:")
        print(f"   - Seasonal Strength: {seasonal_strength:.4f}")
        print(f"   - Status: {'MUSIMAN' if seasonal_strength > 0.3 else 'NON-MUSIMAN'}")
    except Exception as e:
        print(f"\n1. Seasonal Decomposition: Error - {e}")
        results['seasonal_strength'] = 0
    
    # 2. Autocorrelation Test (ACF)
    if len(ts_data) >= period + 1:
        acf_lag = ts_data[column].autocorr(lag=period)
        results['acf_seasonal'] = acf_lag
        
        print(f"\n2. Autocorrelation Test (Lag {period}):")
        print(f"   - ACF Value: {acf_lag:.4f}")
        print(f"   - Status: {'MUSIMAN' if abs(acf_lag) > 0.3 else 'NON-MUSIMAN'}")
    
    # 3. Coefficient of Variation by Period
    ts_copy = ts_data.copy()
    if period == 12:
        ts_copy['period_unit'] = ts_copy.index.month
    elif period == 4:
        ts_copy['period_unit'] = ts_copy.index.quarter
    elif period == 7:
        ts_copy['period_unit'] = ts_copy.index.dayofweek
    else:
        ts_copy['period_unit'] = ts_copy.index.dayofyear % period
    
    cv_by_period = ts_copy.groupby('period_unit')[column].agg(['mean', 'std'])
    cv_by_period['cv'] = cv_by_period['std'] / cv_by_period['mean']
    avg_cv = cv_by_period['cv'].mean()
    
    results['cv_seasonal'] = avg_cv
    results['cv_by_period'] = cv_by_period
    
    print(f"\n3. Coefficient of Variation:")
    print(f"   - Avg CV: {avg_cv:.4f}")
    print(f"   - Status: {'MUSIMAN' if avg_cv > 0.5 else 'NON-MUSIMAN'}")
    
    # 4. Friedman Test (non-parametric)
    # Uji apakah ada perbedaan signifikan antar periode
    period_groups = [ts_copy[ts_copy['period_unit'] == p][column].values 
                     for p in ts_copy['period_unit'].unique() if len(ts_copy[ts_copy['period_unit'] == p]) > 0]
    
    # Pastikan semua grup punya panjang yang sama
    min_len = min([len(g) for g in period_groups])
    if min_len > 1:
        period_groups_trimmed = [g[:min_len] for g in period_groups]
        friedman_stat, friedman_p = stats.friedmanchisquare(*period_groups_trimmed)
        
        results['friedman_stat'] = friedman_stat
        results['friedman_pvalue'] = friedman_p
        
        print(f"\n4. Friedman Test:")
        print(f"   - Chi-square: {friedman_stat:.4f}")
        print(f"   - P-value: {friedman_p:.4f}")
        print(f"   - Seasonality Signifikan: {'YA' if friedman_p < 0.05 else 'TIDAK'} (α=0.05)")
    
    # Kesimpulan
    seasonal_votes = sum([
        results.get('seasonal_strength', 0) > 0.3,
        abs(results.get('acf_seasonal', 0)) > 0.3,
        results.get('cv_seasonal', 0) > 0.5
    ])
    
    results['is_seasonal'] = seasonal_votes >= 2
    results['seasonal_score'] = seasonal_votes / 3
    
    print(f"\n{'KESIMPULAN SEASONALITY':-^70}")
    print(f"{'MUSIMAN' if results['is_seasonal'] else 'NON-MUSIMAN'} (Skor: {results['seasonal_score']:.0%})")
    
    return results

def analyze_cycle(ts_data, column='quantity'):
    """Analisis CYCLE (Siklus)"""
    print("\n" + "="*70)
    print("ANALISIS CYCLE (SIKLUS)")
    print("="*70)
    
    results = {}
    
    # 1. Spectral Analysis (FFT - Fast Fourier Transform)
    # Mencari frekuensi dominan dalam data
    y = ts_data[column].values
    n = len(y)
    
    # Hilangkan trend dulu
    from scipy.signal import detrend
    y_detrended = detrend(y)
    
    # FFT
    fft_vals = np.fft.fft(y_detrended)
    fft_freq = np.fft.fftfreq(n)
    
    # Ambil hanya frekuensi positif
    positive_freq_idx = np.where(fft_freq > 0)
    freqs = fft_freq[positive_freq_idx]
    power = np.abs(fft_vals[positive_freq_idx]) ** 2
    
    # Cari 3 frekuensi dominan
    top_idx = np.argsort(power)[-3:][::-1]
    dominant_freqs = freqs[top_idx]
    dominant_periods = 1 / dominant_freqs
    dominant_power = power[top_idx]
    
    results['dominant_periods'] = dominant_periods
    results['dominant_power'] = dominant_power
    
    print(f"\n1. Spectral Analysis (FFT):")
    print(f"   Top 3 Siklus Dominan:")
    for i, (period, pwr) in enumerate(zip(dominant_periods, dominant_power), 1):
        print(f"   {i}. Periode: {period:.1f} bulan (Power: {pwr:.2e})")
    
    # 2. Autocorrelation Function (ACF) untuk deteksi siklus
    acf_vals = acf(y_detrended, nlags=min(len(y)//2, 50), fft=True)
    
    # Cari peak di ACF (selain lag 0)
    peaks, properties = signal.find_peaks(acf_vals[1:], height=0.3, distance=2)
    peaks = peaks + 1  # Adjust karena kita skip lag 0
    
    if len(peaks) > 0:
        cycle_periods = peaks[:3]  # Ambil 3 peak pertama
        results['acf_cycles'] = cycle_periods
        
        print(f"\n2. Autocorrelation Function (ACF):")
        print(f"   Siklus terdeteksi pada lag:")
        for lag in cycle_periods:
            print(f"   - Lag {lag} bulan (ACF: {acf_vals[lag]:.3f})")
    else:
        print(f"\n2. Autocorrelation Function (ACF):")
        print(f"   - Tidak ada siklus signifikan terdeteksi")
        results['acf_cycles'] = []
    
    # 3. Moving Average untuk smoothing dan deteksi siklus
    window_sizes = [3, 6, 12]
    results['moving_averages'] = {}
    
    print(f"\n3. Moving Average Analysis:")
    for window in window_sizes:
        if len(y) >= window:
            ma = pd.Series(y).rolling(window=window).mean()
            results['moving_averages'][window] = ma
            print(f"   - MA({window}): Tersedia untuk analisis")
    
    # Kesimpulan
    has_cycle = len(results.get('acf_cycles', [])) > 0
    results['has_cycle'] = has_cycle
    
    print(f"\n{'KESIMPULAN CYCLE':-^70}")
    if has_cycle:
        print(f"SIKLUS TERDETEKSI - Periode dominan: {results['acf_cycles'][0]} bulan")
    else:
        print(f"TIDAK ADA SIKLUS SIGNIFIKAN")
    
    return results

def analyze_stationarity(ts_data, column='quantity'):
    """Analisis Stationarity (untuk konfirmasi trend)"""
    print("\n" + "="*70)
    print("ANALISIS STATIONARITY")
    print("="*70)
    
    y = ts_data[column].values
    
    # Augmented Dickey-Fuller Test
    adf_result = adfuller(y, autolag='AIC')
    
    print(f"\nAugmented Dickey-Fuller Test:")
    print(f"   - ADF Statistic: {adf_result[0]:.4f}")
    print(f"   - P-value: {adf_result[1]:.4f}")
    print(f"   - Critical Values:")
    for key, value in adf_result[4].items():
        print(f"     {key}: {value:.3f}")
    
    is_stationary = adf_result[1] < 0.05
    
    print(f"\n   Status: {'STASIONER' if is_stationary else 'NON-STASIONER'}")
    print(f"   (Data stasioner = tidak ada trend/seasonality yang kuat)")
    
    return {'is_stationary': is_stationary, 'adf_pvalue': adf_result[1]}

def visualize_characteristics(ts_data, trend_results, season_results, cycle_results, column='quantity'):
    """Visualisasi semua karakteristik"""
    
    fig = plt.figure(figsize=(20, 16))
    
    # 1. Original Time Series dengan Trend Line
    ax1 = plt.subplot(4, 2, 1)
    ax1.plot(ts_data.index, ts_data[column], 'b-', linewidth=1.5, label='Data Asli')
    if 'trend_line' in trend_results:
        ax1.plot(ts_data.index, trend_results['trend_line'], 'r--', linewidth=2, label='Trend Line')
    ax1.set_title('Time Series dengan Trend', fontsize=12, fontweight='bold')
    ax1.set_ylabel(column.title())
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Seasonal Decomposition (jika ada)
    if season_results.get('sufficient_data') and 'decomposition' in season_results:
        decomp = season_results['decomposition']
        
        # Trend
        ax2 = plt.subplot(4, 2, 2)
        ax2.plot(ts_data.index, decomp.trend)
        ax2.set_title('Komponen Trend (dari Decomposition)', fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        # Seasonal
        ax3 = plt.subplot(4, 2, 3)
        ax3.plot(ts_data.index, decomp.seasonal)
        ax3.set_title('Komponen Seasonal', fontsize=12, fontweight='bold')
        ax3.grid(True, alpha=0.3)
        
        # Residual
        ax4 = plt.subplot(4, 2, 4)
        ax4.plot(ts_data.index, decomp.resid)
        ax4.set_title('Komponen Residual (Noise)', fontsize=12, fontweight='bold')
        ax4.grid(True, alpha=0.3)
    
    # 3. Autocorrelation Function
    ax5 = plt.subplot(4, 2, 5)
    acf_vals = acf(ts_data[column].values, nlags=min(len(ts_data)//2, 40))
    ax5.stem(range(len(acf_vals)), acf_vals, basefmt=' ')
    ax5.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
    ax5.axhline(y=1.96/np.sqrt(len(ts_data)), color='r', linestyle='--', linewidth=1)
    ax5.axhline(y=-1.96/np.sqrt(len(ts_data)), color='r', linestyle='--', linewidth=1)
    ax5.set_title('Autocorrelation Function (ACF)', fontsize=12, fontweight='bold')
    ax5.set_xlabel('Lag')
    ax5.grid(True, alpha=0.3)
    
    # 4. Partial Autocorrelation Function
    ax6 = plt.subplot(4, 2, 6)
    pacf_vals = pacf(ts_data[column].values, nlags=min(len(ts_data)//2, 40))
    ax6.stem(range(len(pacf_vals)), pacf_vals, basefmt=' ')
    ax6.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
    ax6.axhline(y=1.96/np.sqrt(len(ts_data)), color='r', linestyle='--', linewidth=1)
    ax6.axhline(y=-1.96/np.sqrt(len(ts_data)), color='r', linestyle='--', linewidth=1)
    ax6.set_title('Partial Autocorrelation Function (PACF)', fontsize=12, fontweight='bold')
    ax6.set_xlabel('Lag')
    ax6.grid(True, alpha=0.3)
    
    # 5. Seasonal Pattern (jika ada)
    if season_results.get('cv_by_period') is not None:
        ax7 = plt.subplot(4, 2, 7)
        cv_data = season_results['cv_by_period']
        ax7.bar(cv_data.index, cv_data['mean'], color='skyblue', edgecolor='black')
        ax7.set_title('Pola Seasonal (Rata-rata per Periode)', fontsize=12, fontweight='bold')
        ax7.set_xlabel('Periode (Bulan)')
        ax7.set_ylabel('Rata-rata Penjualan')
        ax7.grid(True, alpha=0.3, axis='y')
    
    # 6. Spectral Density (Power Spectrum)
    ax8 = plt.subplot(4, 2, 8)
    from scipy.signal import detrend, periodogram
    y_detrended = detrend(ts_data[column].values)
    freqs, power = periodogram(y_detrended)
    ax8.semilogy(freqs, power)
    ax8.set_title('Power Spectrum (Spectral Analysis)', fontsize=12, fontweight='bold')
    ax8.set_xlabel('Frequency')
    ax8.set_ylabel('Power')
    ax8.grid(True, alpha=0.3)
    
    plt.suptitle('ANALISIS KARAKTERISTIK TIME SERIES LENGKAP', fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    
    filename = f'timeseries_characteristics_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"\n✓ Visualisasi disimpan: {filename}")
    plt.show()

def generate_summary_report(trend_results, season_results, cycle_results, stationarity_results):
    """Generate laporan ringkasan"""
    print("\n" + "="*70)
    print("RINGKASAN KARAKTERISTIK DATA PENJUALAN")
    print("="*70)
    
    print(f"\n{'TREND':-^70}")
    print(f"Tipe: {trend_results.get('trend_type', 'N/A')}")
    print(f"Kekuatan: {trend_results.get('trend_strength', 'N/A')}")
    print(f"Slope: {trend_results.get('slope', 0):.4f}")
    print(f"R²: {trend_results.get('r_squared', 0):.4f}")
    
    print(f"\n{'SEASONALITY':-^70}")
    if season_results.get('sufficient_data'):
        print(f"Status: {'MUSIMAN' if season_results.get('is_seasonal') else 'NON-MUSIMAN'}")
        print(f"Skor Seasonal: {season_results.get('seasonal_score', 0):.0%}")
        print(f"Seasonal Strength: {season_results.get('seasonal_strength', 0):.4f}")
    else:
        print("Data tidak cukup untuk analisis seasonality")
    
    print(f"\n{'CYCLE':-^70}")
    if cycle_results.get('has_cycle'):
        print(f"Status: SIKLUS TERDETEKSI")
        if 'acf_cycles' in cycle_results and len(cycle_results['acf_cycles']) > 0:
            print(f"Periode Dominan: {cycle_results['acf_cycles'][0]} bulan")
    else:
        print("Status: TIDAK ADA SIKLUS SIGNIFIKAN")
    
    print(f"\n{'STATIONARITY':-^70}")
    print(f"Status: {'STASIONER' if stationarity_results.get('is_stationary') else 'NON-STASIONER'}")
    print(f"ADF P-value: {stationarity_results.get('adf_pvalue', 0):.4f}")
    
    print("\n" + "="*70)
    
    # Rekomendasi
    print(f"\n{'REKOMENDASI MODEL FORECASTING':-^70}")
    
    has_trend = trend_results.get('has_trend', False)
    is_seasonal = season_results.get('is_seasonal', False)
    has_cycle = cycle_results.get('has_cycle', False)
    
    if has_trend and is_seasonal:
        print("✓ Model yang Cocok: SARIMA, Holt-Winters, Prophet")
        print("  (Data memiliki trend dan seasonality)")
    elif has_trend and not is_seasonal:
        print("✓ Model yang Cocok: ARIMA, Linear Regression, Prophet")
        print("  (Data memiliki trend tanpa seasonality)")
    elif not has_trend and is_seasonal:
        print("✓ Model yang Cocok: Seasonal Naive, Seasonal ARIMA")
        print("  (Data stasioner dengan seasonality)")
    else:
        print("✓ Model yang Cocok: Simple Moving Average, Naive, ARIMA")
        print("  (Data relatif stabil)")
    
    if has_cycle:
        print("  + Pertimbangkan komponen cycle dalam model")
    
    print("="*70 + "\n")

def main():
    """Fungsi utama"""
    print("\n" + "="*70)
    print("ANALISIS KARAKTERISTIK DATA PENJUALAN")
    print("(TREND, SEASONALITY, CYCLE)")
    print("="*70)
    
    # 1. Koneksi database
    print("\n[1/7] Menghubungkan ke database...")
    conn = connect_db()
    if not conn:
        return
    
    # 2. Ambil data
    print("\n[2/7] Mengambil data penjualan...")
    df = get_sales_data(conn)
    if df is None or len(df) == 0:
        print("✗ Tidak ada data")
        conn.close()
        return
    
    # Tampilkan pilihan
    print("\n" + "="*70)
    print("PILIHAN ANALISIS:")
    print("1. Analisis SEMUA DATA (Total penjualan)")
    print("2. Analisis per PRODUK")
    print("3. Analisis per GUDANG")
    print("="*70)
    
    choice = input("\nPilih (1/2/3): ").strip()
    
    if choice == '2':
        products = df['material'].unique()[:10]
        print("\nProduk tersedia:")
        for p in products:
            print(f"  - {p}")
        product = input("\nMasukkan kode produk: ").strip()
        df = df[df['material'] == product]
        title_suffix = f"Produk {product}"
    elif choice == '3':
        warehouses = df['plant'].unique()[:10]
        print("\nGudang tersedia:")
        for w in warehouses:
            print(f"  - {w}")
        warehouse = input("\nMasukkan kode gudang: ").strip()
        df = df[df['plant'] == warehouse]
        title_suffix = f"Gudang {warehouse}"
    else:
        title_suffix = "Total Penjualan"
    
    # 3. Siapkan time series
    print("\n[3/7] Menyiapkan time series...")
    ts_data = prepare_timeseries(df, freq='M', agg_col='quantity')
    
    if len(ts_data) < 24:
        print("\n⚠ WARNING: Data kurang dari 24 bulan. Hasil analisis mungkin kurang akurat.")
        proceed = input("Lanjutkan? (y/n): ").strip().lower()
        if proceed != 'y':
            conn.close()
            return
    
    # 4. Analisis Trend
    print("\n[4/7] Menganalisis TREND...")
    trend_results = analyze_trend(ts_data)
    
    # 5. Analisis Seasonality
    print("\n[5/7] Menganalisis SEASONALITY...")
    season_results = analyze_seasonality(ts_data, period=12)
    
    # 6. Analisis Cycle
    print("\n[6/7] Menganalisis CYCLE...")
    cycle_results = analyze_cycle(ts_data)
    
    # 7. Analisis Stationarity
    stationarity_results = analyze_stationarity(ts_data)
    
    # 8. Generate Summary
    generate_summary_report(trend_results, season_results, cycle_results, stationarity_results)
    
    # 9. Visualisasi
    print("\n[7/7] Membuat visualisasi...")
    visualize_characteristics(ts_data, trend_results, season_results, cycle_results)
    
    conn.close()
    print("\n✓ Analisis selesai!\n")

if __name__ == "__main__":
    main()