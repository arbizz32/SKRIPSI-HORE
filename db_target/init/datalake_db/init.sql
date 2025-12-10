-- 1. Tabel master customer
CREATE TABLE IF NOT EXISTS sap_customer (
    kode_customer VARCHAR PRIMARY KEY,
    nama_usaha TEXT,
    nama_customer TEXT,
    alamat_usaha TEXT,
    no_telp VARCHAR,
    no_hp VARCHAR,
    npwp_pemilik VARCHAR,
    email1 VARCHAR,
    email2 VARCHAR,
    kabupaten VARCHAR,
    kode_pos VARCHAR,
    no_fax VARCHAR,
    created_at DATE,
    updated_at DATE,
    id_bisko VARCHAR,
    status VARCHAR,
    created_by VARCHAR,
    updated_by VARCHAR,
    tgl_daftar DATE,
    no_sppkp VARCHAR,
    nama_sppkp VARCHAR,
    alamat_sppkp TEXT,
    bu_group VARCHAR,
    id_nik VARCHAR,
    npwp_alamat TEXT,
    po_box_lobby TEXT,
    previous_acct VARCHAR
);

-- 2. Tabel relasi customer dengan sales area
CREATE TABLE IF NOT EXISTS sap_customer_sales_area (
    id_sales_area SERIAL PRIMARY KEY,
    kode_customer VARCHAR REFERENCES sap_customer(kode_customer) ON DELETE CASCADE,
    sales_org VARCHAR,
    distribution_channel VARCHAR,
    division VARCHAR,
    id_cabang VARCHAR,
    sales_office VARCHAR,
    sales_district VARCHAR,
    incoterm VARCHAR,
    incoterm_loc VARCHAR,
    zterm VARCHAR,
    credit_limit NUMERIC,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (kode_customer, division)
);

-- 3. Tabel relasi untuk SHIPTO, PAYER, CRO
CREATE TABLE IF NOT EXISTS sap_customer_partner (
    id SERIAL PRIMARY KEY,
    id_sales_area INT REFERENCES sap_customer_sales_area(id_sales_area) ON DELETE CASCADE,
    kode_customer VARCHAR REFERENCES sap_customer(kode_customer) ON DELETE CASCADE,
    id_relation VARCHAR,
    tipe VARCHAR CHECK (tipe IN ('SHIPTO', 'PAYER', 'CRO')),
    division VARCHAR
);

-- 4. Tabel data master material
CREATE TABLE IF NOT EXISTS sap_material (
    material VARCHAR PRIMARY KEY,
    description TEXT,
    division VARCHAR,
    material_type VARCHAR,
    material_group VARCHAR,
    gross_weight NUMERIC,
    net_weight NUMERIC,
    base_unit VARCHAR,
    created_on DATE,
    last_change DATE,
    mat_stat VARCHAR
);

-- 5. Tabel data material per cabang
CREATE TABLE IF NOT EXISTS sap_material_plant (
    material VARCHAR,
    plant VARCHAR,
    storage_location VARCHAR,
    valuation_type VARCHAR,
    profit_center VARCHAR,
    PRIMARY KEY (material, plant)
);
