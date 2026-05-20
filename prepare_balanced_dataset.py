import pandas as pd

# ====================================
# HER SINIFTAN ALINACAK VERİ SAYISI
# ====================================

SAMPLE_SIZE = 6536

# ====================================
# DOSYALAR VE LABEL'LAR
# ====================================

files = {
    "BenignTraffic3.pcap.csv": 0,
    "DDoS-ICMP_Flood3.pcap.csv": 1,
    "DDoS-UDP_Flood18.pcap.csv": 2,
    "Recon-PortScan.pcap.csv": 3,
    "DoS-SYN_Flood4.pcap.csv": 4
}

# ====================================
# TÜM VERİLERİ TUTACAK LİSTE
# ====================================

all_data = []

# ====================================
# CSV DOSYALARINI OKU
# ====================================

for file_name, label in files.items():

    print(f"\nOkunuyor: {file_name}")

    try:
        df = pd.read_csv(
            file_name,
            low_memory=False
        )

    except:
        df = pd.read_csv(
            file_name,
            sep=';',
            low_memory=False
        )

    print("Orijinal Shape:", df.shape)

    # ====================================
    # HER SINIFTAN 6536 VERİ ÇEK
    # ====================================

    df = df.sample(
        n=min(SAMPLE_SIZE, len(df)),
        random_state=42
    )

    print("Sample sonrası:", df.shape)

    # ====================================
    # LABEL EKLE
    # ====================================

    df["label"] = label

    # ====================================
    # LİSTEYE EKLE
    # ====================================

    all_data.append(df)

# ====================================
# TÜM VERİLERİ BİRLEŞTİR
# ====================================

final_df = pd.concat(
    all_data,
    ignore_index=True
)

# ====================================
# SHUFFLE
# ====================================

final_df = final_df.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

# ====================================
# BİLGİLERİ YAZDIR
# ====================================

print("\nFinal Shape:", final_df.shape)

print("\nSınıf dağılımı:")

print(final_df["label"].value_counts())

# ====================================
# CSV KAYDET
# ====================================

final_df.to_csv(
    "balanced_iot_dataset.csv",
    index=False
)

print("\nbalanced_iot_dataset.csv oluşturuldu.")