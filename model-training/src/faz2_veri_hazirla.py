from pathlib import Path
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

# 1. Dosya yollarını otomatik bul (hangi klasörden çalıştırırsan çalışsın bozulmaz)
PROJE_KOK = Path(__file__).resolve().parent.parent
HAM_VERI_YOLU = PROJE_KOK / "data" / "raw" / "train_FD001.txt"
ISLENMIS_KLASOR = PROJE_KOK / "data" / "processed"
ISLENMIS_KLASOR.mkdir(parents=True, exist_ok=True)

# 2. Sütun isimlerini tanımla ve veriyi oku
sutunlar = (
    ["unit_id", "cycle", "op1", "op2", "op3"]
    + [f"s{i}" for i in range(1, 22)]
)

df = pd.read_csv(HAM_VERI_YOLU, sep=r"\s+", header=None, names=sutunlar)
print(f"Ham veri yüklendi! Satır sayısı: {len(df)}, Motor sayısı: {df['unit_id'].nunique()}")

# 3. Hiç değişmeyen (sabit) sensörleri tespit et ve ele
sensor_sutunlari = [f"s{i}" for i in range(1, 22)]
sabit_sensorler = [s for s in sensor_sutunlari if df[s].std() < 0.01]
kalan_sensorler = [s for s in sensor_sutunlari if s not in sabit_sensorler]

print(f"Elenen sabit sensörler ({len(sabit_sensorler)} adet): {sabit_sensorler}")
print(f"Kalan bilgi taşıyan sensörler ({len(kalan_sensorler)} adet): {kalan_sensorler}")

# Sadece ihtiyacımız olan sütunları tutalım (op ayarları FD001'de tek koşul olduğu için sabit/çok küçük)
df = df[["unit_id", "cycle"] + kalan_sensorler].copy()

# 4. Cevap anahtarını oluştur: RUL (125 üst sınırlı) ve fail_30 (RUL <= 30)
max_cycle = df.groupby("unit_id")["cycle"].transform("max")
df["RUL"] = (max_cycle - df["cycle"]).clip(upper=125)
df["fail_30"] = (df["RUL"] <= 30).astype(int)

# 5. Motor bazlı bölme (%80 eğitim = 80 motor, %20 doğrulama = 20 motor)
splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
train_idx, val_idx = next(splitter.split(df, groups=df["unit_id"]))

train_df = df.iloc[train_idx].copy()
val_df = df.iloc[val_idx].copy()

# 6. Veri sızıntısı kilidi: Eğitim ve doğrulama motorlarının kesişimi 0 olmalı (R1)
train_motorlari = set(train_df["unit_id"].unique())
val_motorlari = set(val_df["unit_id"].unique())
kesisim = train_motorlari.intersection(val_motorlari)

assert len(kesisim) == 0, "HATA: Eğitim ve doğrulama setinde ortak motor var!"

print("\n--- BÖLME VE KONTROL SONUÇLARI ---")
print(f"Eğitim motor sayısı   : {len(train_motorlari)} (Satır: {len(train_df)})")
print(f"Doğrulama motor sayısı: {len(val_motorlari)} (Satır: {len(val_df)})")
print(f"Ortak motor sayısı    : {len(kesisim)} (Veri sızıntısı yok!)")
print(f"Eğitim setinde riskli (fail_30=1) satır oranı: %{train_df['fail_30'].mean()*100:.1f}")

# 7. Temizlenmiş dosyaları data/processed klasörüne kaydet
train_df.to_csv(ISLENMIS_KLASOR / "fd001_train.csv", index=False)
val_df.to_csv(ISLENMIS_KLASOR / "fd001_val.csv", index=False)

print("\nBaşarılı! Dosyalar 'data/processed/' klasörüne kaydedildi.")