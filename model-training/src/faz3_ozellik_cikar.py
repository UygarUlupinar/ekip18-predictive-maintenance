import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler

from features import WINDOW_SIZE, kayan_pencere_ozellikleri_cikar

# 1. Klasör yolları
PROJE_KOK = Path(__file__).resolve().parent.parent
HAM_KLASOR = PROJE_KOK / "data" / "raw"
ISLENMIS_KLASOR = PROJE_KOK / "data" / "processed"
MODEL_KLASOR = PROJE_KOK / "models"
MODEL_KLASOR.mkdir(parents=True, exist_ok=True)

# 2. Faz 2'de oluşturulan eğitim ve doğrulama dosyalarını oku
train_df = pd.read_csv(ISLENMIS_KLASOR / "fd001_train.csv")
val_df = pd.read_csv(ISLENMIS_KLASOR / "fd001_val.csv")

sensor_sutunlari = [c for c in train_df.columns if c.startswith("s")]
print(f"Kullanılan sensör sayısı: {len(sensor_sutunlari)} -> {sensor_sutunlari}")

# 3. Eğitim ve doğrulama için kayan pencere (W=20) özelliklerini çıkar
print(f"Kayan pencere özellikleri hesaplanıyor (W={WINDOW_SIZE})...")
train_feat, ozellik_isimleri = kayan_pencere_ozellikleri_cikar(train_df, sensor_sutunlari, WINDOW_SIZE)
val_feat, _ = kayan_pencere_ozellikleri_cikar(val_df, sensor_sutunlari, WINDOW_SIZE)

# 4. Resmi FD001 test setini aynı sensörlerle ve aynı fonksiyonla hazırla (100 test motoru)
tum_sutunlar = ["unit_id", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
test_ham = pd.read_csv(HAM_KLASOR / "test_FD001.txt", sep=r"\s+", header=None, names=tum_sutunlar)
test_ham = test_ham[["unit_id", "cycle"] + sensor_sutunlari].copy()

test_feat_tum, _ = kayan_pencere_ozellikleri_cikar(test_ham, sensor_sutunlari, WINDOW_SIZE)

# Resmi değerlendirmede her test motorunun gözlemlenen SON çevrimi kullanılır
test_son = test_feat_tum.groupby("unit_id", as_index=False).last().sort_values("unit_id").reset_index(drop=True)

# Gerçek RUL cevap anahtarını (RUL_FD001.txt) yanına ekle (dokunmadan, orijinal haliyle)
gercek_rul = pd.read_csv(HAM_KLASOR / "RUL_FD001.txt", header=None, names=["RUL"])["RUL"]
assert len(test_son) == len(gercek_rul), "Test motor sayısı ile RUL satır sayısı uyuşmuyor!"

test_son["RUL"] = gercek_rul.to_numpy()
test_son["fail_30"] = (test_son["RUL"] <= 30).astype(int)

# 5. Ölçekleme (StandardScaler) -> SADECE eğitim setine fit et! (Veri sızıntısını önler)
scaler = StandardScaler()
train_feat[ozellik_isimleri] = scaler.fit_transform(train_feat[ozellik_isimleri])
val_feat[ozellik_isimleri] = scaler.transform(val_feat[ozellik_isimleri])
test_son[ozellik_isimleri] = scaler.transform(test_son[ozellik_isimleri])

# Eksik (NaN) değer kalmadığından emin ol
assert train_feat[ozellik_isimleri].isna().sum().sum() == 0, "Eğitim özelliklerinde NaN var!"
assert val_feat[ozellik_isimleri].isna().sum().sum() == 0, "Doğrulama özelliklerinde NaN var!"
assert test_son[ozellik_isimleri].isna().sum().sum() == 0, "Test özelliklerinde NaN var!"

# 6. Hazır özellik tablolarını ve ölçekleyiciyi kaydet
train_feat.to_csv(ISLENMIS_KLASOR / "fd001_train_features.csv", index=False)
val_feat.to_csv(ISLENMIS_KLASOR / "fd001_val_features.csv", index=False)
test_son.to_csv(ISLENMIS_KLASOR / "fd001_test_last_features.csv", index=False)

joblib.dump(scaler, MODEL_KLASOR / "scaler.joblib")
with open(MODEL_KLASOR / "feature_config.json", "w", encoding="utf-8") as f:
    json.dump(
        {
            "window_size": WINDOW_SIZE,
            "sensor_columns": sensor_sutunlari,
            "feature_columns": ozellik_isimleri,
        },
        f,
        indent=2,
    )

print("\n--- FAZ 3 TAMAMLANDI ---")
print(f"Üretilen özellik sayısı : {len(ozellik_isimleri)} (Beklenen: {len(sensor_sutunlari) * 3})")
print(f"Eğitim tablosu boyutu   : {train_feat.shape}")
print(f"Doğrulama tablosu boyutu: {val_feat.shape}")
print(f"Resmi test (son çevrim) : {test_son.shape} | Riskli motor (RUL<=30): {test_son['fail_30'].sum()} adet")
print("Kaydedilen dosyalar     : data/processed/fd001_*_features.csv ve models/scaler.joblib")