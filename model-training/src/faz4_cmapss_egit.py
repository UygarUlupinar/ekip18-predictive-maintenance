import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_squared_error,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupKFold


def rmse_hesapla(gercek, tahmin) -> float:
    return float(np.sqrt(mean_squared_error(gercek, tahmin)))


def nasa_skoru_hesapla(gercek, tahmin) -> float:
    """
    NASA asimetrik puanlama fonksiyonu (S1):
    Geç tahminleri (tahmin > gerçek) erken tahminlere göre daha ağır cezalandırır.
    Düşük olması daha iyidir.
    """
    fark = np.asarray(tahmin) - np.asarray(gercek)
    skorlar = np.where(fark < 0, np.exp(-fark / 13.0) - 1.0, np.exp(fark / 10.0) - 1.0)
    return float(np.sum(skorlar))


# 1. Klasör ve dosyaları yükle
PROJE_KOK = Path(__file__).resolve().parent.parent
ISLENMIS_KLASOR = PROJE_KOK / "data" / "processed"
MODEL_KLASOR = PROJE_KOK / "models"

train_df = pd.read_csv(ISLENMIS_KLASOR / "fd001_train_features.csv")
val_df = pd.read_csv(ISLENMIS_KLASOR / "fd001_val_features.csv")
test_df = pd.read_csv(ISLENMIS_KLASOR / "fd001_test_last_features.csv")

with open(MODEL_KLASOR / "feature_config.json", "r", encoding="utf-8") as f:
    ozellikler = json.load(f)["feature_columns"]

X_train, y_rul_train, y_cls_train = train_df[ozellikler], train_df["RUL"], train_df["fail_30"]
X_val, y_rul_val, y_cls_val = val_df[ozellikler], val_df["RUL"], val_df["fail_30"]
X_test, y_rul_test, y_cls_test = test_df[ozellikler], test_df["RUL"], test_df["fail_30"]

# ==============================================================================
# BÖLÜM A: SABİT ORTALAMA TEMEL MODELİ (BASELINE - R1 KIYASLAMA TABANI)
# ==============================================================================
sabit_ortalama = np.full(len(y_rul_test), y_rul_train.mean())
baseline_rmse = rmse_hesapla(y_rul_test, sabit_ortalama)
baseline_nasa = nasa_skoru_hesapla(y_rul_test, sabit_ortalama)

print("=== 1. SABİT ORTALAMA TEMEL MODELİ (FD001 TEST) ===")
print(f"Baseline RMSE       : {baseline_rmse:.2f} çevrim")
print(f"Baseline NASA Skoru : {baseline_nasa:.2f}")

# ==============================================================================
# BÖLÜM B: RUL TAHMİN MODELLERİ (RANDOM FOREST vs GRADIENT BOOSTING)
# ==============================================================================
print("\n=== 2. RUL REGRESYON MODELLERİ EĞİTİLİYOR ===")

rf_reg = RandomForestRegressor(
    n_estimators=200,
    max_depth=14,
    min_samples_leaf=4,
    random_state=42,
    n_jobs=-1,
)
rf_reg.fit(X_train, y_rul_train)
rf_val_rmse = rmse_hesapla(y_rul_val, rf_reg.predict(X_val))

gb_reg = HistGradientBoostingRegressor(
    max_iter=250,
    max_depth=6,
    learning_rate=0.05,
    min_samples_leaf=20,
    random_state=42,
)
gb_reg.fit(X_train, y_rul_train)
gb_val_rmse = rmse_hesapla(y_rul_val, gb_reg.predict(X_val))

print(f"Random Forest Doğrulama (Val) RMSE     : {rf_val_rmse:.2f} çevrim")
print(f"Gradient Boosting Doğrulama (Val) RMSE : {gb_val_rmse:.2f} çevrim")

# Doğrulama setinde en iyi olanı seç (Test setine bakarak seçim yapılmaz!)
if gb_val_rmse < rf_val_rmse:
    en_iyi_reg = gb_reg
    en_iyi_reg_ad = "HistGradientBoostingRegressor"
else:
    en_iyi_reg = rf_reg
    en_iyi_reg_ad = "RandomForestRegressor"

test_rul_tahmin = np.clip(en_iyi_reg.predict(X_test), 0, 125)
test_rmse = rmse_hesapla(y_rul_test, test_rul_tahmin)
test_nasa = nasa_skoru_hesapla(y_rul_test, test_rul_tahmin)
iyilesme_yuzde = (1.0 - test_rmse / baseline_rmse) * 100.0

print(f"\n-> Seçilen RUL Modeli : {en_iyi_reg_ad}")
print(f"Resmi Test RMSE       : {test_rmse:.2f} çevrim (Hedef: <= 20.00)")
print(f"Baseline'a Göre Düşüş : %{iyilesme_yuzde:.1f} (Hedef: >= %30.0)")
print(f"Resmi Test NASA Skoru : {test_nasa:.2f}")

# ==============================================================================
# BÖLÜM C: ERKEN UYARI (RUL <= 30) SINIFLANDIRICI + OLASILIK KALİBRASYONU (R2, K2)
# ==============================================================================
print("\n=== 3. ERKEN UYARI (fail_30) VE KALİBRASYON EĞİTİLİYOR ===")

# Motor bazlı 5 katlı bölme (kalibrasyonda bile veri sızıntısı olmaması için)
gkf = GroupKFold(n_splits=5)
motor_bolmeleri = list(gkf.split(X_train, y_cls_train, groups=train_df["unit_id"]))

rf_cls_temel = RandomForestClassifier(
    n_estimators=200,
    max_depth=12,
    min_samples_leaf=5,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1,
)
rf_cls = CalibratedClassifierCV(rf_cls_temel, method="sigmoid", cv=motor_bolmeleri)
rf_cls.fit(X_train, y_cls_train)
rf_val_pr_auc = average_precision_score(y_cls_val, rf_cls.predict_proba(X_val)[:, 1])

gb_cls_temel = HistGradientBoostingClassifier(
    max_iter=200,
    max_depth=6,
    learning_rate=0.05,
    class_weight="balanced",
    random_state=42,
)
gb_cls = CalibratedClassifierCV(gb_cls_temel, method="sigmoid", cv=motor_bolmeleri)
gb_cls.fit(X_train, y_cls_train)
gb_val_pr_auc = average_precision_score(y_cls_val, gb_cls.predict_proba(X_val)[:, 1])

print(f"Random Forest (Kalibre) Val PR-AUC     : {rf_val_pr_auc:.4f}")
print(f"Gradient Boosting (Kalibre) Val PR-AUC : {gb_val_pr_auc:.4f}")

if gb_val_pr_auc > rf_val_pr_auc:
    en_iyi_cls = gb_cls
    en_iyi_cls_ad = "Calibrated HistGradientBoostingClassifier"
else:
    en_iyi_cls = rf_cls
    en_iyi_cls_ad = "Calibrated RandomForestClassifier"

# Doğrulama setinde R2 (>=%85 recall ve en yüksek precision) için en uygun eşiği bul
val_olasilik = en_iyi_cls.predict_proba(X_val)[:, 1]
en_iyi_esik = 0.50
en_iyi_val_precision = -1.0

for esik in np.arange(0.15, 0.85, 0.02):
    val_pred = (val_olasilik >= esik).astype(int)
    rec = recall_score(y_cls_val, val_pred, zero_division=0)
    prec = precision_score(y_cls_val, val_pred, zero_division=0)
    if rec >= 0.85 and prec > en_iyi_val_precision:
        en_iyi_val_precision = prec
        en_iyi_esik = float(esik)

test_olasilik = en_iyi_cls.predict_proba(X_test)[:, 1]

print(f"\n-> Seçilen Sınıflandırıcı: {en_iyi_cls_ad}")
for etiket, esik in [("Doğrulamadan Seçilen Eşik", en_iyi_esik), ("EM Maliyet Eşiği (5:1 -> p*=0.20)", 0.20)]:
    tahmin_ikili = (test_olasilik >= esik).astype(int)
    rec = recall_score(y_cls_test, tahmin_ikili, zero_division=0)
    prec = precision_score(y_cls_test, tahmin_ikili, zero_division=0)
    f1 = f1_score(y_cls_test, tahmin_ikili, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_cls_test, tahmin_ikili).ravel()
    print(f"\n[{etiket} = {esik:.2f}]")
    print(f"  Duyarlılık (Recall) : %{rec*100:.1f} (Hedef: >= %85.0)")
    print(f"  Kesinlik (Precision): %{prec*100:.1f} (Hedef: >= %70.0, İdeal: %75-80+)")
    print(f"  F1 Skoru            : %{f1*100:.1f}")
    print(f"  Karmaşıklık Matrisi : TP={tp}, FP={fp}, FN={fn}, TN={tn}")

# ==============================================================================
# BÖLÜM D: AÇIKLANABİLİRLİK (ÖZELLİK ÖNEMLERİ - R9)
# ==============================================================================
print("\n=== 4. ÖZELLİK ÖNEMLERİ HESAPLANIYOR (R9) ===")
if hasattr(en_iyi_reg, "feature_importances_"):
    onemler = en_iyi_reg.feature_importances_
else:
    perm = permutation_importance(en_iyi_reg, X_val, y_rul_val, n_repeats=5, random_state=42, n_jobs=-1)
    onemler = np.maximum(perm.importances_mean, 0.0)

onemler = onemler / (np.sum(onemler) + 1e-12)
onem_sozluk = {ad: float(skor) for ad, skor in zip(ozellikler, onemler)}
sirali_onem = sorted(onem_sozluk.items(), key=lambda x: x[1], reverse=True)

print("Modele en çok etki eden ilk 5 özellik:")
for ad, skor in sirali_onem[:5]:
    print(f"  - {ad}: %{skor*100:.2f}")

# ==============================================================================
# BÖLÜM E: MODELLERİ VE AŞKIM'IN EM SİMÜLASYON DOSYASINI KAYDET
# ==============================================================================
joblib.dump(en_iyi_reg, MODEL_KLASOR / "rul_model.joblib")
joblib.dump(en_iyi_cls, MODEL_KLASOR / "fail30_model.joblib")

with open(MODEL_KLASOR / "feature_importance.json", "w", encoding="utf-8") as f:
    json.dump(onem_sozluk, f, indent=2)

with open(MODEL_KLASOR / "model_metadata.json", "w", encoding="utf-8") as f:
    json.dump(
        {
            "rul_model": en_iyi_reg_ad,
            "cls_model": en_iyi_cls_ad,
            "recommended_threshold": en_iyi_esik,
            "fd001_test_rmse": test_rmse,
            "fd001_baseline_rmse": baseline_rmse,
            "fd001_nasa_score": test_nasa,
        },
        f,
        indent=2,
    )

# Aşkım'ın 100 motorluk maliyet/OEE simülasyonu için temiz çıktı tablosu
askim_df = pd.DataFrame(
    {
        "unit_id": test_df["unit_id"],
        "last_cycle": test_df["cycle"],
        "true_rul": y_rul_test,
        "predicted_rul": np.round(test_rul_tahmin, 2),
        "true_fail_30": y_cls_test,
        "failure_prob_30": np.round(test_olasilik, 4),
    }
)
askim_df.to_csv(ISLENMIS_KLASOR / "fd001_test_tahminleri.csv", index=False)

print("\n--- C-MAPSS EĞİTİMİ TAMAMLANDI ---")
print("Kaydedilen modeller : models/rul_model.joblib, models/fail30_model.joblib")
print("Aşkım için tahminler: data/processed/fd001_test_tahminleri.csv")