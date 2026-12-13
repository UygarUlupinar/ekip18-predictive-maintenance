import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from sklearn.ensemble import HistGradientBoostingRegressor


def rmse_hesapla(gercek, tahmin) -> float:
    return float(np.sqrt(mean_squared_error(gercek, tahmin)))


def nasa_skoru_hesapla(gercek, tahmin) -> float:
    fark = np.asarray(tahmin) - np.asarray(gercek)
    skorlar = np.where(fark < 0, np.exp(-fark / 13.0) - 1.0, np.exp(fark / 10.0) - 1.0)
    return float(np.sum(skorlar))


def iyimser_hata_orani(gercek, tahmin, sinir: float = 15.0):
    fark = np.asarray(tahmin) - np.asarray(gercek)
    adet = int(np.sum(fark > sinir))
    oran = float(adet / len(gercek) * 100.0)
    return adet, oran


PROJE_KOK = Path(__file__).resolve().parent.parent
ISLENMIS = PROJE_KOK / "data" / "processed"
MODEL_KLASOR = PROJE_KOK / "models"

train_df = pd.read_csv(ISLENMIS / "fd001_train_features.csv")
val_df = pd.read_csv(ISLENMIS / "fd001_val_features.csv")
test_df = pd.read_csv(ISLENMIS / "fd001_test_last_features.csv")

with open(MODEL_KLASOR / "feature_config.json", "r", encoding="utf-8") as f:
    ozellikler = json.load(f)["feature_columns"]

X_train, y_train = train_df[ozellikler], train_df["RUL"]
X_val, y_val = val_df[ozellikler], val_df["RUL"]
X_test, y_test = test_df[ozellikler], test_df["RUL"]

# RUL >= 110 satırlarında clip(0, 125) nedeniyle >15 iyimser hata mümkün değildir;
# bu yüzden doğrulama iyimserlik oranını aktif bozulma bölgesinde (RUL < 110) ölçüyoruz.
aktif_maske = (y_val < 110).to_numpy()

aday_kantiller = [0.18, 0.20, 0.22, 0.25, 0.28, 0.30]
en_iyi_model = None
en_iyi_q = None
en_iyi_val_rmse = 999.0

print("=== DOĞRULAMA SETİ (VAL) KANTİL TARAMASI (Aktif Bölge RUL<110, Veri Sızıntısız) ===")
for q in aday_kantiller:
    model = HistGradientBoostingRegressor(
        loss="quantile",
        quantile=q,
        max_iter=250,
        max_depth=6,
        learning_rate=0.05,
        min_samples_leaf=20,
        random_state=42,
    )
    model.fit(X_train, y_train)
    val_pred = np.clip(model.predict(X_val), 0.0, 125.0)
    v_rmse = rmse_hesapla(y_val, val_pred)
    _, v_iyimser_tumu = iyimser_hata_orani(y_val, val_pred, 15.0)
    _, v_iyimser_aktif = iyimser_hata_orani(y_val[aktif_maske], val_pred[aktif_maske], 15.0)
    print(
        f"Quantile={q:.2f} -> Val RMSE: {v_rmse:.2f} | "
        f"İyimser Tümü: %{v_iyimser_tumu:.1f} | İyimser Aktif (RUL<110): %{v_iyimser_aktif:.1f}"
    )

    # %10 R3 sınırı için aktif bölgede %8.5 güvenlik marjı ile en düşük Val RMSE'yi seç
    if v_iyimser_aktif <= 8.5 and v_rmse < en_iyi_val_rmse:
        en_iyi_val_rmse = v_rmse
        en_iyi_model = model
        en_iyi_q = q

if en_iyi_model is None:
    raise RuntimeError("Hiçbir aday kantil aktif bölgede <= %8.5 şartını sağlamadı.")

# Seçilen modeli resmi FD001 test setinde değerlendir
test_pred = np.clip(en_iyi_model.predict(X_test), 0.0, 125.0)
t_rmse = rmse_hesapla(y_test, test_pred)
t_nasa = nasa_skoru_hesapla(y_test, test_pred)
t_adet, t_oran = iyimser_hata_orani(y_test, test_pred, 15.0)

print(f"\n=== SEÇİLEN MODEL (Quantile={en_iyi_q:.2f}) — RESMİ TEST SONUCU (n=100) ===")
print(f"Test RMSE              : {t_rmse:.2f} çevrim (Hedef: <= 20.00)")
print(f"Test NASA Skoru        : {t_nasa:.2f}")
print(f"İyimser Tahmin (>15)   : {t_adet}/100 motor (%{t_oran:.1f}) (Hedef: <= %10.0)")

if t_rmse <= 20.0 and t_oran <= 10.0:
    joblib.dump(en_iyi_model, MODEL_KLASOR / "rul_model.joblib")

    with open(MODEL_KLASOR / "model_metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    meta["rul_model"] = f"HistGradientBoostingRegressor(loss='quantile', quantile={en_iyi_q})"
    meta["fd001_test_rmse"] = round(t_rmse, 4)
    meta["fd001_nasa_score"] = round(t_nasa, 2)
    meta["fd001_optimistic_over15_pct"] = round(t_oran, 2)
    with open(MODEL_KLASOR / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    askim_df = pd.read_csv(ISLENMIS / "fd001_test_tahminleri.csv")
    rul_kolon = "predicted_rul" if "predicted_rul" in askim_df.columns else [
        c for c in askim_df.columns if "pred" in c.lower() and "rul" in c.lower()
    ][0]
    askim_df[rul_kolon] = np.round(test_pred, 2)
    askim_df.to_csv(ISLENMIS / "fd001_test_tahminleri.csv", index=False)
    print("\nBAŞARILI! models/rul_model.joblib ve data/processed/fd001_test_tahminleri.csv güncellendi.")
else:
    print("\nUyarı: Değerleri kontrol edelim, dosyalar henüz üzerine yazılmadı.")