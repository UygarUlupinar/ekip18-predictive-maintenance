from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold

PROJE_KOK = Path(__file__).resolve().parent.parent
dosya = list((PROJE_KOK / "data").rglob("*ai4i*.csv"))[0]
df = pd.read_csv(dosya)

cikarilacak = ["UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"]
hedef_kolon = "Machine failure" if "Machine failure" in df.columns else [
    c for c in df.columns if "failure" in c.lower()
][0]

y = df[hedef_kolon].astype(int).to_numpy()
X = df.drop(columns=[c for c in cikarilacak + [hedef_kolon] if c in df.columns]).copy()

if "Type" in X.columns:
    X["Type"] = X["Type"].map({"L": 0, "M": 1, "H": 2}).fillna(0)

def kolon_bul(anahtar):
    for c in X.columns:
        if anahtar in c.lower():
            return c
    raise KeyError(f"Sütun bulunamadı: {anahtar}")

air_t = kolon_bul("air temp")
proc_t = kolon_bul("process temp")
rpm = kolon_bul("rotational")
torque = kolon_bul("torque")
wear = kolon_bul("tool wear")

# Sadece ham sensörlerden türetilen fiziksel özellikler (sızıntısız)
X["temp_diff_K"] = X[proc_t] - X[air_t]
X["power_W"] = X[torque] * (X[rpm] * 2.0 * np.pi / 60.0)
X["overstrain_Nm_min"] = X[torque] * X[wear]

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Yöntem A: FD001 ile birebir aynı — Kalibrasyon + Sabit EM 5:1 Eşiği (p* = 0.20)
cal_f1, cal_prec, cal_rec = [], [], []
# Yöntem B: Balanced model + düşük eşik (0.20) karşılaştırması
bal_f1, bal_prec, bal_rec = [], [], []

for tr_idx, va_idx in skf.split(X, y):
    # A) Kalibreli + EM p*=0.20
    temel = HistGradientBoostingClassifier(
        max_iter=300, max_depth=6, learning_rate=0.05, min_samples_leaf=20, random_state=42
    )
    kalibreli = CalibratedClassifierCV(estimator=temel, method="isotonic", cv=3)
    kalibreli.fit(X.iloc[tr_idx], y[tr_idx])
    p_cal = (kalibreli.predict_proba(X.iloc[va_idx])[:, 1] >= 0.20).astype(int)
    cal_f1.append(f1_score(y[va_idx], p_cal) * 100)
    cal_prec.append(precision_score(y[va_idx], p_cal) * 100)
    cal_rec.append(recall_score(y[va_idx], p_cal) * 100)

    # B) Balanced + p=0.20
    dengeli = HistGradientBoostingClassifier(
        max_iter=300, max_depth=6, learning_rate=0.05, min_samples_leaf=20,
        class_weight="balanced", random_state=42
    )
    dengeli.fit(X.iloc[tr_idx], y[tr_idx])
    p_bal = (dengeli.predict_proba(X.iloc[va_idx])[:, 1] >= 0.20).astype(int)
    bal_f1.append(f1_score(y[va_idx], p_bal) * 100)
    bal_prec.append(precision_score(y[va_idx], p_bal) * 100)
    bal_rec.append(recall_score(y[va_idx], p_bal) * 100)

print("=== YÖNTEM A: Kalibreli HGB + Sabit EM Eşiği (p* = 0.20, 5-Katlı CV) ===")
print(f"F1         : %{np.mean(cal_f1):.2f} (±{np.std(cal_f1):.2f})")
print(f"Kesinlik   : %{np.mean(cal_prec):.2f} (±{np.std(cal_prec):.2f})")
print(f"Duyarlılık : %{np.mean(cal_rec):.2f} (±{np.std(cal_rec):.2f})")

print("\n=== YÖNTEM B: Balanced HGB + Sabit Eşik (0.20, 5-Katlı CV) ===")
print(f"F1         : %{np.mean(bal_f1):.2f} (±{np.std(bal_f1):.2f})")
print(f"Kesinlik   : %{np.mean(bal_prec):.2f} (±{np.std(bal_prec):.2f})")
print(f"Duyarlılık : %{np.mean(bal_rec):.2f} (±{np.std(bal_rec):.2f})")