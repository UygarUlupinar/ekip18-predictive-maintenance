from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold

PROJE_KOK = Path(__file__).resolve().parent.parent
AI4I_YOLU = PROJE_KOK / "data" / "raw" / "ai4i2020.csv"

df = pd.read_csv(AI4I_YOLU)
print(f"AI4I 2020 yüklendi! Satır: {len(df)}, Arıza oranı: %{df['Machine failure'].mean()*100:.2f}")

# Kopya çekmeyi önlemek için kimlik ve alt-arıza bayrak sütunlarını çıkar
cikarilacaklar = ["UDI", "Product ID", "Machine failure", "TWF", "HDF", "PWF", "OSF", "RNF"]
X = df.drop(columns=[c for c in cikarilacaklar if c in df.columns]).copy()
y = df["Machine failure"].astype(int)

# 'Type' sütununu (L, M, H) sayısal değerlere çevir
if "Type" in X.columns:
    X["Type"] = X["Type"].map({"L": 0, "M": 1, "H": 2})

# Tabakalı 5 katlı çapraz doğrulama (R2 gereksinimi)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

modeller = {
    "Random Forest (Balanced)": RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    ),
    "Gradient Boosting (Balanced)": HistGradientBoostingClassifier(
        max_iter=200,
        max_depth=6,
        learning_rate=0.05,
        class_weight="balanced",
        random_state=42,
    ),
}

print("\n=== AI4I 2020 — TABAKALI 5 KATLI ÇAPRAZ DOĞRULAMA SONUÇLARI ===")
for ad, model in modeller.items():
    f1_list, prec_list, rec_list = [], [], []

    for train_idx, test_idx in skf.split(X, y):
        X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
        y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]

        model.fit(X_tr, y_tr)
        tahmin = model.predict(X_te)

        f1_list.append(f1_score(y_te, tahmin, zero_division=0))
        prec_list.append(precision_score(y_te, tahmin, zero_division=0))
        rec_list.append(recall_score(y_te, tahmin, zero_division=0))

    print(f"\n[{ad}]")
    print(f"  Ortalama F1 Skoru            : %{np.mean(f1_list)*100:.2f} (± {np.std(f1_list)*100:.2f})")
    print(f"  Ortalama Kesinlik (Precision): %{np.mean(prec_list)*100:.2f} (± {np.std(prec_list)*100:.2f})")
    print(f"  Ortalama Duyarlılık (Recall) : %{np.mean(rec_list)*100:.2f} (± {np.std(rec_list)*100:.2f})")