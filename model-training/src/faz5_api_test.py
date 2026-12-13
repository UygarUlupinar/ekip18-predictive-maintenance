import json
import urllib.request
from pathlib import Path
import pandas as pd

PROJE_KOK = Path(__file__).resolve().parent.parent
test_df = pd.read_csv(PROJE_KOK / "data" / "processed" / "fd001_test_last_features.csv")

with open(PROJE_KOK / "models" / "feature_config.json", "r", encoding="utf-8") as f:
    ozellikler = json.load(f)["feature_columns"]

# 1 sağlıklı (RUL yüksek) ve 1 riskli (RUL <= 30) gerçek test motoru seçelim
saglikli = test_df[test_df["RUL"] > 80].iloc[0]
riskli = test_df[test_df["RUL"] <= 20].iloc[0]

for etiket, satir in [("SAĞLIKLI MOTOR", saglikli), ("RİSKLİ MOTOR", riskli)]:
    istek_verisi = {
        "machineId": int(satir["unit_id"]),
        "cycle": int(satir["cycle"]),
        "features": {col: float(satir[col]) for col in ozellikler},
        "alreadyScaled": True,
    }

    req = urllib.request.Request(
        url="http://127.0.0.1:8000/predict",
        data=json.dumps(istek_verisi).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urllib.request.urlopen(req) as resp:
        cevap = json.loads(resp.read().decode("utf-8"))

    print(f"\n=== {etiket} (Gerçek RUL: {int(satir['RUL'])}) ===")
    print(json.dumps(cevap, indent=2, ensure_ascii=False))