import json
import time
import warnings
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

# NumPy dizisiyle hızlı tahmin yaparken oluşan sütun adı uyarısını sustur
warnings.filterwarnings("ignore", message="X does not have valid feature names")

# 1. Model dosyalarının yolunu bul
PROJE_KOK = Path(__file__).resolve().parent.parent
MODEL_KLASOR = PROJE_KOK / "models"

# 2. Servis başlarken modelleri BİR KEZ belleğe yükle (R5)
scaler = joblib.load(MODEL_KLASOR / "scaler.joblib")
rul_model = joblib.load(MODEL_KLASOR / "rul_model.joblib")
fail30_model = joblib.load(MODEL_KLASOR / "fail30_model.joblib")

# HIZ DÜZELTMESİ: Tek satır tahminde çekirdek bölüştürme gecikmesini (n_jobs=-1) kapat
if hasattr(rul_model, "n_jobs"):
    rul_model.n_jobs = 1

if hasattr(fail30_model, "calibrated_classifiers_"):
    for cc in fail30_model.calibrated_classifiers_:
        alt_model = getattr(cc, "estimator", getattr(cc, "base_estimator", None))
        if alt_model is not None and hasattr(alt_model, "n_jobs"):
            alt_model.n_jobs = 1

with open(MODEL_KLASOR / "feature_config.json", "r", encoding="utf-8") as f:
    feature_config = json.load(f)

with open(MODEL_KLASOR / "feature_importance.json", "r", encoding="utf-8") as f:
    feature_importance: Dict[str, float] = json.load(f)

with open(MODEL_KLASOR / "model_metadata.json", "r", encoding="utf-8") as f:
    model_metadata = json.load(f)

FEATURE_COLUMNS: List[str] = feature_config["feature_columns"]
IMPORTANCE_ARR = np.array([float(feature_importance.get(c, 0.0)) for c in FEATURE_COLUMNS], dtype=float)

# Modelleri açılışta 1 kez ısıt (ilk gerçek isteğin yavaş olmaması için)
_warmup = np.zeros((1, len(FEATURE_COLUMNS)), dtype=float)
rul_model.predict(_warmup)
fail30_model.predict_proba(_warmup)

# 3. FastAPI uygulamasını başlat
app = FastAPI(
    title="Ekip 18 — Kestirimci Bakım ML Servisi",
    description="NASA C-MAPSS RUL tahmini, 30 çevrim içi arıza olasılığı ve ilk 3 etken sensör servisi.",
    version="1.0.0",
)

print("API Dokümantasyonu (Direkt Tıkla): http://127.0.0.1:8000/docs")


# --- GİRDİ VE ÇIKTI SÖZLEŞMELERİ (Bölüm 8.1 OpenAPI Sözleşmesi) ---
class PredictRequest(BaseModel):
    machineId: int = Field(..., description="Makine / motor kimliği (unit_id)")
    cycle: int = Field(..., description="Gözlemlenen çevrim numarası")
    features: Dict[str, float] = Field(
        ...,
        description="Önceden hesaplanmış 42 kayan pencere özelliği (s2_mean, s2_std, s2_slope, ...)",
    )
    alreadyScaled: bool = Field(
        default=False,
        description="Özellikler zaten ölçeklenmişse True, ham kayan pencere değeriyse False gönderin.",
    )


class TopFeatureItem(BaseModel):
    feature: str
    sensor: str
    contributionScore: float


class PredictResponse(BaseModel):
    machineId: int
    cycle: int
    predictedRul: float
    failureProb30: float
    topFeatures: List[TopFeatureItem]
    latencyMs: float


# --- UÇ NOKTALAR (ENDPOINTS) ---
@app.get("/", include_in_schema=False)
def ana_sayfa():
    return RedirectResponse(url="/docs")


@app.get("/health")
def health_check():
    """Docker ve arka uç için servis sağlık kontrolü (R7, K9)."""
    return {
        "status": "ok",
        "rulModel": model_metadata.get("rul_model"),
        "clsModel": model_metadata.get("cls_model"),
        "expectedFeatureCount": len(FEATURE_COLUMNS),
    }


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    """Önceden hesaplanmış özellik vektöründen RUL, arıza olasılığı ve ilk 3 etkeni üretir."""
    baslangic = time.perf_counter()

    eksikler = [col for col in FEATURE_COLUMNS if col not in request.features]
    if eksikler:
        raise HTTPException(
            status_code=422,
            detail=f"Eksik özellikler var ({len(eksikler)} adet): {eksikler[:5]}...",
        )

    # Hızlı NumPy vektörü oluştur
    X_arr = np.array([[float(request.features[col]) for col in FEATURE_COLUMNS]], dtype=float)
    X_model = X_arr if request.alreadyScaled else scaler.transform(X_arr)

    # 1. RUL tahmini (0-125 arası)
    pred_rul = float(np.clip(rul_model.predict(X_model)[0], 0.0, 125.0))

    # 2. 30 çevrim içi kalibre arıza olasılığı
    fail_prob = float(fail30_model.predict_proba(X_model)[0, 1])

    # 3. Uyarıya en çok etki eden ilk 3 özellik (R9)
    katki_skorlari = np.abs(X_model[0]) * IMPORTANCE_ARR
    ilk_3_indeks = np.argsort(katki_skorlari)[::-1][:3]

    ilk_3 = [
        TopFeatureItem(
            feature=FEATURE_COLUMNS[i],
            sensor=FEATURE_COLUMNS[i].split("_")[0],
            contributionScore=round(float(katki_skorlari[i]), 4),
        )
        for i in ilk_3_indeks
    ]

    gecikme_ms = (time.perf_counter() - baslangic) * 1000.0

    return PredictResponse(
        machineId=request.machineId,
        cycle=request.cycle,
        predictedRul=round(pred_rul, 2),
        failureProb30=round(fail_prob, 4),
        topFeatures=ilk_3,
        latencyMs=round(gecikme_ms, 2),
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)