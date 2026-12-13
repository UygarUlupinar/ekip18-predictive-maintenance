# Ekip 18 — Kestirimci Bakım Backend (Spring Boot + PostgreSQL)

Sorumlu: Mehmet Ali Akbulut — Backend ve Veritabanı Liderliği

Görev: **PostgreSQL kalıcılığı** → **FastAPI ML entegrasyonu** → **EM eşiğine (p\*) göre otomatik uyarı** → **20 eşzamanlı kullanıcı ≤ 500 ms kanıtı**.

## 1. Akış

```
Panel/Postman ──POST /api/predictions──▶ Spring Boot (8080)
                                           │ 1) girdiyi doğrula, FastAPI sözleşmesine çevir
                                           │ 2) POST /predict ──▶ FastAPI ML (8000)
                                           │ 3) p* ile seviye belirle (NORMAL / WARNING / CRITICAL)
                                           │ 4) tek transaction: machines + predictions + alerts ──▶ PostgreSQL
                                           ▼
                                        JSON yanıt
```

## 2. Klasör yapısı

```
backend/
├── pom.xml  Dockerfile  .dockerignore
├── load_test.py              ← yük testi (harici paket gerekmez)
├── feature_config.json       ← Uygar'dan gelen 42 özellik listesi (load_test okur)
└── src/main/
    ├── resources/application.yml
    └── java/com/ekip18/pdm/
        ├── PdmBackendApplication.java
        ├── entity/      Machine, Prediction, Alert
        ├── repository/  MachineRepository, PredictionRepository, AlertRepository
        ├── service/     PredictionService   (ML çağrısı + uyarı motoru)
        ├── controller/  PdmController       (REST uç noktaları)
        └── exception/   ApiException, ApiExceptionHandler
```

## 3. FastAPI ile sözleşme (main.py'ye göre)

FastAPI `POST /predict` şunu bekler:

| Alan | Tip | Not |
|---|---|---|
| `machineId` | int | zorunlu |
| `cycle` | int | zorunlu |
| `features` | {string: float} | 42 anahtar zorunlu (`s2_mean`, `s2_std`, `s2_slope`, …) |
| `alreadyScaled` | bool | varsayılan false |

FastAPI yanıtı: `machineId, cycle, predictedRul, failureProb30, topFeatures[{feature, sensor, contributionScore}], latencyMs`.

Backend, gelen isteği **olduğu gibi iletmez**; `machineId` (veya `unit_id`), `cycle`, `features`, `alreadyScaled` alanlarını alıp FastAPI'nin beklediği biçimde yeniden kurar. `topFeatures` değeri `predictions.top_sensors` (JSONB) sütununa yazılır.

## 4. REST uç noktaları

| Metot | Yol | Açıklama |
|---|---|---|
| GET | `/api/health` | Backend + DB + ML durumu (`status: UP` veya `DEGRADED`) |
| POST | `/api/predictions?threshold=0.20` | ML çağır, kaydet, gerekirse uyarı aç |
| GET | `/api/predictions[?unitId=5]` | Son 50 tahmin / makineye göre son 200 |
| GET | `/api/machines`, `/api/machines/{unitId}` | Makineler ve durumları |
| GET | `/api/alerts[?onlyOpen=true]` | Uyarılar |
| PATCH | `/api/alerts/{id}/ack` | Uyarıyı onayla |

Swagger: http://localhost:8080/swagger-ui/index.html

### Örnek istek
```json
{
  "machineId": 7,
  "cycle": 150,
  "features": { "s2_mean": 642.1, "s2_std": 0.3, "s2_slope": 0.01, "...": "42 özelliğin tamamı" },
  "alreadyScaled": false
}
```

### Örnek yanıt
```json
{
  "predictionId": 41, "unitId": 7, "cycle": 150,
  "predictedRul": 18.4, "failureProb30": 0.37, "thresholdUsed": 0.2,
  "severity": "WARNING", "alertCreated": true, "alertId": 12,
  "topSensors": [ { "feature": "s11_mean", "sensor": "s11", "contributionScore": 2.1 } ],
  "mlRoundTripMs": 14.2, "mlInternalMs": 3.1, "latencyMs": 15.0, "totalLatencyMs": 22.8
}
```

## 5. Uyarı motoru kuralları

| Koşul | Seviye | Eylem |
|---|---|---|
| `failureProb30 < p*` | NORMAL | uyarı yok, makine durumu NORMAL |
| `p* ≤ failureProb30 < 0.50` | WARNING | "Bakım Takvimine Ekle" uyarısı |
| `failureProb30 ≥ 0.50` | CRITICAL | "Acil Planlı Bakım Emri" uyarısı |

- `p*` varsayılanı `application.yml → ml.default-threshold = 0.20`; istek başına `?threshold=` ile değişir. Kritik eşik `ml.critical-threshold`.
- Aynı makine ve aynı seviye için **onaylanmamış açık uyarı varsa yenisi açılmaz** (alertCreated=false, mevcut alertId döner). Yük testinde binlerce uyarı oluşmasını engeller; seviye WARNING→CRITICAL'e çıkarsa yeni uyarı açılır.

## 6. Hata davranışı

| Durum | HTTP |
|---|---|
| machineId / cycle / features eksik veya geçersiz | 400 |
| FastAPI 422 döndürdü (eksik özellik) | 422 |
| FastAPI başka hata döndürdü / geçersiz yanıt | 502 |
| FastAPI kapalı / zaman aşımı (2 sn bağlantı, 5 sn okuma) | 503 |

Hepsi `{timestamp, status, error, message}` biçiminde döner.

## 7. Çalıştırma

**A) Docker (önerilen)** — Gökhan'ın `docker-compose.yml` dosyasıyla:
```powershell
docker compose --profile full up --build -d
curl http://localhost:8080/api/health
```

**B) Yerel (IntelliJ / VS Code)** — Java 21 + Maven gerekir. Önce PostgreSQL (şema yüklü) ve FastAPI (`uvicorn main:app --port 8000`) çalışmalı:
```powershell
cd backend
mvn spring-boot:run
```
Ortam değişkenleri verilmezse `localhost:5432` ve `localhost:8000` kullanılır.

## 8. Yük testi (rapor kanıtı)

4 servis ayaktayken:
```powershell
cd backend
python load_test.py                      # 20 kullanıcı, 200 istek, 10 isteklik ısınma
python load_test.py --requests 500       # daha uzun test
```
Çıktı `load_test_sonuc.txt` dosyasına da kaydedilir. **p95 ≤ 500 ms** ise "GEÇTİ" yazar. Not: testteki özellikler sıfırdır (`alreadyScaled=false`), amaç gecikme ölçmektir; tahmin değerleri anlamlı olmayabilir.

## 9. Rapor için teslim edilecek kanıtlar

| Kanıt | Nasıl alınır | Rapor bölümü |
|---|---|---|
| Yük testi çıktısı | `python load_test.py` ekran görüntüsü / `load_test_sonuc.txt` | Performans ve Ölçeklenebilirlik |
| Swagger görüntüsü | `/swagger-ui/index.html` | Backend Mimarisi ve API Sözleşmesi |
| DB kayıt kanıtı | `docker exec -it ekip18_postgres psql -U ekip18_user -d ekip18_pdm -c "SELECT unit_id, predicted_rul, failure_prob_30, latency_ms FROM predictions LIMIT 5;"` | Veritabanı Şeması ve Kalıcılık |
| Uyarı kanıtı | `GET /api/alerts` yanıtı | Otomatik Uyarı Motoru |
| Sağlık kontrolü | `GET /api/health` (backend, database, mlService = UP) | Sistem Entegrasyon Kanıtı |

## 10. Sık sorunlar

- **503 "ML servisine ulaşılamadı"**: `ML_SERVICE_URL` yanlış. Docker'da `http://localhost:8000` değil, compose servis adı `http://ml-service:8000` olmalı (Gökhan'ın compose'unda ayarlı).
- **422 "Eksik özellikler var"**: `features` içinde 42 anahtarın tamamı yok. `feature_config.json` ile karşılaştırın.
- **`column ... does not exist` / `relation ... does not exist`**: Gökhan'ın `init.sql` sütun adları entity'lerle uyuşmuyor (`ddl-auto: none`). Gökhan'ın `db/init.sql` dosyasıyla karşılaştırın (şu anki sürümle birebir uyumludur).
- **JSONB hatası**: `predictions.top_sensors` sütunu `jsonb` olmalı (`json` değil).
- **İlk istek yavaş**: JVM ısınması; bu yüzden `load_test.py` ısınma isteği atar.

## 11. Gökhan için teslim notu

1. Bu ZIP'in **içeriğini** `ekip18-platform\backend\` klasörüne çıkar. `Dockerfile` doğrudan `backend\Dockerfile` olmalı (`backend\backend\Dockerfile` değil).
2. `ekip18-platform\` içinde: `docker compose --profile full up --build -d`
3. Veritabanı şeması `db/init.sql` yalnızca **ilk** açılışta çalışır. Şemayı değiştirdiysen: `docker compose --profile full down -v` ile volume'u silip yeniden başlat.
4. Kontrol: http://localhost:8080/api/health → `status: UP`.
