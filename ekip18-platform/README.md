# Ekip 18 — Kestirimci Bakım ve Arıza Tahmin Sistemi

**Sorumlu:** Gökhan Keser — DevOps, Veritabanı Şeması ve Karar Destek Arayüzü

Ders 1400411 Disiplinlerarası Tasarım Projesi kapsamında Ekip 18 tarafından geliştirilen kestirimci bakım karar destek prototipinin Docker orkestrasyonu, PostgreSQL veritabanı şeması ve web arayüz katmanıdır.

## Klasör Yapısı

```text
ekip18-platform/
├── README.md                 # Kurulum, mimari ve erişim dokümantasyonu
├── docker-compose.yml        # 4 servisli Docker orkestrasyon yapılandırması
├── .env                      # Veritabanı ve port ortam değişkenleri
├── db/
│   └── init.sql              # machines, predictions ve alerts tabloları ile indeksler
├── frontend/
│   ├── Dockerfile            # Nginx tabanlı arayüz konteyner tanımı
│   ├── nginx.conf            # Statik dosya sunumu ve /api, /ml-api reverse-proxy ayarları
│   └── index.html            # Filo izleme, EM maliyet eşiği (3:1, 5:1, 10:1) ve R9 sensör paneli
├── ml-service/               # FastAPI tabanlı RUL ve arıza olasılığı tahmin servisi
└── backend/                  # Spring Boot tabanlı REST API ve otomatik uyarı servisi
```

## Servisler ve Portlar

| Servis | Konteyner Adı | Port | Açıklama |
| :--- | :--- | :--- | :--- |
| **`frontend`** | `ekip18_dashboard` | `3000` | Nginx reverse-proxy destekli karar destek kontrol paneli |
| **`backend`** | `ekip18_backend` | `8080` | Spring Boot REST API ve otomatik uyarı servisi (`full` profili) |
| **`ml-service`** | `ekip18_ml_service` | `8000` | FastAPI RUL ve 30 çevrim arıza olasılığı tahmin servisi |
| **`db`** | `ekip18_postgres` | `5432` | PostgreSQL 16 veritabanı ve `db/init.sql` başlangıç şeması |

## Tek Komutla Çalıştırma

### 1. Temel Yığın (Veritabanı + ML Servisi + Web Paneli)
```bash
docker compose up --build -d
```

### 2. Tam Yığın (Spring Boot Backend Dahil)
```bash
docker compose --profile full up --build -d
```

### 3. Sistemi Durdurma
```bash
docker compose --profile full down
```

## Erişim Adresleri

- **Karar Destek Paneli:** http://localhost:3000
- **ML Servisi Swagger API:** http://localhost:3000/ml-api/docs
- **Backend Sağlık Kontrolü:** http://localhost:8080/api/health
- **Backend Uyarı Kayıtları:** http://localhost:8080/api/alerts
- **Backend Swagger API:** http://localhost:8080/swagger-ui/index.html