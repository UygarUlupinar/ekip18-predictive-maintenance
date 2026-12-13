# Team 18 — Predictive Maintenance and Log-Based Failure Prediction System

**Course:** 1400411003.1 Interdisciplinary Design Project (Fall 2026)  
**Supervisors:** Adem Özyavaş and Naim Mahmood Musleh Ajlouni  
**Submission Date:** 13 December 2026 (Week 13)  
**Product Type:** Software-only (application and data pipeline; no custom hardware)

## Team Members & Responsibilities

| Team Member | Student ID | Discipline | Main Responsibility |
| :--- | :--- | :--- | :--- |
| **Aşkım Serra Şahin** | 230502002 | IE | Human factors and validation; cost model and alert threshold |
| **Uygar Ulupınar** | 230501025 | CE | Data and machine-learning pipeline, model validation |
| **Mehmet Ali Akbulut** | 230501030 | CE | Spring Boot back end, REST API, alert rules, load test |
| **Gökhan Keser** | 230501029 | CE | Coordination, dashboard, Docker deployment, database, CI |

> **Advisory Notice:** This software-only prototype is developed for educational decision-support purposes on simulated public datasets (NASA C-MAPSS FD001 and AI4I 2020). It has no write path to any physical machine or control system.

## Repository Structure (Aligned with Final Report Appendices)

```text
ekip18-predictive-maintenance/
├── .github/workflows/ci.yml   # GitHub Actions CI (compose validation & ML/frontend image build)
├── .gitignore                 # Excludes .env, caches, venv and Maven build artifacts
├── README.md                  # Project overview & User Manual (Appendix A)
├── ekip18-platform/           # Containerised 4-service stack (Docker Compose)
│   ├── .env.example           # Environment template (copy to .env; secrets kept out of Git)
│   ├── docker-compose.yml     # db (PostgreSQL 16), ml-service (FastAPI), backend (profile: full), frontend (Nginx)
│   ├── db/init.sql            # PostgreSQL schema (machines, predictions, alerts + indexes)
│   ├── ml-service/            # FastAPI service + joblib models (0.2-quantile HGB & calibrated RF)
│   ├── backend/               # Spring Boot 3.3.5 (Java 21) REST API, alert engine, load_test.py & results
│   └── frontend/              # Static HTML/Chart.js decision-support dashboard on Nginx
└── model-training/            # Reproducible ML training, validation & report artifacts
    ├── src/                   # FD001/AI4I prep, 42 window features, R3 quantile tuning & stress tests
    ├── data/processed/        # Appendix B: fd001_test_tahminleri.csv (100 FD001 test engines)
    ├── reports/               # Appendices C & D: threshold/stress CSVs, uygar_dogrulama_ozeti.txt & figures
    └── requirements.txt
```

## User Manual (Matches Report Appendix A)

### Requirements
- Docker Desktop (Compose v2) and ~4 GB of free memory.
- Free local ports: `3000`, `5432`, `8000`, and `8080` (configurable in `.env`).

### Starting and Stopping
1. Open a terminal in `ekip18-platform/` and create your local `.env` file from the template:
   ```bash
   cd ekip18-platform
   cp .env.example .env
   ```
   *(Windows PowerShell: `Copy-Item .env.example .env` — then edit `POSTGRES_PASSWORD` if desired.)*
2. Start the **basic stack** (PostgreSQL, FastAPI model service, Nginx dashboard):
   ```bash
   docker compose up --build -d
   ```
3. Or start the **full stack** (including the Spring Boot back end):
   ```bash
   docker compose --profile full up --build -d
   ```
4. Check container status until `db` and `ml-service` show `healthy`:
   ```bash
   docker compose ps
   ```
5. Stop all services:
   ```bash
   docker compose --profile full down
   ```

### Access Addresses
- **Web Dashboard:** `http://localhost:3000`
- **Model Service Swagger UI:** `http://localhost:3000/ml-api/docs` (or `http://localhost:8000/docs`)
- **Back-End Health:** `http://localhost:8080/api/health`
- **Back-End Alerts:** `http://localhost:8080/api/alerts`
- **Back-End Swagger UI:** `http://localhost:8080/swagger-ui/index.html`

### Using the Dashboard & API
- Select the cost ratio (`3:1`, `5:1`, or `10:1`) at the top of the dashboard to apply `p* = 1/r` (`0.33`, `0.20`, or `0.10`). At `5:1`, the dashboard flags **26** engines and marks **74** as healthy.
- Send `POST http://localhost:8080/api/predictions?threshold=0.20` with `machineId`, `cycle`, and the 42 window features to receive predicted RUL, 30-cycle failure probability, top-3 contributing features, and an alert level (`NORMAL`, `WARNING`, or `CRITICAL`).

## Summary of Verified Results

| Area | Metric & Target | Measured Result | Status |
| :--- | :--- | :--- | :--- |
| **R1 (FD001 RUL)** | RMSE ≤ 20; ≥ 30% below baseline (43.10) | **19.31 cycles** (−55.2%) | Pass |
| **R2 (FD001 Warning)** | Recall ≥ 85%, Precision ≥ 70% at `p* = 0.20` | **96.0%** (24/25), **92.3%** (24/26) | Pass |
| **R3 (Late Errors)** | ≤ 10% overestimated by > 15 cycles | **7.0%** (7/100); NASA score **571.3** | Pass |
| **R2 (AI4I 2020)** | Recall ≥ 85% (5-fold Stratified CV) | **84.4% ± 3.0%** (Precision 86.3%, F1 85.2%) | Fail |
| **R8 (Load Test)** | p95 ≤ 500 ms at 20 concurrent users | 400/400 OK, p50 226.2 ms, **p95 2,189.8 ms** | Fail |

## Known Limitations
- The static dashboard reads saved FD001 test predictions (`frontend/data/fd001_test_tahminleri.csv`) and does not yet call the Spring Boot back end directly.
- Authentication/roles (R9), back-end unit tests/coverage (R11), OEE display (R6), WebSocket alerts, and the replay simulator (R13) are not implemented in this version.
- No secrets or `.env` files are committed to this repository; `.env.example` provides local placeholders only.
