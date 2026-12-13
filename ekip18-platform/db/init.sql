CREATE TABLE IF NOT EXISTS machines (
    unit_id INTEGER PRIMARY KEY,
    machine_name VARCHAR(64) NOT NULL,
    location VARCHAR(64) DEFAULT 'Hat-1 (Simüle FD001)',
    status VARCHAR(20) DEFAULT 'NORMAL',
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS predictions (
    id SERIAL PRIMARY KEY,
    unit_id INTEGER NOT NULL,
    cycle INTEGER,
    predicted_rul DOUBLE PRECISION NOT NULL,
    failure_prob_30 DOUBLE PRECISION NOT NULL,
    threshold_used DOUBLE PRECISION DEFAULT 0.20,
    top_sensors JSONB,
    latency_ms DOUBLE PRECISION,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS alerts (
    id SERIAL PRIMARY KEY,
    unit_id INTEGER NOT NULL,
    severity VARCHAR(20) NOT NULL,
    failure_prob_30 DOUBLE PRECISION NOT NULL,
    predicted_rul DOUBLE PRECISION NOT NULL,
    recommended_action TEXT NOT NULL,
    acknowledged BOOLEAN DEFAULT FALSE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_predictions_unit ON predictions(unit_id);
CREATE INDEX IF NOT EXISTS idx_alerts_severity ON alerts(severity);