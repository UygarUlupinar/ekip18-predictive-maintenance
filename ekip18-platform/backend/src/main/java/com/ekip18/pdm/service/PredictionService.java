package com.ekip18.pdm.service;

import com.ekip18.pdm.entity.Alert;
import com.ekip18.pdm.entity.Machine;
import com.ekip18.pdm.entity.Prediction;
import com.ekip18.pdm.exception.ApiException;
import com.ekip18.pdm.repository.AlertRepository;
import com.ekip18.pdm.repository.MachineRepository;
import com.ekip18.pdm.repository.PredictionRepository;
import com.fasterxml.jackson.databind.JsonNode;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.http.client.SimpleClientHttpRequestFactory;
import org.springframework.stereotype.Service;
import org.springframework.transaction.PlatformTransactionManager;
import org.springframework.transaction.support.TransactionTemplate;
import org.springframework.web.client.RestClient;

import java.math.BigDecimal;
import java.time.LocalDateTime;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Optional;

/**
 * İş mantığı:
 *  1) İsteği doğrula ve FastAPI /predict sözleşmesine (machineId, cycle, features, alreadyScaled) çevir
 *  2) FastAPI'yi çağır (DB bağlantısı TUTMADAN)
 *  3) Sonucu tek bir transaction içinde kaydet (machine + prediction + alert)
 */
@Service
public class PredictionService {

    private final RestClient restClient;
    private final TransactionTemplate tx;
    private final MachineRepository machineRepository;
    private final PredictionRepository predictionRepository;
    private final AlertRepository alertRepository;
    private final double defaultThreshold;
    private final double criticalThreshold;

    public PredictionService(
            @Value("${ml.service.url}") String mlServiceUrl,
            @Value("${ml.default-threshold:0.20}") double defaultThreshold,
            @Value("${ml.critical-threshold:0.50}") double criticalThreshold,
            @Value("${ml.connect-timeout-ms:2000}") int connectTimeoutMs,
            @Value("${ml.read-timeout-ms:5000}") int readTimeoutMs,
            MachineRepository machineRepository,
            PredictionRepository predictionRepository,
            AlertRepository alertRepository,
            PlatformTransactionManager transactionManager) {

        SimpleClientHttpRequestFactory factory = new SimpleClientHttpRequestFactory();
        factory.setConnectTimeout(connectTimeoutMs);
        factory.setReadTimeout(readTimeoutMs);

        this.restClient = RestClient.builder().baseUrl(mlServiceUrl).requestFactory(factory).build();
        this.tx = new TransactionTemplate(transactionManager);
        this.defaultThreshold = defaultThreshold;
        this.criticalThreshold = criticalThreshold;
        this.machineRepository = machineRepository;
        this.predictionRepository = predictionRepository;
        this.alertRepository = alertRepository;
    }

    // ------------------------------------------------------------------ HEALTH
    public Map<String, Object> checkSystemHealth() {
        long start = System.nanoTime();
        Map<String, Object> result = new LinkedHashMap<>();
        result.put("backend", "UP");

        try {
            result.put("database", "UP");
            result.put("databaseMachinesCount", machineRepository.count());
        } catch (Exception e) {
            result.put("database", "DOWN");
            result.put("databaseError", e.getMessage());
        }

        try {
            JsonNode mlHealth = restClient.get().uri("/health").retrieve().body(JsonNode.class);
            result.put("mlService", "UP");
            result.put("mlDetails", mlHealth);
        } catch (Exception e) {
            result.put("mlService", "DOWN");
            result.put("mlError", e.getMessage());
        }

        boolean allUp = "UP".equals(result.get("database")) && "UP".equals(result.get("mlService"));
        result.put("status", allUp ? "UP" : "DEGRADED");
        result.put("defaultThreshold", defaultThreshold);
        result.put("healthCheckLatencyMs", round2((System.nanoTime() - start) / 1_000_000.0));
        return result;
    }

    // -------------------------------------------------------------- PREDICTION
    public Map<String, Object> runPrediction(Map<String, Object> body, Double customThreshold) {
        long start = System.nanoTime();

        double threshold = (customThreshold != null) ? customThreshold : defaultThreshold;
        if (threshold <= 0.0 || threshold > 1.0) {
            throw new ApiException(HttpStatus.BAD_REQUEST, "threshold (0, 1] aralığında olmalı.");
        }

        // 1) Girdiyi doğrula ve FastAPI sözleşmesine çevir
        Integer unitId = firstInt(body, "machineId", "unit_id", "unitId", "machine_id");
        if (unitId == null) {
            throw new ApiException(HttpStatus.BAD_REQUEST, "machineId (veya unit_id) zorunludur.");
        }
        Integer cycle = firstInt(body, "cycle", "time_cycle");
        if (cycle == null) {
            throw new ApiException(HttpStatus.BAD_REQUEST, "cycle zorunludur.");
        }
        Map<String, Double> features = readFeatures(body.get("features"));
        boolean alreadyScaled = Boolean.parseBoolean(String.valueOf(body.getOrDefault("alreadyScaled", false)));

        Map<String, Object> mlRequest = new LinkedHashMap<>();
        mlRequest.put("machineId", unitId);
        mlRequest.put("cycle", cycle);
        mlRequest.put("features", features);
        mlRequest.put("alreadyScaled", alreadyScaled);

        // 2) FastAPI /predict (bu sırada DB bağlantısı tutulmaz)
        long mlStart = System.nanoTime();
        JsonNode ml = restClient.post()
                .uri("/predict")
                .contentType(MediaType.APPLICATION_JSON)
                .body(mlRequest)
                .retrieve()
                .body(JsonNode.class);
        double mlRoundTripMs = round2((System.nanoTime() - mlStart) / 1_000_000.0);

        if (ml == null) {
            throw new ApiException(HttpStatus.BAD_GATEWAY, "ML servisi boş yanıt döndürdü.");
        }

        Double rulValue = readDouble(ml, "predictedRul", "predicted_rul", "rul");
        Double probValue = readDouble(ml, "failureProb30", "failure_prob_30", "failure_probability");
        if (rulValue == null || probValue == null) {
            throw new ApiException(HttpStatus.BAD_GATEWAY,
                    "ML yanıtında predictedRul / failureProb30 alanları bulunamadı: " + ml);
        }
        double predictedRul = rulValue;
        double failureProb = probValue;
        JsonNode topSensors = readNode(ml, "topFeatures", "top_sensors", "topSensors", "top_features");
        Double mlInternalMs = readDouble(ml, "latencyMs", "latency_ms");

        // 3) Seviye: p* altı NORMAL, p* üstü WARNING, critical eşiği üstü CRITICAL
        String severity;
        if (failureProb < threshold) {
            severity = "NORMAL";
        } else if (failureProb >= criticalThreshold) {
            severity = "CRITICAL";
        } else {
            severity = "WARNING";
        }

        double latencyMs = round2((System.nanoTime() - start) / 1_000_000.0); // DB yazımı öncesi

        // 4) Tek transaction: makine + tahmin + (gerekirse) uyarı
        PersistResult saved = tx.execute(status -> {
            Machine machine = machineRepository.findById(unitId)
                    .orElseGet(() -> new Machine(unitId, "Motor #" + unitId, severity));
            machine.setStatus(severity);
            machine.setUpdatedAt(LocalDateTime.now());
            machineRepository.save(machine);

            Prediction p = new Prediction();
            p.setUnitId(unitId);
            p.setCycle(cycle);
            p.setPredictedRul(predictedRul);
            p.setFailureProb30(failureProb);
            p.setThresholdUsed(threshold);
            p.setTopSensors(topSensors);
            p.setLatencyMs(latencyMs);
            p = predictionRepository.save(p);

            Alert alert = null;
            boolean created = false;
            if (!"NORMAL".equals(severity)) {
                Optional<Alert> open = alertRepository
                        .findFirstByUnitIdAndSeverityAndAcknowledgedFalseOrderByCreatedAtDesc(unitId, severity);
                if (open.isPresent()) {
                    alert = open.get(); // aynı makine+seviye için açık uyarı var: tekrar açma
                } else {
                    alert = new Alert();
                    alert.setUnitId(unitId);
                    alert.setSeverity(severity);
                    alert.setFailureProb30(failureProb);
                    alert.setPredictedRul(predictedRul);
                    alert.setRecommendedAction("CRITICAL".equals(severity)
                            ? "Acil Planlı Bakım Emri Oluştur (Arıza Olasılığı ≥ %" + Math.round(criticalThreshold * 100) + ")"
                            : "Bakım Takvimine Ekle (≤ 30 Çevrim, EM Eşiği p*=" + threshold + " aşıldı)");
                    alert = alertRepository.save(alert);
                    created = true;
                }
            }
            return new PersistResult(p, alert, created);
        });

        Map<String, Object> response = new LinkedHashMap<>();
        response.put("predictionId", saved.prediction().getId());
        response.put("unitId", unitId);
        response.put("cycle", cycle);
        response.put("predictedRul", predictedRul);
        response.put("failureProb30", failureProb);
        response.put("thresholdUsed", threshold);
        response.put("severity", severity);
        response.put("alertCreated", saved.alertCreated());
        response.put("alertId", saved.alert() != null ? saved.alert().getId() : null);
        response.put("topSensors", topSensors);
        response.put("mlRoundTripMs", mlRoundTripMs);
        response.put("mlInternalMs", mlInternalMs);
        response.put("latencyMs", latencyMs);
        response.put("totalLatencyMs", round2((System.nanoTime() - start) / 1_000_000.0));
        return response;
    }

    private record PersistResult(Prediction prediction, Alert alert, boolean alertCreated) {}

    // ----------------------------------------------------------------- HELPERS
    private Map<String, Double> readFeatures(Object raw) {
        if (!(raw instanceof Map<?, ?> map) || map.isEmpty()) {
            throw new ApiException(HttpStatus.BAD_REQUEST, "features alanı (özellik adı -> sayı) zorunludur.");
        }
        Map<String, Double> out = new LinkedHashMap<>();
        for (Map.Entry<?, ?> e : map.entrySet()) {
            try {
                out.put(String.valueOf(e.getKey()), Double.parseDouble(String.valueOf(e.getValue())));
            } catch (NumberFormatException ex) {
                throw new ApiException(HttpStatus.BAD_REQUEST,
                        "features." + e.getKey() + " sayısal olmalı: " + e.getValue());
            }
        }
        return out;
    }

    private Integer firstInt(Map<String, Object> map, String... keys) {
        for (String key : keys) {
            Object v = map.get(key);
            if (v != null) {
                try {
                    return new BigDecimal(String.valueOf(v)).intValueExact();
                } catch (NumberFormatException | ArithmeticException e) {
                    throw new ApiException(HttpStatus.BAD_REQUEST, key + " tam sayı olmalı: " + v);
                }
            }
        }
        return null;
    }

    private Double readDouble(JsonNode node, String... keys) {
        for (String key : keys) {
            if (node.has(key) && !node.get(key).isNull()) {
                return node.get(key).asDouble();
            }
        }
        return null;
    }

    private JsonNode readNode(JsonNode node, String... keys) {
        for (String key : keys) {
            if (node.has(key) && !node.get(key).isNull()) {
                return node.get(key);
            }
        }
        return null;
    }

    private static double round2(double v) {
        return Math.round(v * 100.0) / 100.0;
    }
}
