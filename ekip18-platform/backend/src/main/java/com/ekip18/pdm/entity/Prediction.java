package com.ekip18.pdm.entity;

import com.fasterxml.jackson.databind.JsonNode;
import jakarta.persistence.*;
import org.hibernate.annotations.JdbcTypeCode;
import org.hibernate.type.SqlTypes;
import java.time.LocalDateTime;

@Entity
@Table(name = "predictions")
public class Prediction {

    @Id
    @GeneratedValue(strategy = GenerationType.IDENTITY)
    private Integer id;

    @Column(name = "unit_id", nullable = false)
    private Integer unitId;

    @Column(name = "cycle")
    private Integer cycle;

    @Column(name = "predicted_rul", nullable = false)
    private Double predictedRul;

    @Column(name = "failure_prob_30", nullable = false)
    private Double failureProb30;

    @Column(name = "threshold_used")
    private Double thresholdUsed;

    @JdbcTypeCode(SqlTypes.JSON)
    @Column(name = "top_sensors", columnDefinition = "jsonb")
    private JsonNode topSensors;

    @Column(name = "latency_ms")
    private Double latencyMs;

    @Column(name = "created_at")
    private LocalDateTime createdAt = LocalDateTime.now();

    public Integer getId() { return id; }
    public Integer getUnitId() { return unitId; }
    public void setUnitId(Integer unitId) { this.unitId = unitId; }
    public Integer getCycle() { return cycle; }
    public void setCycle(Integer cycle) { this.cycle = cycle; }
    public Double getPredictedRul() { return predictedRul; }
    public void setPredictedRul(Double predictedRul) { this.predictedRul = predictedRul; }
    public Double getFailureProb30() { return failureProb30; }
    public void setFailureProb30(Double failureProb30) { this.failureProb30 = failureProb30; }
    public Double getThresholdUsed() { return thresholdUsed; }
    public void setThresholdUsed(Double thresholdUsed) { this.thresholdUsed = thresholdUsed; }
    public JsonNode getTopSensors() { return topSensors; }
    public void setTopSensors(JsonNode topSensors) { this.topSensors = topSensors; }
    public Double getLatencyMs() { return latencyMs; }
    public void setLatencyMs(Double latencyMs) { this.latencyMs = latencyMs; }
    public LocalDateTime getCreatedAt() { return createdAt; }
    public void setCreatedAt(LocalDateTime createdAt) { this.createdAt = createdAt; }
}
