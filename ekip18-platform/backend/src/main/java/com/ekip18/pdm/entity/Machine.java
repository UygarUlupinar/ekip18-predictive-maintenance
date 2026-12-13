package com.ekip18.pdm.entity;

import jakarta.persistence.*;
import java.time.LocalDateTime;

@Entity
@Table(name = "machines")
public class Machine {

    @Id
    @Column(name = "unit_id")
    private Integer unitId;

    @Column(name = "machine_name", nullable = false, length = 64)
    private String machineName;

    @Column(name = "location", length = 64)
    private String location = "Hat-1 (Simüle FD001)";

    @Column(name = "status", length = 20)
    private String status = "NORMAL";

    @Column(name = "updated_at")
    private LocalDateTime updatedAt = LocalDateTime.now();

    public Machine() {}

    public Machine(Integer unitId, String machineName, String status) {
        this.unitId = unitId;
        this.machineName = machineName;
        this.status = status;
        this.updatedAt = LocalDateTime.now();
    }

    public Integer getUnitId() { return unitId; }
    public void setUnitId(Integer unitId) { this.unitId = unitId; }
    public String getMachineName() { return machineName; }
    public void setMachineName(String machineName) { this.machineName = machineName; }
    public String getLocation() { return location; }
    public void setLocation(String location) { this.location = location; }
    public String getStatus() { return status; }
    public void setStatus(String status) { this.status = status; }
    public LocalDateTime getUpdatedAt() { return updatedAt; }
    public void setUpdatedAt(LocalDateTime updatedAt) { this.updatedAt = updatedAt; }
}
