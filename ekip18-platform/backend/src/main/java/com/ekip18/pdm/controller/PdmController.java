package com.ekip18.pdm.controller;

import com.ekip18.pdm.entity.Alert;
import com.ekip18.pdm.entity.Machine;
import com.ekip18.pdm.entity.Prediction;
import com.ekip18.pdm.repository.AlertRepository;
import com.ekip18.pdm.repository.MachineRepository;
import com.ekip18.pdm.repository.PredictionRepository;
import com.ekip18.pdm.service.PredictionService;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;

import java.util.List;
import java.util.Map;

@RestController
@RequestMapping("/api")
@CrossOrigin(origins = "*")
public class PdmController {

    private final PredictionService predictionService;
    private final MachineRepository machineRepository;
    private final PredictionRepository predictionRepository;
    private final AlertRepository alertRepository;

    public PdmController(
            PredictionService predictionService,
            MachineRepository machineRepository,
            PredictionRepository predictionRepository,
            AlertRepository alertRepository) {
        this.predictionService = predictionService;
        this.machineRepository = machineRepository;
        this.predictionRepository = predictionRepository;
        this.alertRepository = alertRepository;
    }

    @GetMapping("/health")
    public Map<String, Object> health() {
        return predictionService.checkSystemHealth();
    }

    @PostMapping("/predictions")
    public ResponseEntity<Map<String, Object>> createPrediction(
            @RequestBody Map<String, Object> body,
            @RequestParam(required = false) Double threshold) {
        return ResponseEntity.ok(predictionService.runPrediction(body, threshold));
    }

    @GetMapping("/predictions")
    public List<Prediction> listPredictions(@RequestParam(required = false) Integer unitId) {
        if (unitId != null) {
            return predictionRepository.findTop200ByUnitIdOrderByCreatedAtDesc(unitId);
        }
        return predictionRepository.findTop50ByOrderByCreatedAtDesc();
    }

    @GetMapping("/machines")
    public List<Machine> listMachines() {
        return machineRepository.findAll();
    }

    @GetMapping("/machines/{unitId}")
    public ResponseEntity<Machine> getMachine(@PathVariable Integer unitId) {
        return machineRepository.findById(unitId)
                .map(ResponseEntity::ok)
                .orElse(ResponseEntity.notFound().build());
    }

    @GetMapping("/alerts")
    public List<Alert> listAlerts(@RequestParam(defaultValue = "false") boolean onlyOpen) {
        return onlyOpen
                ? alertRepository.findByAcknowledgedFalseOrderByCreatedAtDesc()
                : alertRepository.findAllByOrderByCreatedAtDesc();
    }

    @PatchMapping("/alerts/{id}/ack")
    public ResponseEntity<Alert> acknowledgeAlert(@PathVariable Integer id) {
        return alertRepository.findById(id)
                .map(alert -> {
                    alert.setAcknowledged(true);
                    return ResponseEntity.ok(alertRepository.save(alert));
                })
                .orElse(ResponseEntity.notFound().build());
    }
}
