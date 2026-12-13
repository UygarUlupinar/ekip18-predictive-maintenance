package com.ekip18.pdm.repository;

import com.ekip18.pdm.entity.Prediction;
import org.springframework.data.jpa.repository.JpaRepository;
import java.util.List;

public interface PredictionRepository extends JpaRepository<Prediction, Integer> {
    List<Prediction> findTop50ByOrderByCreatedAtDesc();
    List<Prediction> findTop200ByUnitIdOrderByCreatedAtDesc(Integer unitId);
}
