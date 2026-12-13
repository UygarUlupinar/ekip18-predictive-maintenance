package com.ekip18.pdm.repository;

import com.ekip18.pdm.entity.Alert;
import org.springframework.data.jpa.repository.JpaRepository;
import java.util.List;
import java.util.Optional;

public interface AlertRepository extends JpaRepository<Alert, Integer> {
    List<Alert> findAllByOrderByCreatedAtDesc();
    List<Alert> findByAcknowledgedFalseOrderByCreatedAtDesc();

    /** Aynı makine + aynı seviyede hâlâ açık (onaylanmamış) uyarı var mı? (Uyarı seli engellemek için) */
    Optional<Alert> findFirstByUnitIdAndSeverityAndAcknowledgedFalseOrderByCreatedAtDesc(Integer unitId, String severity);
}
