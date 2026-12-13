package com.ekip18.pdm.repository;

import com.ekip18.pdm.entity.Machine;
import org.springframework.data.jpa.repository.JpaRepository;

public interface MachineRepository extends JpaRepository<Machine, Integer> {
}
