# Design Requirements & Verification Matrix (Table II)

| ID | Requirement | Verification Criterion | Implementing Module(s) | Automated Test(s) |
|---|---|---|---|---|
| **R1** | Validate telemetry input | Malformed rows and invalid values are handled explicitly | `src/cisha_sagin/data/preprocessing.py` | `tests/test_preprocessing_and_detection.py::test_r1_malformed_and_out_of_range_rows_dropped_explicitly` |
| **R2** | Detect known attacks | Held-out test metrics are reported | `src/cisha_sagin/detection/xgb_classifier.py`, `src/cisha_sagin/evaluation/experiments.py` | `tests/test_preprocessing_and_detection.py::test_hybrid_detection_pipeline_smoke`, `tests/test_ppo_and_experiments.py::test_e1_to_e6_pipeline_smoke` |
| **R3** | Flag unusual behaviour | Anomaly scores and threshold selection are documented | `src/cisha_sagin/detection/anomaly.py` | `tests/test_worked_calculations.py`, `tests/test_preprocessing_and_detection.py::test_hybrid_detection_pipeline_smoke` |
| **R4** | Authenticate messages | Invalid MACs and unknown identities are rejected | `src/cisha_sagin/security/messaging.py` | `tests/test_security_and_rbac.py::test_r4_valid_and_tampered_messages`, `test_r4_unknown_revoked_and_rotated_key` |
| **R5** | Prevent replay | Reused or stale sequence numbers are rejected | `src/cisha_sagin/security/messaging.py` | `tests/test_security_and_rbac.py::test_r5_replay_and_freshness_protection` |
| **R6** | Enforce authorization | Actions outside a node's assigned permissions are denied | `src/cisha_sagin/security/rbac.py`, `src/cisha_sagin/security/messaging.py` | `tests/test_security_and_rbac.py::test_r6_table_iv_rbac_matrix` |
| **R7** | Constrain recovery | Every proposed action passes independent safety checks | `src/cisha_sagin/recovery/safety_shield.py` | `tests/test_coordination_and_healing.py::test_safety_shield_blocks_unsafe_actions_r7` |
| **R8** | Verify healing | Post-recovery connectivity and service metrics meet defined thresholds | `src/cisha_sagin/recovery/healing.py` | `tests/test_coordination_and_healing.py::test_algorithm_1_verify_before_isolate_and_device_recovery` |
| **R9** | Report incidents | Unresolved or high-risk incidents generate a ground-station report | `src/cisha_sagin/recovery/healing.py` | `tests/test_coordination_and_healing.py::test_algorithm_1_verify_before_isolate_and_device_recovery`, `test_algorithm_1_preserves_connectivity_when_no_alt_route` |
| **R10** | Support reproducibility | Dataset split, feature list, seeds, parameters, and software versions are recorded | `src/cisha_sagin/config.py`, `src/cisha_sagin/evaluation/experiments.py`, `configs/default.yaml` | `tests/test_ppo_and_experiments.py::test_e1_to_e6_pipeline_smoke` |
