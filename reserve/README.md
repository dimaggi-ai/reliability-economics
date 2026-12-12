# DIMAGGI Reserve (`reserve/`)

Coherent-cluster N+K hot-swap spare pool sizing across failure domains + deterministic fail-closed hot-swap cutover state machine (`DETECT -> VERIFY_SPARE_FABRIC -> CORDON_FAULTY -> CHECKPOINT_DRAIN -> PROMOTE_SPARE -> VERIFY_GOODPUT -> COMPLETE`, with automatic `ROLLBACK`) and SHA-256 hash-chained step receipts.

- **Contract version:** `1` (`reserve/fabric_contract.py` + 22 conformance vectors in `reserve/conformance/workload_requirements.json`).
- **Explicit inputs (no defaults):** Both `size_hotswap_pool` and `HotSwapStateMachine.execute_cutover` take explicit raw `scale_up_domain`, `scale_out_gbps_per_accel`, `oversubscription`, `checkpoint_gbps_per_accel`, and mandatory `workload_requirements` (refusing `None` and `{}` with `empty_requirements`), routed through `_validate_coherent_fabric` -> `check_workload_requirements`.
- **Evidence class:** `SIMULATED` (verified offline contracts & negative controls; not measured cluster failover telemetry).
- **Run tests:** `python3 -m unittest -v reserve/test_reserve.py`
