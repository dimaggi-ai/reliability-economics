# DIMAGGI Reserve (`reserve/`)

Coherent-cluster N+K hot-swap spare pool sizing across failure domains + deterministic fail-closed hot-swap cutover state machine (`DETECT -> VERIFY_SPARE_FABRIC -> CORDON_FAULTY -> CHECKPOINT_DRAIN -> PROMOTE_SPARE -> VERIFY_GOODPUT -> COMPLETE`, with automatic `ROLLBACK`) and SHA-256 hash-chained step receipts.

- **Evidence class:** `SIMULATED` (verified offline contracts & negative controls; not measured cluster failover telemetry).
- **Run tests:** `python3 -m unittest -v reserve/test_reserve.py`
