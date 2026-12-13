# DIMAGGI Reserve (`reserve/`)

Coherent-cluster N+K hot-swap spare pool sizing across failure domains + deterministic fail-closed hot-swap cutover state machine (`DETECT -> VERIFY_SPARE_FABRIC -> CORDON_FAULTY -> CHECKPOINT_DRAIN -> PROMOTE_SPARE -> VERIFY_GOODPUT -> COMPLETE`, with automatic `ROLLBACK`) and SHA-256 hash-chained step receipts.

- **Contract version:** `1` (`reserve/fabric_contract.py` + 22 conformance vectors in `reserve/conformance/workload_requirements.json`).
- **Explicit inputs (no defaults):** Both `size_hotswap_pool` and `HotSwapStateMachine.execute_cutover` take explicit raw `scale_up_domain`, `scale_out_gbps_per_accel`, `oversubscription`, `checkpoint_gbps_per_accel`, and mandatory `workload_requirements` (refusing `None` and `{}` with `empty_requirements`), routed through `_validate_coherent_fabric` -> `check_workload_requirements`.
- **Evidence class:** `SIMULATED` (verified offline contracts & negative controls; not measured cluster failover telemetry).
- **Run tests:** `python3 -m unittest -v reserve/test_reserve.py`

## Sizing assumptions and limits

For N active nodes and K spares, the simulation uses independent failure probability 0.015 for all N + K nodes. It estimates the probability of at most K failures by summing relative binomial weights outward from the mode. Binary search selects the smallest K that reaches the target, with at least one spare and at least two for four or more nines. Each additional spare adds at most one failure, so coverage cannot decrease.

Each sizing count (`coherent_nodes`, `gpus_per_node`, `failure_domains`) is limited to 1,000,000 to bound calculation work and the explicit placement map. Larger inputs raise a field-specific `ValueError`. Failure domains control placement. The probability model omits correlated failures. All results are simulated and cannot certify availability.

## Unit costs

[S] The [simulated cost calculation](hotswap_controller.py) divides the raw
GPU-hour price by the baseline goodput ratio. The overhead per useful
GPU-hour is that unit cost multiplied by K/N. The total is the sum of
the two. Each ratio is converted to floating point once, without rounding
to a currency precision. A result outside the positive finite range raises
`ValueError`. Round only for display, keeping the returned values for
comparisons.
