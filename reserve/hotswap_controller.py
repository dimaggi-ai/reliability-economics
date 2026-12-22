"""DIMAGGI Reserve — Hot-Swap & Redundancy Controller for Coherent Clusters.

Zero-dependency Python 3 stdlib implementation enforcing the Coherent Clusters
standard and Contract v1 fabric qualification:
- Counts capacity as coherent clusters with qualifying scale-up, scale-out,
  oversubscription, and checkpoint fabrics, never raw accelerator counts across
  disconnected sites.
- Evaluates the four explicit raw fabric inputs (``scale_up_domain``,
  ``scale_out_gbps_per_accel``, ``oversubscription``,
  ``checkpoint_gbps_per_accel``) against mandatory ``workload_requirements``
  through local ``check_workload_requirements`` (Contract v1) with no defaults
  and no silent coercion.
- Refuses NaN, Inf, negative, multi-site, empty/null requirements, or
  unqualified fabric inputs with structured ``FabricQualificationError``
  reason codes.
- Labels all modeled/projected outputs explicitly as SIMULATED.
- Emits immutable SHA-256 hash-chained receipts for every state transition.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from fractions import Fraction
import hashlib
import json
import math
import sys
from types import MappingProxyType
from typing import Any, Mapping, Sequence

try:
    from .fabric_contract import CONTRACT_VERSION, check_workload_requirements
except ImportError:  # pragma: no cover - direct script execution
    from fabric_contract import CONTRACT_VERSION, check_workload_requirements

FABRIC_ASSUMPTIONS_DATE = "2026-12-12"
GENESIS_HASH = "0" * 64

# Only these names are eligible. The original simulated reference metadata
# (2026-12-08) is retained for callers, never used to size or qualify a pool.
QUALIFYING_SCALE_OUT_FABRICS: Mapping[str, Mapping[str, Any]] = MappingProxyType({
    "infiniband_ndr": MappingProxyType({
        "bw_gbps_per_gpu": 400.0,
        "oversubscription": "1:1",
        "congestion_control": "adaptive_routing_cc",
        "scale_up_domain": "nvlink_nvswitch",
        "baseline_goodput_ratio": 0.94,
    }),
    "infiniband_xdr": MappingProxyType({
        "bw_gbps_per_gpu": 800.0,
        "oversubscription": "1:1",
        "congestion_control": "adaptive_routing_cc",
        "scale_up_domain": "nvlink_nvswitch",
        "baseline_goodput_ratio": 0.96,
    }),
    "roce_v2_dcqcn": MappingProxyType({
        "bw_gbps_per_gpu": 400.0,
        "oversubscription": "1:1",
        "congestion_control": "dcqcn_ecn_pfc",
        "scale_up_domain": "nvlink_nvswitch",
        "baseline_goodput_ratio": 0.90,
    }),
    "ultra_ethernet": MappingProxyType({
        "bw_gbps_per_gpu": 400.0,
        "oversubscription": "1:1",
        "congestion_control": "uec_packet_spray",
        "scale_up_domain": "ualink",
        "baseline_goodput_ratio": 0.93,
    }),
    "tpu_ici_ocs": MappingProxyType({
        "bw_gbps_per_gpu": 400.0,
        "oversubscription": "1:1",
        "congestion_control": "optical_circuit_switch",
        "scale_up_domain": "tpu_ici_slice",
        "baseline_goodput_ratio": 0.95,
    }),
})

# Dated reliability & ETTR model assumptions (2026-12-12, SIMULATED).
SIMULATED_NODE_FAILURE_PROB = 0.015
SIMULATED_COLD_ETTR_MINUTES = 45.0
SIMULATED_HOTSWAP_ETTR_MINUTES = 3.5
SIMULATED_BASELINE_GOODPUT_RATIO = 0.94
# Bound solver work and the explicit domain placement map for this offline model.
MAX_SIZING_COUNT = 1_000_000


class FabricQualificationError(ValueError):
    """Raised when coherent-fabric qualification fails under Contract v1.

    Preserves the workload check's exact ``reason_code``. Reserve also
    reports ``multi_site_fabric`` and ``unqualified_scale_out_fabric``.
    """

    def __init__(self, reason_code: str, message: str | None = None) -> None:
        self.reason_code = reason_code
        detail = message or f"Refused: fabric qualification failed (reason_code={reason_code})"
        super().__init__(detail)


def _validate_identifier(value: Any, name: str) -> str:
    """Require a non-empty printable identifier with no control characters."""
    if not isinstance(value, str) or not str.isprintable(value) or not value.strip():
        raise ValueError(f"{name} must be a non-empty printable string")
    return value.strip()


def _validate_positive_int(value: Any, name: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    if value < minimum or value > MAX_SIZING_COUNT:
        raise ValueError(f"{name} must be between {minimum} and {MAX_SIZING_COUNT}")
    return value


def _validate_finite_float(
    value: Any,
    name: str,
    *,
    allow_zero: bool = False,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric, got {type(value).__name__}")
    try:
        fval = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be representable as a finite number") from exc
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite (no NaN/Inf), got {value!r}")
    if allow_zero:
        if fval < 0.0:
            raise ValueError(f"{name} must be >= 0, got {fval}")
    else:
        if fval <= 0.0:
            raise ValueError(f"{name} must be > 0, got {fval}")
    if min_value is not None and fval < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {fval}")
    if max_value is not None and fval > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {fval}")
    return fval


def _validate_coherent_fabric(
    *,
    single_coherent_fabric: Any,
    scale_out_fabric: str,
    scale_up_domain: Any,
    scale_out_gbps_per_accel: Any,
    oversubscription: Any,
    checkpoint_gbps_per_accel: Any,
    workload_requirements: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Validate explicit raw fabric parameters via Contract v1 check_workload_requirements.

    No defaults and no ``int()``/``float()`` coercion are applied before
    ``check_workload_requirements``. Contract v1 refusals come before the
    separate single-site and fabric name checks.
    """
    raw_fabric: dict[str, Any] = {
        "scale_up_domain": scale_up_domain,
        "scale_out_gbps_per_accel": scale_out_gbps_per_accel,
        "oversubscription": oversubscription,
        "checkpoint_gbps_per_accel": checkpoint_gbps_per_accel,
    }
    qualifies, reason_code = check_workload_requirements(raw_fabric, workload_requirements)
    if not qualifies:
        code = reason_code or "fabric_invalid"
        raise FabricQualificationError(
            code,
            f"Refused: coherent fabric failed Contract v1 check (reason_code={code})",
        )
    if single_coherent_fabric is not True:
        raise FabricQualificationError(
            "multi_site_fabric",
            "Refused: single_coherent_fabric must be True (reason_code=multi_site_fabric); "
            "multi-site or disconnected inventory is not a coherent cluster.",
        )
    normalized = str.strip(scale_out_fabric).lower() if isinstance(scale_out_fabric, str) else ""
    if normalized not in QUALIFYING_SCALE_OUT_FABRICS:
        raise FabricQualificationError(
            "unqualified_scale_out_fabric",
            "Refused: scale_out_fabric must name a qualifying fabric "
            "(reason_code=unqualified_scale_out_fabric)",
        )
    effective_scale_out = float(scale_out_gbps_per_accel) / float(oversubscription)
    return {
        "single_coherent_fabric": True,
        "scale_out_fabric": normalized,
        "scale_up_domain": scale_up_domain,
        "scale_out_gbps_per_accel": scale_out_gbps_per_accel,
        "oversubscription": oversubscription,
        "effective_scale_out_gbps_per_accel": round(effective_scale_out, 6),
        "checkpoint_gbps_per_accel": checkpoint_gbps_per_accel,
        "workload_requirements": dict(workload_requirements),  # type: ignore[arg-type]
    }


def _binomial_cdf(n: int, k: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p), normalized around its mode.

    Relative probabilities start at one and decrease toward each tail. This
    avoids huge binomial coefficients as well as underflow at zero failures.
    """
    if k < 0:
        return 0.0
    if k >= n or p == 0.0:
        return 1.0
    if p == 1.0:
        return 0.0
    q = 1.0 - p
    mode = min(n, math.floor((n + 1) * p))
    below, above = [], []
    (below if mode <= k else above).append(1.0)
    weight = 1.0
    for i in range(mode, 0, -1):
        weight *= (i * q) / ((n - i + 1) * p)
        if weight < sys.float_info.min:
            break
        (below if i - 1 <= k else above).append(weight)
    weight = 1.0
    for i in range(mode, n):
        weight *= ((n - i) * p) / ((i + 1) * q)
        if weight < sys.float_info.min:
            break
        (below if i + 1 <= k else above).append(weight)
    covered, tail = math.fsum(below), math.fsum(above)
    return covered / (covered + tail)


def _minimum_spares(nodes: int, minimum: int, target: float) -> tuple[int, float]:
    """Find the first K meeting the target, allowing for failures among spares."""
    def availability(k: int) -> float:
        return _binomial_cdf(nodes + k, k, SIMULATED_NODE_FAILURE_PROB)

    # Adding one spare adds at most one failure, so coverage is nondecreasing.
    low, high = minimum - 1, max(nodes, 64)
    achieved = availability(high)
    if achieved < target:
        raise ValueError("target availability exceeds the supported spare search range")
    while low + 1 < high:
        mid = (low + high) // 2
        coverage = availability(mid)
        if coverage >= target:
            high, achieved = mid, coverage
        else:
            low = mid
    return high, achieved


def _reserve_costs(raw_price: float, goodput: float, nodes: int, spares: int) -> tuple[float, ...]:
    """Price per useful GPU-hour without forming the much larger fleet bill."""
    # The GPU count per node cancels. Use the supplied goodput, before rounding
    # it for display. Convert each ratio only once, at its final magnitude.
    unit = Fraction(raw_price) / Fraction(goodput)
    extra = unit * spares / nodes
    error = "raw_price_per_gpu_hr yields an unrepresentable reserve cost"
    try:
        costs = (raw_price, float(unit), float(unit + extra), float(extra))
    except OverflowError as exc:
        raise ValueError(error) from exc
    if any(not math.isfinite(value) or value <= 0 for value in costs):
        raise ValueError(error)
    # Leave rounding to the display. Switching precision at a price threshold
    # can make a higher price appear cheaper.
    return costs


def size_hotswap_pool(
    coherent_nodes: int,
    gpus_per_node: int,
    target_availability_nines: float,
    failure_domains: int,
    single_coherent_fabric: bool,
    scale_out_fabric: str,
    scale_up_domain: int,
    scale_out_gbps_per_accel: float | int,
    oversubscription: float | int,
    checkpoint_gbps_per_accel: float | int | None,
    workload_requirements: Mapping[str, Any] | None,
    raw_price_per_gpu_hr: float,
    *,
    baseline_goodput_ratio: float = SIMULATED_BASELINE_GOODPUT_RATIO,
) -> dict[str, Any]:
    """Size an N+K hot-spare pool across distinct failure domains.

    Requires a qualifying ``scale_out_fabric`` name and four raw inputs
    (``scale_up_domain``, ``scale_out_gbps_per_accel``, ``oversubscription``,
    ``checkpoint_gbps_per_accel``) and mandatory ``workload_requirements``
    (no defaults), verified through ``_validate_coherent_fabric`` ->
    ``check_workload_requirements`` (Contract v1).
    Returns reserve overhead in $/useful GPU-hr and projected ETTR improvement
    explicitly labeled SIMULATED.
    """
    nodes = _validate_positive_int(coherent_nodes, "coherent_nodes", minimum=1)
    gpus = _validate_positive_int(gpus_per_node, "gpus_per_node", minimum=1)
    nines = _validate_finite_float(
        target_availability_nines,
        "target_availability_nines",
        min_value=1.0,
        max_value=6.0,
    )
    domains = _validate_positive_int(failure_domains, "failure_domains", minimum=2)
    fabric_summary = _validate_coherent_fabric(
        single_coherent_fabric=single_coherent_fabric,
        scale_out_fabric=scale_out_fabric,
        scale_up_domain=scale_up_domain,
        scale_out_gbps_per_accel=scale_out_gbps_per_accel,
        oversubscription=oversubscription,
        checkpoint_gbps_per_accel=checkpoint_gbps_per_accel,
        workload_requirements=workload_requirements,
    )
    raw_price = _validate_finite_float(raw_price_per_gpu_hr, "raw_price_per_gpu_hr")
    baseline_goodput = _validate_finite_float(
        baseline_goodput_ratio,
        "baseline_goodput_ratio",
        min_value=0.01,
        max_value=1.0,
    )

    target_availability = 1.0 - (10.0 ** (-nines))

    # Minimum K >= 1; require at least 2 spares when targeting >= 4 nines so
    # redundancy spans at least 2 distinct failure domains.
    min_spares = 2 if nines >= 4.0 else 1
    spare_nodes, achieved_availability = _minimum_spares(nodes, min_spares, target_availability)

    # Spread spares round-robin across distinct failure domains.
    spare_placement_by_domain: dict[str, int] = {
        f"fd-{idx + 1}": 0 for idx in range(domains)
    }
    for i in range(spare_nodes):
        domain_name = f"fd-{(i % domains) + 1}"
        spare_placement_by_domain[domain_name] += 1

    distinct_domains_used = sum(1 for count in spare_placement_by_domain.values() if count > 0)
    max_spares_per_domain = max(spare_placement_by_domain.values())
    expected_distinct = min(spare_nodes, domains)
    domain_spread_compliant = (
        distinct_domains_used == expected_distinct
        and (spare_nodes < 2 or max_spares_per_domain < spare_nodes)
    )

    raw_active_gpus = nodes * gpus
    raw_spare_gpus = spare_nodes * gpus
    total_raw_gpus = raw_active_gpus + raw_spare_gpus
    useful_cluster_gpus = round(raw_active_gpus * baseline_goodput, 4)

    price, without_reserve, with_reserve, overhead = _reserve_costs(
        raw_price, baseline_goodput, nodes, spare_nodes
    )
    reserve_overhead_pct = (spare_nodes / nodes) * 100.0

    projected_ettr_reduction_pct = (
        (SIMULATED_COLD_ETTR_MINUTES - SIMULATED_HOTSWAP_ETTR_MINUTES)
        / SIMULATED_COLD_ETTR_MINUTES
    ) * 100.0

    return {
        "qualification_status": "SIMULATED",
        "contract_version": CONTRACT_VERSION,
        "fabric_assumptions_date": FABRIC_ASSUMPTIONS_DATE,
        "fabric_assumptions": {
            **fabric_summary,
            "baseline_goodput_ratio": baseline_goodput,
        },
        "coherent_nodes": nodes,
        "spare_nodes": spare_nodes,
        "redundancy_scheme": f"N+{spare_nodes}",
        "gpus_per_node": gpus,
        "raw_active_gpus": raw_active_gpus,
        "raw_spare_gpus": raw_spare_gpus,
        "total_raw_gpus": total_raw_gpus,
        "useful_cluster_gpus": useful_cluster_gpus,
        "failure_domains": domains,
        "distinct_domains_used": distinct_domains_used,
        "max_spares_per_domain": max_spares_per_domain,
        "spare_placement_by_domain": spare_placement_by_domain,
        "domain_spread_compliant": domain_spread_compliant,
        "target_availability_nines": nines,
        "target_availability": round(target_availability, 8),
        "achieved_availability_simulated": round(achieved_availability, 8),
        "raw_price_per_gpu_hr": price,
        "effective_cost_per_useful_gpu_hr_without_reserve": without_reserve,
        "effective_cost_per_useful_gpu_hr_with_reserve": with_reserve,
        "reserve_overhead_per_useful_gpu_hr": overhead,
        "reserve_overhead_pct": round(reserve_overhead_pct, 4),
        "ettr_projection": {
            "qualification": "SIMULATED",
            "cold_ettr_minutes": SIMULATED_COLD_ETTR_MINUTES,
            "hotswap_ettr_minutes": SIMULATED_HOTSWAP_ETTR_MINUTES,
            "projected_ettr_reduction_pct": round(projected_ettr_reduction_pct, 2),
        },
    }


class HotSwapState(str, Enum):
    IDLE = "IDLE"
    DETECT = "DETECT"
    VERIFY_SPARE_FABRIC = "VERIFY_SPARE_FABRIC"
    CORDON_FAULTY = "CORDON_FAULTY"
    CHECKPOINT_DRAIN = "CHECKPOINT_DRAIN"
    PROMOTE_SPARE = "PROMOTE_SPARE"
    VERIFY_GOODPUT = "VERIFY_GOODPUT"
    COMPLETE = "COMPLETE"
    ROLLBACK = "ROLLBACK"


def _compute_receipt_hash(
    seq: int,
    timestamp_utc: str,
    from_state: str,
    to_state: str,
    outcome: str,
    details_json: str,
    prev_hash: str,
) -> str:
    payload = json.dumps(
        {
            "seq": seq,
            "timestamp_utc": timestamp_utc,
            "from_state": from_state,
            "to_state": to_state,
            "outcome": outcome,
            "details_json": details_json,
            "prev_hash": prev_hash,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class StepReceipt:
    """Immutable SHA-256 hash-chained state-transition receipt."""

    seq: int
    timestamp_utc: str
    from_state: str
    to_state: str
    outcome: str
    details_json: str
    prev_hash: str
    receipt_hash: str


@dataclass(frozen=True)
class HotSwapResult:
    """Immutable outcome of a HotSwapStateMachine cutover execution."""

    qualification_status: str
    fabric_assumptions_date: str
    faulty_node_id: str
    spare_node_id: str
    final_state: HotSwapState
    succeeded: bool
    rolled_back: bool
    rollback_reason: str | None
    receipts: tuple[StepReceipt, ...]
    chain_valid: bool
    chain_head_hash: str


_ALLOWED_TRANSITIONS: Mapping[str, frozenset[str]] = MappingProxyType({
    HotSwapState.IDLE.value: frozenset({HotSwapState.DETECT.value}),
    HotSwapState.DETECT.value: frozenset({HotSwapState.VERIFY_SPARE_FABRIC.value}),
    HotSwapState.VERIFY_SPARE_FABRIC.value: frozenset({
        HotSwapState.CORDON_FAULTY.value,
        HotSwapState.ROLLBACK.value,
    }),
    HotSwapState.CORDON_FAULTY.value: frozenset({HotSwapState.CHECKPOINT_DRAIN.value}),
    HotSwapState.CHECKPOINT_DRAIN.value: frozenset({
        HotSwapState.PROMOTE_SPARE.value,
        HotSwapState.ROLLBACK.value,
    }),
    HotSwapState.PROMOTE_SPARE.value: frozenset({HotSwapState.VERIFY_GOODPUT.value}),
    HotSwapState.VERIFY_GOODPUT.value: frozenset({
        HotSwapState.COMPLETE.value,
        HotSwapState.ROLLBACK.value,
    }),
})


def verify_receipt_chain(receipts: Sequence[StepReceipt]) -> bool:
    """Verify sequence numbers, legal state transitions, prev_hash links, and SHA-256 digests."""
    if not receipts:
        return False
    expected_prev = GENESIS_HASH
    expected_from = HotSwapState.IDLE.value
    for idx, receipt in enumerate(receipts, start=1):
        if not isinstance(receipt, StepReceipt):
            return False
        if receipt.seq != idx:
            return False
        if receipt.from_state != expected_from:
            return False
        if receipt.to_state not in _ALLOWED_TRANSITIONS.get(receipt.from_state, frozenset()):
            return False
        if receipt.prev_hash != expected_prev:
            return False
        expected_hash = _compute_receipt_hash(
            seq=receipt.seq,
            timestamp_utc=receipt.timestamp_utc,
            from_state=receipt.from_state,
            to_state=receipt.to_state,
            outcome=receipt.outcome,
            details_json=receipt.details_json,
            prev_hash=receipt.prev_hash,
        )
        if receipt.receipt_hash != expected_hash:
            return False
        expected_prev = receipt.receipt_hash
        expected_from = receipt.to_state
    return True


class HotSwapStateMachine:
    """Deterministic fail-closed hot-swap cutover state machine.

    Normal path:
        DETECT -> VERIFY_SPARE_FABRIC -> CORDON_FAULTY -> CHECKPOINT_DRAIN
        -> PROMOTE_SPARE -> VERIFY_GOODPUT -> COMPLETE

    Fail-closed rollback path:
        Automatically transitions to ROLLBACK if the spare fails fabric/rail
        verification, checkpoint drain fails, or post-cutover goodput falls
        below min_goodput_threshold.
    """

    def __init__(self, cluster_id: str = "coherent-cluster-01") -> None:
        self.cluster_id = _validate_identifier(cluster_id, "cluster_id")
        self._state: HotSwapState = HotSwapState.IDLE
        self._receipts: list[StepReceipt] = []

    @property
    def state(self) -> HotSwapState:
        return self._state

    @property
    def receipts(self) -> tuple[StepReceipt, ...]:
        return tuple(self._receipts)

    def _transition(
        self,
        to_state: HotSwapState,
        outcome: str,
        details: Mapping[str, Any],
    ) -> StepReceipt:
        seq = len(self._receipts) + 1
        prev_hash = self._receipts[-1].receipt_hash if self._receipts else GENESIS_HASH
        ts = datetime.now(timezone.utc).isoformat()
        details_json = json.dumps(dict(details), sort_keys=True, separators=(",", ":"))
        digest = _compute_receipt_hash(
            seq=seq,
            timestamp_utc=ts,
            from_state=self._state.value,
            to_state=to_state.value,
            outcome=outcome,
            details_json=details_json,
            prev_hash=prev_hash,
        )
        receipt = StepReceipt(
            seq=seq,
            timestamp_utc=ts,
            from_state=self._state.value,
            to_state=to_state.value,
            outcome=outcome,
            details_json=details_json,
            prev_hash=prev_hash,
            receipt_hash=digest,
        )
        self._receipts.append(receipt)
        self._state = to_state
        return receipt

    def execute_cutover(
        self,
        *,
        faulty_node_id: str,
        spare_node_id: str,
        single_coherent_fabric: bool,
        scale_out_fabric: str,
        scale_up_domain: int,
        scale_out_gbps_per_accel: float | int,
        oversubscription: float | int,
        checkpoint_gbps_per_accel: float | int | None,
        workload_requirements: Mapping[str, Any] | None,
        spare_fabric_healthy: bool,
        spare_rail_link_gbps: float,
        checkpoint_drain_ok: bool,
        post_cutover_goodput_ratio: float,
        min_goodput_threshold: float = 0.85,
    ) -> HotSwapResult:
        """Execute a deterministic fail-closed hot-swap cutover.

        Requires a qualifying ``scale_out_fabric`` name and four raw inputs
        (``scale_up_domain``,
        ``scale_out_gbps_per_accel``, ``oversubscription``,
        ``checkpoint_gbps_per_accel``) and mandatory ``workload_requirements``
        (no defaults), verified through ``_validate_coherent_fabric`` ->
        ``check_workload_requirements`` (Contract v1).
        """
        faulty_id = _validate_identifier(faulty_node_id, "faulty_node_id")
        spare_id = _validate_identifier(spare_node_id, "spare_node_id")
        if faulty_id == spare_id:
            raise ValueError("spare_node_id must be distinct from faulty_node_id")
        faulty_node_id = faulty_id
        spare_node_id = spare_id

        fabric_summary = _validate_coherent_fabric(
            single_coherent_fabric=single_coherent_fabric,
            scale_out_fabric=scale_out_fabric,
            scale_up_domain=scale_up_domain,
            scale_out_gbps_per_accel=scale_out_gbps_per_accel,
            oversubscription=oversubscription,
            checkpoint_gbps_per_accel=checkpoint_gbps_per_accel,
            workload_requirements=workload_requirements,
        )
        rail_gbps = _validate_finite_float(
            spare_rail_link_gbps, "spare_rail_link_gbps", allow_zero=True
        )
        post_goodput = _validate_finite_float(
            post_cutover_goodput_ratio,
            "post_cutover_goodput_ratio",
            allow_zero=True,
            max_value=1.0,
        )
        threshold = _validate_finite_float(
            min_goodput_threshold,
            "min_goodput_threshold",
            min_value=0.01,
            max_value=1.0,
        )
        if not isinstance(spare_fabric_healthy, bool):
            raise ValueError("spare_fabric_healthy must be a bool")
        if not isinstance(checkpoint_drain_ok, bool):
            raise ValueError("checkpoint_drain_ok must be a bool")

        # Reset machine state for this cutover run.
        self._state = HotSwapState.IDLE
        self._receipts = []
        required_bw = float(fabric_summary["scale_out_gbps_per_accel"])

        # 1. DETECT
        self._transition(
            HotSwapState.DETECT,
            "OK",
            {
                "cluster_id": self.cluster_id,
                "faulty_node_id": faulty_node_id,
                "spare_node_id": spare_node_id,
                "contract_version": CONTRACT_VERSION,
                "scale_out_fabric": fabric_summary["scale_out_fabric"],
                "fabric_assumptions": fabric_summary,
                "qualification": "SIMULATED",
            },
        )

        # 2. VERIFY_SPARE_FABRIC
        rail_ok = rail_gbps >= required_bw
        fabric_ok = spare_fabric_healthy and rail_ok
        self._transition(
            HotSwapState.VERIFY_SPARE_FABRIC,
            "OK" if fabric_ok else "FAILED",
            {
                "spare_node_id": spare_node_id,
                "spare_fabric_healthy": spare_fabric_healthy,
                "spare_rail_link_gbps": rail_gbps,
                "required_bw_gbps": required_bw,
            },
        )
        if not fabric_ok:
            failures = []
            if not spare_fabric_healthy:
                failures.append("healthy=False")
            if not rail_ok:
                displayed_rail = 0.0 if rail_gbps == 0 else rail_gbps
                failures.append(f"link_gbps={displayed_rail} < required={required_bw}")
            reason = f"Spare '{spare_node_id}' failed fabric/rail verification ({', '.join(failures)})"
            self._transition(
                HotSwapState.ROLLBACK,
                "ROLLED_BACK",
                {"reason": reason, "action": "abort_before_cordon"},
            )
            return self._build_result(faulty_node_id, spare_node_id, False, True, reason)

        # 3. CORDON_FAULTY
        self._transition(
            HotSwapState.CORDON_FAULTY,
            "OK",
            {"faulty_node_id": faulty_node_id, "cordoned": True},
        )

        # 4. CHECKPOINT_DRAIN
        self._transition(
            HotSwapState.CHECKPOINT_DRAIN,
            "OK" if checkpoint_drain_ok else "FAILED",
            {"faulty_node_id": faulty_node_id, "checkpoint_drain_ok": checkpoint_drain_ok},
        )
        if not checkpoint_drain_ok:
            reason = f"Checkpoint drain failed for faulty node '{faulty_node_id}'"
            self._transition(
                HotSwapState.ROLLBACK,
                "ROLLED_BACK",
                {"reason": reason, "action": "uncordon_faulty_abort_promotion"},
            )
            return self._build_result(faulty_node_id, spare_node_id, False, True, reason)

        # 5. PROMOTE_SPARE
        self._transition(
            HotSwapState.PROMOTE_SPARE,
            "OK",
            {"spare_node_id": spare_node_id, "promoted": True},
        )

        # 6. VERIFY_GOODPUT
        goodput_ok = post_goodput >= threshold
        self._transition(
            HotSwapState.VERIFY_GOODPUT,
            "OK" if goodput_ok else "FAILED",
            {
                "post_cutover_goodput_ratio": post_goodput,
                "min_goodput_threshold": threshold,
            },
        )
        if not goodput_ok:
            displayed_goodput = 0.0 if post_goodput == 0 else post_goodput
            observed_text = f"{displayed_goodput:.4f}"
            threshold_text = f"{threshold:.4f}"
            if observed_text == threshold_text:
                # Keep distinct ratios distinguishable even one float apart.
                observed_text, threshold_text = repr(post_goodput), repr(threshold)
            reason = (
                f"Post-cutover goodput {observed_text} below threshold "
                f"{threshold_text}; demoting spare '{spare_node_id}'"
            )
            self._transition(
                HotSwapState.ROLLBACK,
                "ROLLED_BACK",
                {"reason": reason, "action": "demote_spare_restore_previous_membership"},
            )
            return self._build_result(faulty_node_id, spare_node_id, False, True, reason)

        # 7. COMPLETE
        self._transition(
            HotSwapState.COMPLETE,
            "OK",
            {
                "active_replacement_node": spare_node_id,
                "retired_faulty_node": faulty_node_id,
                "verified_goodput_ratio": post_goodput,
                "qualification": "SIMULATED",
            },
        )
        return self._build_result(faulty_node_id, spare_node_id, True, False, None)

    def _build_result(
        self,
        faulty_node_id: str,
        spare_node_id: str,
        succeeded: bool,
        rolled_back: bool,
        rollback_reason: str | None,
    ) -> HotSwapResult:
        receipts = tuple(self._receipts)
        valid = verify_receipt_chain(receipts)
        head_hash = receipts[-1].receipt_hash if receipts else GENESIS_HASH
        return HotSwapResult(
            qualification_status="SIMULATED",
            fabric_assumptions_date=FABRIC_ASSUMPTIONS_DATE,
            faulty_node_id=faulty_node_id,
            spare_node_id=spare_node_id,
            final_state=self._state,
            succeeded=succeeded,
            rolled_back=rolled_back,
            rollback_reason=rollback_reason,
            receipts=receipts,
            chain_valid=valid,
            chain_head_hash=head_hash,
        )
