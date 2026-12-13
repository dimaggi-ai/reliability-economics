"""DIMAGGI Reserve — Coherent Cluster Hot-Swap & Redundancy Controller."""

from .fabric_contract import CONTRACT_VERSION, check_workload_requirements
from .hotswap_controller import (
    FABRIC_ASSUMPTIONS_DATE,
    QUALIFYING_SCALE_OUT_FABRICS,
    SIMULATED_BASELINE_GOODPUT_RATIO,
    FabricQualificationError,
    HotSwapResult,
    HotSwapState,
    HotSwapStateMachine,
    StepReceipt,
    size_hotswap_pool,
    verify_receipt_chain,
)

__all__ = [
    "CONTRACT_VERSION",
    "FABRIC_ASSUMPTIONS_DATE",
    "QUALIFYING_SCALE_OUT_FABRICS",
    "SIMULATED_BASELINE_GOODPUT_RATIO",
    "FabricQualificationError",
    "HotSwapResult",
    "HotSwapState",
    "HotSwapStateMachine",
    "StepReceipt",
    "check_workload_requirements",
    "size_hotswap_pool",
    "verify_receipt_chain",
]
