"""Local Contract v1 fabric-qualification gate for DIMAGGI Reserve.

Implements ``check_workload_requirements(fabric, requirements)`` per
fabric-qualification Contract v1 (``CONTRACT_VERSION = 1``).

Pure Python 3 standard library; no external imports.
"""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any

CONTRACT_VERSION = 1
MAX_CONTRACT_VALUE = 10**15

EXACT_FABRIC_KEYS = frozenset(
    {
        "scale_up_domain",
        "scale_out_gbps_per_accel",
        "oversubscription",
        "checkpoint_gbps_per_accel",
    }
)

REQUIRED_REQUIREMENT_KEYS = frozenset(
    {
        "min_scale_up_domain",
        "min_scale_out_gbps_per_accel",
        "min_checkpoint_gbps_per_accel",
    }
)

OPTIONAL_REQUIREMENT_KEYS = frozenset({"max_oversubscription"})
ALLOWED_REQUIREMENT_KEYS = REQUIRED_REQUIREMENT_KEYS | OPTIONAL_REQUIREMENT_KEYS


def _is_valid_int(value: Any, *, min_value: int, max_value: int = MAX_CONTRACT_VALUE) -> bool:
    if isinstance(value, bool) or not isinstance(value, int):
        return False
    return min_value <= value <= max_value


def _is_valid_number(
    value: Any,
    *,
    min_value: float,
    strict_min: bool = False,
    max_value: int = MAX_CONTRACT_VALUE,
) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    if isinstance(value, int):
        if strict_min:
            return min_value < value <= max_value
        return min_value <= value <= max_value
    if not math.isfinite(value):
        return False
    if strict_min:
        return min_value < value <= float(max_value)
    return min_value <= value <= float(max_value)


def check_workload_requirements(
    fabric: Any,
    requirements: Any,
) -> tuple[bool, str | None]:
    """Validate a raw 4-key fabric mapping against Contract v1 workload requirements.

    Returns ``(True, None)`` when qualified, or ``(False, reason_code)`` on refusal.
    Values are evaluated raw with no type coercion and no defaults.
    """
    if requirements is None:
        return (False, "empty_requirements")
    if not isinstance(requirements, Mapping):
        return (False, "bad_value")
    if len(requirements) == 0:
        return (False, "empty_requirements")

    for key in requirements.keys():
        if not isinstance(key, str) or key not in ALLOWED_REQUIREMENT_KEYS:
            return (False, "unknown_key")

    if not REQUIRED_REQUIREMENT_KEYS.issubset(requirements.keys()):
        return (False, "missing_key")

    if not _is_valid_int(requirements["min_scale_up_domain"], min_value=1):
        return (False, "bad_value")
    if not _is_valid_number(
        requirements["min_scale_out_gbps_per_accel"],
        min_value=0.0,
        strict_min=False,
    ):
        return (False, "bad_value")
    if not _is_valid_number(
        requirements["min_checkpoint_gbps_per_accel"],
        min_value=0.0,
        strict_min=False,
    ):
        return (False, "bad_value")
    if "max_oversubscription" in requirements:
        if not _is_valid_number(
            requirements["max_oversubscription"],
            min_value=1.0,
            strict_min=False,
        ):
            return (False, "bad_value")

    if not isinstance(fabric, Mapping):
        return (False, "fabric_invalid")
    if set(fabric.keys()) != EXACT_FABRIC_KEYS:
        return (False, "fabric_invalid")

    if not _is_valid_int(fabric["scale_up_domain"], min_value=1):
        return (False, "fabric_invalid")
    if not _is_valid_number(
        fabric["scale_out_gbps_per_accel"],
        min_value=0.0,
        strict_min=True,
    ):
        return (False, "fabric_invalid")
    if not _is_valid_number(
        fabric["oversubscription"],
        min_value=1.0,
        strict_min=False,
    ):
        return (False, "fabric_invalid")

    checkpoint = fabric["checkpoint_gbps_per_accel"]
    if checkpoint is not None and not _is_valid_number(
        checkpoint,
        min_value=0.0,
        strict_min=True,
    ):
        return (False, "fabric_invalid")

    if checkpoint is None:
        return (False, "checkpoint_null")

    if fabric["scale_up_domain"] < requirements["min_scale_up_domain"]:
        return (False, "scale_up_domain")

    effective_scale_out = float(fabric["scale_out_gbps_per_accel"]) / float(
        fabric["oversubscription"]
    )
    if effective_scale_out < float(requirements["min_scale_out_gbps_per_accel"]):
        return (False, "scale_out")

    if float(checkpoint) < float(requirements["min_checkpoint_gbps_per_accel"]):
        return (False, "checkpoint")

    if "max_oversubscription" in requirements:
        if float(fabric["oversubscription"]) > float(requirements["max_oversubscription"]):
            return (False, "oversubscription_limit")

    return (True, None)
