"""Unit, conformance, call-site, and regression tests for DIMAGGI Reserve.

Contract v1 conformance vectors:
- Contract version: 1
- Conformance vector file: reserve/conformance/workload_requirements.json
- Copied verbatim from: fabric/conformance/workload_requirements.json
- Upstream source commit: usable-compute#11 @ 40940f7cf05c4790204da7628069995ea40ad269
"""

from __future__ import annotations

import ast
from dataclasses import replace
from decimal import Decimal, localcontext
import inspect
import json
import math
from pathlib import Path
import sys
import unittest
from unittest import mock

_RESERVE_DIR = Path(__file__).resolve().parent
try:
    from reserve import hotswap_controller  # noqa: E402
except ImportError:  # pragma: no cover - direct script execution
    if str(_RESERVE_DIR) not in sys.path:
        sys.path.insert(0, str(_RESERVE_DIR))
    import hotswap_controller  # type: ignore[no-redef]  # noqa: E402

CONTRACT_VERSION = hotswap_controller.CONTRACT_VERSION
FABRIC_ASSUMPTIONS_DATE = hotswap_controller.FABRIC_ASSUMPTIONS_DATE
FabricQualificationError = hotswap_controller.FabricQualificationError
HotSwapState = hotswap_controller.HotSwapState
HotSwapStateMachine = hotswap_controller.HotSwapStateMachine
check_workload_requirements = hotswap_controller.check_workload_requirements
size_hotswap_pool = hotswap_controller.size_hotswap_pool
verify_receipt_chain = hotswap_controller.verify_receipt_chain

CONFORMANCE_VECTORS_PATH = _RESERVE_DIR / "conformance" / "workload_requirements.json"
CONFORMANCE_SOURCE_PATH = "fabric/conformance/workload_requirements.json"
CONFORMANCE_SOURCE_COMMIT = "40940f7cf05c4790204da7628069995ea40ad269"

# ASSUMPTION (SIMULATED, 2026-12-12): explicit coherent-cluster workload
# requirements for reserve sizing and hot-swap cutover unit tests.
TEST_RESERVE_REQUIREMENTS = {
    "min_scale_up_domain": 8,
    "min_scale_out_gbps_per_accel": 100.0,
    "min_checkpoint_gbps_per_accel": 1.0,
    "max_oversubscription": 2.0,
}

QUALIFIED_NDR_FABRIC = {
    "scale_out_fabric": "infiniband_ndr",
    "scale_up_domain": 8,
    "scale_out_gbps_per_accel": 400.0,
    "oversubscription": 1.0,
    "checkpoint_gbps_per_accel": 2.0,
}

QUALIFIED_XDR_FABRIC = {
    "scale_out_fabric": "infiniband_xdr",
    "scale_up_domain": 8,
    "scale_out_gbps_per_accel": 800.0,
    "oversubscription": 1.0,
    "checkpoint_gbps_per_accel": 4.0,
}


def _decode_conformance_value(value):
    if value == "NaN":
        return float("nan")
    if isinstance(value, dict):
        return {k: _decode_conformance_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_decode_conformance_value(v) for v in value]
    return value


class TestContractV1Conformance(unittest.TestCase):
    """Verify local check_workload_requirements matches all 22 Contract v1 vectors."""

    def test_contract_version_and_provenance(self) -> None:
        self.assertEqual(CONTRACT_VERSION, 1)
        payload = json.loads(CONFORMANCE_VECTORS_PATH.read_text(encoding="utf-8"))
        self.assertEqual(payload["version"], 1)
        self.assertEqual(len(payload["cases"]), 22)
        self.assertEqual(CONFORMANCE_SOURCE_PATH, "fabric/conformance/workload_requirements.json")
        self.assertEqual(
            CONFORMANCE_SOURCE_COMMIT,
            "40940f7cf05c4790204da7628069995ea40ad269",
        )

    def test_all_22_conformance_rows(self) -> None:
        payload = json.loads(CONFORMANCE_VECTORS_PATH.read_text(encoding="utf-8"))
        cases = payload["cases"]
        self.assertEqual(len(cases), 22)

        for row in cases:
            case_id = row["id"]
            fabric = _decode_conformance_value(row["fabric"])
            requirements = _decode_conformance_value(row["requirements"])
            expected_qualifies = row["expected"]["qualifies"]
            expected_reason = row["expected"]["reason_code"]

            with self.subTest(case_id=case_id):
                qualifies, reason_code = check_workload_requirements(fabric, requirements)
                self.assertIs(qualifies, expected_qualifies)
                self.assertEqual(reason_code, expected_reason)

    def test_no_defaults_on_fabric_params_or_requirements(self) -> None:
        mandatory_params = (
            "scale_out_fabric",
            "scale_up_domain",
            "scale_out_gbps_per_accel",
            "oversubscription",
            "checkpoint_gbps_per_accel",
            "workload_requirements",
        )
        for fn in (
            hotswap_controller._validate_coherent_fabric,
            size_hotswap_pool,
            HotSwapStateMachine.execute_cutover,
        ):
            sig = inspect.signature(fn)
            for param_name in mandatory_params:
                self.assertIn(param_name, sig.parameters, f"{fn.__name__} missing {param_name}")
                self.assertIs(
                    sig.parameters[param_name].default,
                    inspect.Parameter.empty,
                    f"{fn.__name__}.{param_name} must have no default",
                )

        # Calling without workload_requirements must raise TypeError
        with self.assertRaises(TypeError):
            size_hotswap_pool(  # type: ignore[call-arg]
                coherent_nodes=16,
                gpus_per_node=8,
                target_availability_nines=4.0,
                failure_domains=4,
                single_coherent_fabric=True,
                scale_out_fabric="infiniband_ndr",
                scale_up_domain=8,
                scale_out_gbps_per_accel=400.0,
                oversubscription=1.0,
                checkpoint_gbps_per_accel=2.0,
                raw_price_per_gpu_hr=3.0,
            )

    def test_empty_and_none_requirements_refused_with_reason_code(self) -> None:
        sm = HotSwapStateMachine(cluster_id="cluster-empty-reqs")
        for empty_reqs in (None, {}):
            with self.subTest(requirements=empty_reqs):
                with self.assertRaises(FabricQualificationError) as pool_ctx:
                    size_hotswap_pool(
                        coherent_nodes=16,
                        gpus_per_node=8,
                        target_availability_nines=4.0,
                        failure_domains=4,
                        single_coherent_fabric=True,
                        **QUALIFIED_NDR_FABRIC,
                        workload_requirements=empty_reqs,
                        raw_price_per_gpu_hr=3.20,
                    )
                self.assertEqual(pool_ctx.exception.reason_code, "empty_requirements")
                self.assertIn("empty_requirements", str(pool_ctx.exception))

                with self.assertRaises(FabricQualificationError) as cut_ctx:
                    sm.execute_cutover(
                        faulty_node_id="n1",
                        spare_node_id="s1",
                        single_coherent_fabric=True,
                        **QUALIFIED_NDR_FABRIC,
                        workload_requirements=empty_reqs,
                        spare_fabric_healthy=True,
                        spare_rail_link_gbps=400.0,
                        checkpoint_drain_ok=True,
                        post_cutover_goodput_ratio=0.92,
                    )
                self.assertEqual(cut_ctx.exception.reason_code, "empty_requirements")
                self.assertIn("empty_requirements", str(cut_ctx.exception))

    def test_raw_values_and_checkpoint_null_refused_without_coercion(self) -> None:
        sm = HotSwapStateMachine(cluster_id="cluster-raw-check")
        reqs_zero_ckpt = {
            "min_scale_up_domain": 1,
            "min_scale_out_gbps_per_accel": 0.0,
            "min_checkpoint_gbps_per_accel": 0.0,
        }

        # checkpoint_gbps_per_accel=None refused for every workload, even min_checkpoint=0.0
        with self.assertRaises(FabricQualificationError) as pool_null:
            size_hotswap_pool(
                coherent_nodes=16,
                gpus_per_node=8,
                target_availability_nines=4.0,
                failure_domains=4,
                single_coherent_fabric=True,
                scale_out_fabric="infiniband_ndr",
                scale_up_domain=8,
                scale_out_gbps_per_accel=400.0,
                oversubscription=1.0,
                checkpoint_gbps_per_accel=None,
                workload_requirements=reqs_zero_ckpt,
                raw_price_per_gpu_hr=3.0,
            )
        self.assertEqual(pool_null.exception.reason_code, "checkpoint_null")

        with self.assertRaises(FabricQualificationError) as cut_null:
            sm.execute_cutover(
                faulty_node_id="n1",
                spare_node_id="s1",
                single_coherent_fabric=True,
                scale_out_fabric="infiniband_ndr",
                scale_up_domain=8,
                scale_out_gbps_per_accel=400.0,
                oversubscription=1.0,
                checkpoint_gbps_per_accel=None,
                workload_requirements=reqs_zero_ckpt,
                spare_fabric_healthy=True,
                spare_rail_link_gbps=400.0,
                checkpoint_drain_ok=True,
                post_cutover_goodput_ratio=0.92,
            )
        self.assertEqual(cut_null.exception.reason_code, "checkpoint_null")

        # Raw non-int domain (bool, float, huge int) must NOT be coerced by int()
        for bad_domain in (True, 8.0, 10**400):
            with self.subTest(bad_domain=bad_domain):
                with self.assertRaises(FabricQualificationError) as ctx:
                    size_hotswap_pool(
                        coherent_nodes=16,
                        gpus_per_node=8,
                        target_availability_nines=4.0,
                        failure_domains=4,
                        single_coherent_fabric=True,
                        scale_out_fabric="infiniband_ndr",
                        scale_up_domain=bad_domain,  # type: ignore[arg-type]
                        scale_out_gbps_per_accel=400.0,
                        oversubscription=1.0,
                        checkpoint_gbps_per_accel=2.0,
                        workload_requirements=reqs_zero_ckpt,
                        raw_price_per_gpu_hr=3.0,
                    )
                self.assertEqual(ctx.exception.reason_code, "fabric_invalid")


class TestFabricNames(unittest.TestCase):
    NAMES = {"infiniband_ndr", "infiniband_xdr", "roce_v2_dcqcn", "ultra_ethernet", "tpu_ici_ocs"}

    def setUp(self):
        self.machine = HotSwapStateMachine()
        self.inputs = dict(
            QUALIFIED_NDR_FABRIC, single_coherent_fabric=True,
            workload_requirements=TEST_RESERVE_REQUIREMENTS,
        )

    def size(self, **kwargs):
        return size_hotswap_pool(
            coherent_nodes=8, gpus_per_node=8, target_availability_nines=3.5,
            failure_domains=4, raw_price_per_gpu_hr=3.20, **kwargs,
        )

    def cutover(self, **kwargs):
        return self.machine.execute_cutover(
            faulty_node_id="n1", spare_node_id="s1", spare_fabric_healthy=True,
            spare_rail_link_gbps=400, checkpoint_drain_ok=True,
            post_cutover_goodput_ratio=0.93, **kwargs,
        )

    def test_name_table_and_rows_are_read_only(self):
        names = hotswap_controller.QUALIFYING_SCALE_OUT_FABRICS
        with self.assertRaises(TypeError):
            names["infiniband_ndr"] = {}  # type: ignore[index]
        for name in sorted(self.NAMES):
            with self.subTest(name=name):
                row = names[name]
                expected = dict(row)
                with self.assertRaises(TypeError):
                    row["bw_gbps_per_gpu"] = 1  # type: ignore[index]
                local = dict(row)
                local["bw_gbps_per_gpu"] = 1
                self.assertNotEqual(local, expected)
                self.assertEqual(names[name], expected)

    def test_names_normalize_and_never_supply_numeric_values(self):
        names = hotswap_controller.QUALIFYING_SCALE_OUT_FABRICS
        self.assertEqual(set(names), self.NAMES)
        if __package__:
            from reserve import QUALIFYING_SCALE_OUT_FABRICS
            self.assertIs(QUALIFYING_SCALE_OUT_FABRICS, names)

        for name in sorted(self.NAMES):
            with self.subTest(name=name):
                # The explicit 300 / 2 qualifies. Even XDR must use 300 for rail verification.
                inputs = dict(self.inputs, scale_out_fabric="  " + name.upper() + " ",
                              scale_out_gbps_per_accel=300, oversubscription=2)
                result = self.size(**inputs)
                run = self.cutover(**inputs)
                self.assertTrue(run.succeeded and verify_receipt_chain(run.receipts))
                detect = json.loads(run.receipts[0].details_json)
                self.assertEqual(detect["scale_out_fabric"], name)
                for values in (result["fabric_assumptions"], detect["fabric_assumptions"]):
                    self.assertEqual(values["scale_out_fabric"], name)
                    self.assertEqual(values["effective_scale_out_gbps_per_accel"], 150)
                    self.assertEqual(values["oversubscription"], 2)
                    self.assertEqual(values["scale_out_gbps_per_accel"], 300)
                self.assertEqual(json.loads(run.receipts[1].details_json)["required_bw_gbps"], 300)

    def test_name_required_and_refusal_preserves_receipts_then_recovers(self):
        for fn in (self.size, self.cutover):
            unnamed = dict(self.inputs)
            del unnamed["scale_out_fabric"]
            with self.assertRaisesRegex(TypeError, "scale_out_fabric"):
                fn(**unnamed)
            for name in (None, False, 7, [], "", "   ", "none", "ethernet_tcp_only", "unknown"):
                with self.subTest(api=fn.__name__, name=name):
                    with self.assertRaises(FabricQualificationError) as ctx:
                        fn(**unnamed, scale_out_fabric=name)
                    self.assertEqual(ctx.exception.reason_code, "unqualified_scale_out_fabric")
        self.assertEqual((self.machine.state, self.machine.receipts), (HotSwapState.IDLE, ()))
        self.assertGreater(self.size(**self.inputs)["spare_nodes"], 0)
        first = self.cutover(**self.inputs)
        self.assertTrue(first.succeeded)
        with self.assertRaises(FabricQualificationError):
            self.cutover(**dict(self.inputs, scale_out_fabric="wrong"))
        self.assertEqual((self.machine.state, self.machine.receipts), (first.final_state, first.receipts))
        self.assertTrue(self.cutover(**self.inputs).succeeded)

    def test_numeric_contract_takes_precedence_over_name(self):
        for fn in (self.size, self.cutover):
            for name in ("infiniband_xdr", "unknown"):
                with self.subTest(api=fn.__name__, name=name):
                    with self.assertRaises(FabricQualificationError) as ctx:
                        fn(**dict(self.inputs, scale_out_fabric=name,
                                  scale_out_gbps_per_accel=150, oversubscription=2))
                    self.assertEqual(ctx.exception.reason_code, "scale_out")
        self.assertEqual(self.machine.receipts, ())


class TestStep2Regression(unittest.TestCase):
    """Step 2 regression: must FAIL at 6db971c and PASS under Contract v1."""

    def test_step2_scale_out_refusal_in_size_hotswap_pool_and_execute_cutover(self) -> None:
        """Fabric (oversub=8.0, scale_out=25, checkpoint=1.0, domain=8) with (1, 100, 0.0) -> scale_out."""
        reqs = {
            "min_scale_up_domain": 1,
            "min_scale_out_gbps_per_accel": 100,
            "min_checkpoint_gbps_per_accel": 0.0,
        }

        with self.assertRaises(FabricQualificationError) as pool_ctx:
            size_hotswap_pool(
                coherent_nodes=32,
                gpus_per_node=8,
                target_availability_nines=4.0,
                failure_domains=4,
                single_coherent_fabric=True,
                scale_out_fabric="infiniband_ndr",
                scale_up_domain=8,
                scale_out_gbps_per_accel=25,
                oversubscription=8.0,
                checkpoint_gbps_per_accel=1.0,
                workload_requirements=reqs,
                raw_price_per_gpu_hr=3.20,
            )
        self.assertEqual(pool_ctx.exception.reason_code, "scale_out")
        self.assertIn("scale_out", str(pool_ctx.exception))

        sm = HotSwapStateMachine(cluster_id="cluster-step2")
        with self.assertRaises(FabricQualificationError) as cut_ctx:
            sm.execute_cutover(
                faulty_node_id="gpu-node-01",
                spare_node_id="spare-node-01",
                single_coherent_fabric=True,
                scale_out_fabric="infiniband_ndr",
                scale_up_domain=8,
                scale_out_gbps_per_accel=25,
                oversubscription=8.0,
                checkpoint_gbps_per_accel=1.0,
                workload_requirements=reqs,
                spare_fabric_healthy=True,
                spare_rail_link_gbps=25.0,
                checkpoint_drain_ok=True,
                post_cutover_goodput_ratio=0.92,
            )
        self.assertEqual(cut_ctx.exception.reason_code, "scale_out")
        self.assertIn("scale_out", str(cut_ctx.exception))


class TestFabricQualificationCallSites(unittest.TestCase):
    """Both call sites of _validate_coherent_fabric and all qualification functions call check_workload_requirements."""

    AUDITED_VALIDATE_CALLERS = frozenset(
        {
            "size_hotswap_pool",
            "HotSwapStateMachine.execute_cutover",
        }
    )

    def test_both_call_sites_and_validator_invoke_check_workload_requirements(self) -> None:
        sm = HotSwapStateMachine(cluster_id="cluster-spy")

        invocations = {
            "_validate_coherent_fabric": lambda: hotswap_controller._validate_coherent_fabric(
                single_coherent_fabric=True,
                **QUALIFIED_NDR_FABRIC,
                workload_requirements=TEST_RESERVE_REQUIREMENTS,
            ),
            "size_hotswap_pool": lambda: size_hotswap_pool(
                coherent_nodes=16,
                gpus_per_node=8,
                target_availability_nines=4.0,
                failure_domains=4,
                single_coherent_fabric=True,
                **QUALIFIED_NDR_FABRIC,
                workload_requirements=TEST_RESERVE_REQUIREMENTS,
                raw_price_per_gpu_hr=3.20,
            ),
            "HotSwapStateMachine.execute_cutover": lambda: sm.execute_cutover(
                faulty_node_id="gpu-node-01",
                spare_node_id="spare-node-01",
                single_coherent_fabric=True,
                **QUALIFIED_NDR_FABRIC,
                workload_requirements=TEST_RESERVE_REQUIREMENTS,
                spare_fabric_healthy=True,
                spare_rail_link_gbps=400.0,
                checkpoint_drain_ok=True,
                post_cutover_goodput_ratio=0.93,
            ),
        }

        for name, fn in invocations.items():
            with self.subTest(call_site=name):
                with mock.patch.object(
                    hotswap_controller,
                    "check_workload_requirements",
                    wraps=check_workload_requirements,
                ) as spy:
                    fn()
                    self.assertGreaterEqual(
                        spy.call_count,
                        1,
                        f"{name} did not invoke check_workload_requirements",
                    )

    def test_ast_inventory_of_validate_coherent_fabric_and_contract_callers(self) -> None:
        validate_callers: set[str] = set()
        direct_contract_callers: set[str] = set()

        for py_path in sorted(_RESERVE_DIR.glob("*.py")):
            if py_path.name.startswith("test_") or py_path.name in {
                "__init__.py",
                "fabric_contract.py",
            }:
                continue
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))

            class _Visitor(ast.NodeVisitor):
                def __init__(self) -> None:
                    self.class_stack: list[str] = []

                def visit_ClassDef(self, node: ast.ClassDef) -> None:
                    self.class_stack.append(node.name)
                    self.generic_visit(node)
                    self.class_stack.pop()

                def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
                    qualname = (
                        f"{self.class_stack[-1]}.{node.name}" if self.class_stack else node.name
                    )
                    for sub in ast.walk(node):
                        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name):
                            if sub.func.id == "_validate_coherent_fabric":
                                validate_callers.add(qualname)
                            if sub.func.id == "check_workload_requirements":
                                direct_contract_callers.add(qualname)

            _Visitor().visit(tree)

        self.assertEqual(direct_contract_callers, {"_validate_coherent_fabric"})
        self.assertEqual(validate_callers, self.AUDITED_VALIDATE_CALLERS)


class TestReserveNumericalStability(unittest.TestCase):
    @staticmethod
    def size(nodes, nines=4.0):
        return size_hotswap_pool(
            coherent_nodes=nodes, gpus_per_node=8, target_availability_nines=nines,
            failure_domains=4, single_coherent_fabric=True, **QUALIFIED_NDR_FABRIC,
            workload_requirements=TEST_RESERVE_REQUIREMENTS, raw_price_per_gpu_hr=3.5,
        )

    @staticmethod
    def reference(nodes, spares):
        """Independent high-precision recurrence starting at zero failures."""
        with localcontext() as context:
            context.prec = 50
            p = Decimal("0.015")
            q = 1 - p
            n = nodes + spares
            term = q**n
            total = term
            for i in range(spares):
                term *= Decimal(n - i) * p / ((i + 1) * q)
                total += term
            return total

    def test_small_cdf_and_boundary_probabilities(self):
        cdf = hotswap_controller._binomial_cdf
        for k, expected in enumerate((1/16, 5/16, 11/16, 15/16, 1.0)):
            self.assertAlmostEqual(cdf(4, k, 0.5), expected, places=14)
        self.assertEqual(cdf(8, -1, 0.5), 0.0)
        self.assertEqual(cdf(8, 8, 0.5), 1.0)
        self.assertEqual(cdf(8, 2, 0.0), 1.0)
        self.assertEqual(cdf(8, 2, 1.0), 0.0)
        self.assertEqual(self.size(1)["spare_nodes"], 2)
        self.assertEqual(self.size(64)["spare_nodes"], 6)

    def test_sizing_matches_independent_reference_at_both_sides_of_threshold(self):
        for nodes in (1, 64, 1024, 8192, 65536, 1_000_000):
            with self.subTest(nodes=nodes):
                result = self.size(nodes)
                k = result["spare_nodes"]
                achieved = self.reference(nodes, k)
                self.assertGreaterEqual(achieved, Decimal("0.9999"))
                if k > 2:
                    self.assertLess(self.reference(nodes, k-1), Decimal("0.9999"))
                self.assertAlmostEqual(result["achieved_availability_simulated"], float(achieved), delta=5.1e-9)
                self.assertEqual(sum(result["spare_placement_by_domain"].values()), k)
                self.assertTrue(result["domain_spread_compliant"])

    def test_larger_pools_and_higher_targets_never_reduce_spares(self):
        counts = [self.size(n)["spare_nodes"] for n in (1, 64, 1024, 8192, 16384, 65536)]
        self.assertEqual(counts, sorted(counts))
        targets = [self.size(8192, n)["spare_nodes"] for n in (1, 2, 3, 3.5, 4, 5, 6)]
        self.assertEqual(targets, sorted(targets))

    def test_unsupported_scale_refuses_and_recovers(self):
        for nodes in (1_000_001, 10**400):
            with self.subTest(nodes=nodes), self.assertRaisesRegex(ValueError, "coherent_nodes"):
                self.size(nodes)
        self.assertEqual(self.size(1024)["spare_nodes"], 32)


class TestDimaggiReserve(unittest.TestCase):
    def test_costs_are_monotone_across_display_precision_boundaries(self) -> None:
        # One active node, one spare. Overhead equals the base unit cost.
        for pivot in (1e-6, 2e-6, 1.0):
            prices = (math.nextafter(pivot, 0.0), pivot, math.nextafter(pivot, math.inf))
            costs = [hotswap_controller._reserve_costs(price, 0.75, 1, 1) for price in prices]
            with self.subTest(pivot=pivot):
                for component in zip(*costs):
                    self.assertEqual(list(component), sorted(component))
                for price, result in zip(prices, costs):
                    unit = price / 0.75
                    self.assertEqual(result, (price, unit, 2 * unit, unit))

    def test_cost_range_refusal_and_recovery(self) -> None:
        inputs = dict(
            coherent_nodes=8, gpus_per_node=8, target_availability_nines=4,
            failure_domains=4, single_coherent_fabric=True,
            **QUALIFIED_NDR_FABRIC, workload_requirements=TEST_RESERVE_REQUIREMENTS,
        )
        # Eight nodes with three spares. Prices are per useful GPU-hour.
        for price in (sys.float_info.max, 1.5e308, math.ulp(0.0)):
            with self.subTest(price=price), self.assertRaisesRegex(ValueError, "raw_price_per_gpu_hr"):
                size_hotswap_pool(**inputs, raw_price_per_gpu_hr=price)
        # Here the overhead is the smallest component. It crosses one
        # microdollar at a different raw price from the one-spare example.
        boundary = 1e-6 * 0.94 * 8 / 3
        for price in (1e308, 1.2e308, 1e-310, 1e-8, 3.5,
                      math.nextafter(boundary, 0.0), boundary, math.nextafter(boundary, math.inf)):
            with self.subTest(price=price):
                plan = size_hotswap_pool(**inputs, raw_price_per_gpu_hr=price)
                self.assertEqual(plan["total_raw_gpus"], 88)
                self.assertEqual(plan["qualification_status"], "SIMULATED")
                self.assertEqual(plan["raw_price_per_gpu_hr"], price)
                json.dumps(plan, allow_nan=False)
                for key, factor in (("effective_cost_per_useful_gpu_hr_without_reserve", 1),
                                    ("effective_cost_per_useful_gpu_hr_with_reserve", 11/8),
                                    ("reserve_overhead_per_useful_gpu_hr", 3/8)):
                    expected = price / 0.94 * factor
                    self.assertGreater(plan[key], 0)
                    self.assertTrue(math.isclose(plan[key], expected, rel_tol=1e-12))

    def test_costs_use_unrounded_goodput_and_refuse_derived_overflow(self):
        inputs = dict(
            coherent_nodes=8, gpus_per_node=8, target_availability_nines=4,
            failure_domains=4, single_coherent_fabric=True, **QUALIFIED_NDR_FABRIC,
            workload_requirements=TEST_RESERVE_REQUIREMENTS, raw_price_per_gpu_hr=1e308,
        )
        with self.assertRaisesRegex(ValueError, "raw_price_per_gpu_hr"):
            size_hotswap_pool(**inputs, baseline_goodput_ratio=0.5)
        goodput = 0.903456789
        plan = size_hotswap_pool(**inputs, baseline_goodput_ratio=goodput)
        self.assertAlmostEqual(plan["reserve_overhead_per_useful_gpu_hr"] / 1e308, (3/8) / goodput)
        json.dumps(plan, allow_nan=False)

    def test_normal_hotswap_cutover_reaches_complete(self) -> None:
        sm = HotSwapStateMachine(cluster_id="cluster-ib-01")
        result = sm.execute_cutover(
            faulty_node_id="gpu-node-07",
            spare_node_id="spare-node-01",
            single_coherent_fabric=True,
            **QUALIFIED_NDR_FABRIC,
            workload_requirements=TEST_RESERVE_REQUIREMENTS,
            spare_fabric_healthy=True,
            spare_rail_link_gbps=400.0,
            checkpoint_drain_ok=True,
            post_cutover_goodput_ratio=0.93,
            min_goodput_threshold=0.88,
        )

        self.assertTrue(result.succeeded)
        self.assertFalse(result.rolled_back)
        self.assertIsNone(result.rollback_reason)
        self.assertEqual(result.final_state, HotSwapState.COMPLETE)
        self.assertEqual(result.qualification_status, "SIMULATED")
        self.assertEqual(result.fabric_assumptions_date, FABRIC_ASSUMPTIONS_DATE)
        self.assertTrue(result.chain_valid)

        visited = [r.to_state for r in result.receipts]
        self.assertEqual(
            visited,
            [
                "DETECT",
                "VERIFY_SPARE_FABRIC",
                "CORDON_FAULTY",
                "CHECKPOINT_DRAIN",
                "PROMOTE_SPARE",
                "VERIFY_GOODPUT",
                "COMPLETE",
            ],
        )

    def test_automatic_rollback_on_degraded_spare_fabric(self) -> None:
        sm = HotSwapStateMachine(cluster_id="cluster-ib-02")
        result = sm.execute_cutover(
            faulty_node_id="gpu-node-03",
            spare_node_id="spare-node-02",
            single_coherent_fabric=True,
            **QUALIFIED_NDR_FABRIC,
            workload_requirements=TEST_RESERVE_REQUIREMENTS,
            spare_fabric_healthy=False,
            spare_rail_link_gbps=200.0,  # Below 400 Gbps cluster scale-out rail requirement
            checkpoint_drain_ok=True,
            post_cutover_goodput_ratio=0.94,
            min_goodput_threshold=0.85,
        )

        self.assertFalse(result.succeeded)
        self.assertTrue(result.rolled_back)
        self.assertEqual(result.final_state, HotSwapState.ROLLBACK)
        self.assertIn("failed fabric/rail verification", result.rollback_reason or "")
        self.assertTrue(result.chain_valid)

        visited = [r.to_state for r in result.receipts]
        self.assertEqual(visited, ["DETECT", "VERIFY_SPARE_FABRIC", "ROLLBACK"])
        self.assertNotIn("CORDON_FAULTY", visited)
        self.assertNotIn("PROMOTE_SPARE", visited)

    def test_spare_rollback_receipt_names_only_failed_checks_then_recovers(self) -> None:
        sm = HotSwapStateMachine(cluster_id="synthetic")
        for healthy, rail, failures in (
            (False, 800, "healthy=False"),
            (False, 400, "healthy=False"),
            (False, 200, "healthy=False, link_gbps=200.0 < required=400.0"),
            (True, 200, "link_gbps=200.0 < required=400.0"),
            (True, -0.0, "link_gbps=0.0 < required=400.0"),
            (True, 400, None),
            (True, 800, None),
        ):
            with self.subTest(healthy=healthy, rail=rail):
                result = sm.execute_cutover(
                    faulty_node_id="faulty", spare_node_id="spare",
                    single_coherent_fabric=True, **QUALIFIED_NDR_FABRIC,
                    workload_requirements=TEST_RESERVE_REQUIREMENTS,
                    spare_fabric_healthy=healthy, spare_rail_link_gbps=rail,
                    checkpoint_drain_ok=True, post_cutover_goodput_ratio=0.94,
                )
                self.assertTrue(result.chain_valid)
                self.assertTrue(verify_receipt_chain(result.receipts))
                self.assertEqual(result.chain_head_hash, result.receipts[-1].receipt_hash)
                check = json.loads(result.receipts[1].details_json)
                self.assertIs(check["spare_fabric_healthy"], healthy)
                self.assertEqual(check["spare_rail_link_gbps"], rail)
                self.assertEqual(math.copysign(1, check["spare_rail_link_gbps"]), math.copysign(1, rail))
                self.assertEqual(check["required_bw_gbps"], 400.0)
                if failures is None:
                    self.assertEqual(result.final_state, HotSwapState.COMPLETE)
                    self.assertIsNone(result.rollback_reason)
                    continue
                self.assertEqual(result.final_state, HotSwapState.ROLLBACK)
                self.assertEqual([r.to_state for r in result.receipts],
                                 ["DETECT", "VERIFY_SPARE_FABRIC", "ROLLBACK"])
                reason = f"Spare 'spare' failed fabric/rail verification ({failures})"
                self.assertEqual(result.rollback_reason, reason)
                receipt = result.receipts[-1]
                details = json.loads(receipt.details_json)
                self.assertEqual(details, {"action": "abort_before_cordon", "reason": reason})
                tampered = replace(receipt, details_json=receipt.details_json.replace(reason, "changed"))
                self.assertFalse(verify_receipt_chain((*result.receipts[:-1], tampered)))

    def test_automatic_rollback_on_low_post_cutover_goodput(self) -> None:
        sm = HotSwapStateMachine(cluster_id="cluster-roce-01")
        result = sm.execute_cutover(
            faulty_node_id="gpu-node-11",
            spare_node_id="spare-node-04",
            single_coherent_fabric=True,
            **QUALIFIED_NDR_FABRIC,
            workload_requirements=TEST_RESERVE_REQUIREMENTS,
            spare_fabric_healthy=True,
            spare_rail_link_gbps=400.0,
            checkpoint_drain_ok=True,
            post_cutover_goodput_ratio=0.71,
            min_goodput_threshold=0.85,
        )

        self.assertFalse(result.succeeded)
        self.assertTrue(result.rolled_back)
        self.assertEqual(result.final_state, HotSwapState.ROLLBACK)
        self.assertIn("below threshold", result.rollback_reason or "")
        self.assertTrue(result.chain_valid)
        self.assertEqual(
            [r.to_state for r in result.receipts],
            [
                "DETECT",
                "VERIFY_SPARE_FABRIC",
                "CORDON_FAULTY",
                "CHECKPOINT_DRAIN",
                "PROMOTE_SPARE",
                "VERIFY_GOODPUT",
                "ROLLBACK",
            ],
        )

    def _assert_cutover_outcome(self, result: hotswap_controller.HotSwapResult, *, succeeded: bool) -> None:
        self.assertIs(result.succeeded, succeeded)
        self.assertIs(result.rolled_back, not succeeded)
        self.assertEqual(result.final_state, HotSwapState.COMPLETE if succeeded else HotSwapState.ROLLBACK)
        check, final = result.receipts[-2:]
        self.assertEqual(check.outcome, "OK" if succeeded else "FAILED")
        self.assertEqual(final.to_state, result.final_state.value)
        self.assertEqual(final.outcome, "OK" if succeeded else "ROLLED_BACK")
        self.assertTrue(result.chain_valid)
        self.assertEqual(result.chain_head_hash, final.receipt_hash)
        self.assertTrue(verify_receipt_chain(result.receipts))
        tampered = replace(check, details_json="{}")
        self.assertFalse(verify_receipt_chain((*result.receipts[:-2], tampered, final)))

    def test_goodput_receipts_distinguish_adjacent_values_and_recover(self) -> None:
        sm = HotSwapStateMachine(cluster_id="synthetic")
        below = math.nextafter(0.85, 0.0)
        above = math.nextafter(0.85, 1.0)
        for observed, threshold, comparison in (
            (-0.0, 0.85, "0.0000 below threshold 0.8500"),
            (0.0, 0.85, "0.0000 below threshold 0.8500"),
            (0.71, 0.85, "0.7100 below threshold 0.8500"),
            (0.84999, 0.85, "0.84999 below threshold 0.85"),
            (below, 0.85, f"{below!r} below threshold 0.85"),
            (0.85, above, f"0.85 below threshold {above!r}"),
            (0.85, 0.85, None),
            (above, 0.85, None),
        ):
            with self.subTest(observed=observed, threshold=threshold):
                result = sm.execute_cutover(
                    faulty_node_id="faulty", spare_node_id="spare",
                    single_coherent_fabric=True, **QUALIFIED_NDR_FABRIC,
                    workload_requirements=TEST_RESERVE_REQUIREMENTS,
                    spare_fabric_healthy=True, spare_rail_link_gbps=400,
                    checkpoint_drain_ok=True, post_cutover_goodput_ratio=observed,
                    min_goodput_threshold=threshold,
                )
                self._assert_cutover_outcome(result, succeeded=comparison is None)
                self.assertEqual(result.receipts[-2].to_state, "VERIFY_GOODPUT")
                details = json.loads(result.receipts[-2].details_json)
                self.assertEqual(details, {
                    "post_cutover_goodput_ratio": observed, "min_goodput_threshold": threshold,
                })
                self.assertEqual(math.copysign(1, details["post_cutover_goodput_ratio"]), math.copysign(1, observed))
                if comparison is None:
                    self.assertIsNone(result.rollback_reason)
                    continue
                reason = f"Post-cutover goodput {comparison}; demoting spare 'spare'"
                self.assertEqual(result.rollback_reason, reason)
                self.assertEqual(json.loads(result.receipts[-1].details_json), {
                    "reason": reason, "action": "demote_spare_restore_previous_membership",
                })

    def test_failed_checkpoint_drain_aborts_promotion_then_recovers(self) -> None:
        sm = HotSwapStateMachine(cluster_id="synthetic")
        inputs = dict(
            faulty_node_id="faulty", spare_node_id="spare",
            single_coherent_fabric=True, **QUALIFIED_NDR_FABRIC,
            workload_requirements=TEST_RESERVE_REQUIREMENTS,
            spare_fabric_healthy=True, spare_rail_link_gbps=400,
            post_cutover_goodput_ratio=0.90,
        )
        result = sm.execute_cutover(**inputs, checkpoint_drain_ok=False)
        self._assert_cutover_outcome(result, succeeded=False)
        self.assertEqual([r.to_state for r in result.receipts], [
            "DETECT", "VERIFY_SPARE_FABRIC", "CORDON_FAULTY", "CHECKPOINT_DRAIN", "ROLLBACK",
        ])
        self.assertEqual(json.loads(result.receipts[-2].details_json), {
            "checkpoint_drain_ok": False, "faulty_node_id": "faulty",
        })
        self.assertEqual(result.rollback_reason, "Checkpoint drain failed for faulty node 'faulty'")
        self.assertEqual(json.loads(result.receipts[-1].details_json), {
            "reason": result.rollback_reason, "action": "uncordon_faulty_abort_promotion",
        })
        retry = sm.execute_cutover(**inputs, checkpoint_drain_ok=True)
        self._assert_cutover_outcome(retry, succeeded=True)
        self.assertEqual(retry.receipts[3].to_state, "CHECKPOINT_DRAIN")
        self.assertEqual(retry.receipts[3].outcome, "OK")
        self.assertEqual(json.loads(retry.receipts[3].details_json), {
            "checkpoint_drain_ok": True, "faulty_node_id": "faulty",
        })
        self.assertIsNone(retry.rollback_reason)

    def test_refuses_multisite_and_unqualified_fabrics(self) -> None:
        # Multi-site refusal in sizing
        with self.assertRaises(FabricQualificationError) as ms_pool:
            size_hotswap_pool(
                coherent_nodes=32,
                gpus_per_node=8,
                target_availability_nines=4.0,
                failure_domains=4,
                single_coherent_fabric=False,
                **QUALIFIED_NDR_FABRIC,
                workload_requirements=TEST_RESERVE_REQUIREMENTS,
                raw_price_per_gpu_hr=3.20,
            )
        self.assertEqual(ms_pool.exception.reason_code, "multi_site_fabric")

        # Unqualified fabrics (domain too small, checkpoint too low, oversubscription exceeded)
        bad_fabrics = [
            (
                {
                    "scale_up_domain": 4,
                    "scale_out_gbps_per_accel": 400.0,
                    "oversubscription": 1.0,
                    "checkpoint_gbps_per_accel": 2.0,
                },
                "scale_up_domain",
            ),
            (
                {
                    "scale_up_domain": 8,
                    "scale_out_gbps_per_accel": 400.0,
                    "oversubscription": 1.0,
                    "checkpoint_gbps_per_accel": 0.4,
                },
                "checkpoint",
            ),
            (
                {
                    "scale_up_domain": 8,
                    "scale_out_gbps_per_accel": 400.0,
                    "oversubscription": 3.0,
                    "checkpoint_gbps_per_accel": 2.0,
                },
                "oversubscription_limit",
            ),
        ]
        for bad_fabric, expected_reason in bad_fabrics:
            with self.subTest(expected_reason=expected_reason):
                with self.assertRaises(FabricQualificationError) as ctx:
                    size_hotswap_pool(
                        coherent_nodes=32,
                        gpus_per_node=8,
                        target_availability_nines=3.5,
                        failure_domains=4,
                        single_coherent_fabric=True,
                        scale_out_fabric="infiniband_ndr",
                        **bad_fabric,
                        workload_requirements=TEST_RESERVE_REQUIREMENTS,
                        raw_price_per_gpu_hr=3.20,
                    )
                self.assertEqual(ctx.exception.reason_code, expected_reason)

        # Multi-site / unqualified fabric refusal in state machine
        sm = HotSwapStateMachine()
        with self.assertRaises(FabricQualificationError) as ms_cut:
            sm.execute_cutover(
                faulty_node_id="n1",
                spare_node_id="s1",
                single_coherent_fabric=False,
                **QUALIFIED_NDR_FABRIC,
                workload_requirements=TEST_RESERVE_REQUIREMENTS,
                spare_fabric_healthy=True,
                spare_rail_link_gbps=400.0,
                checkpoint_drain_ok=True,
                post_cutover_goodput_ratio=0.92,
            )
        self.assertEqual(ms_cut.exception.reason_code, "multi_site_fabric")

        with self.assertRaises(FabricQualificationError) as unq_cut:
            sm.execute_cutover(
                faulty_node_id="n1",
                spare_node_id="s1",
                single_coherent_fabric=True,
                scale_out_fabric="infiniband_ndr",
                scale_up_domain=8,
                scale_out_gbps_per_accel=10.0,
                oversubscription=1.0,
                checkpoint_gbps_per_accel=2.0,
                workload_requirements=TEST_RESERVE_REQUIREMENTS,
                spare_fabric_healthy=True,
                spare_rail_link_gbps=400.0,
                checkpoint_drain_ok=True,
                post_cutover_goodput_ratio=0.92,
            )
        self.assertEqual(unq_cut.exception.reason_code, "scale_out")

    def test_refuses_non_finite_and_negative_inputs(self) -> None:
        for bad_val in (math.nan, math.inf, -math.inf, -1.0, 0.0):
            with self.subTest(raw_price=bad_val):
                with self.assertRaises(ValueError):
                    size_hotswap_pool(
                        coherent_nodes=16,
                        gpus_per_node=8,
                        target_availability_nines=3.5,
                        failure_domains=4,
                        single_coherent_fabric=True,
                        **QUALIFIED_NDR_FABRIC,
                        workload_requirements=TEST_RESERVE_REQUIREMENTS,
                        raw_price_per_gpu_hr=bad_val,
                    )

        for bad_nines in (math.nan, math.inf, -3.0, 0.0):
            with self.subTest(nines=bad_nines):
                with self.assertRaises(ValueError):
                    size_hotswap_pool(
                        coherent_nodes=16,
                        gpus_per_node=8,
                        target_availability_nines=bad_nines,
                        failure_domains=4,
                        single_coherent_fabric=True,
                        **QUALIFIED_NDR_FABRIC,
                        workload_requirements=TEST_RESERVE_REQUIREMENTS,
                        raw_price_per_gpu_hr=2.50,
                    )

        for bad_oversub in (math.nan, math.inf, 0.5, 0.0):
            with self.subTest(oversubscription=bad_oversub):
                with self.assertRaises(FabricQualificationError) as ctx:
                    size_hotswap_pool(
                        coherent_nodes=16,
                        gpus_per_node=8,
                        target_availability_nines=3.5,
                        failure_domains=4,
                        single_coherent_fabric=True,
                        scale_out_fabric="infiniband_ndr",
                        scale_up_domain=8,
                        scale_out_gbps_per_accel=400.0,
                        oversubscription=bad_oversub,
                        checkpoint_gbps_per_accel=2.0,
                        workload_requirements=TEST_RESERVE_REQUIREMENTS,
                        raw_price_per_gpu_hr=2.50,
                    )
                self.assertEqual(ctx.exception.reason_code, "fabric_invalid")

        sm = HotSwapStateMachine()
        with self.assertRaises(ValueError):
            sm.execute_cutover(
                faulty_node_id="n1",
                spare_node_id="s1",
                single_coherent_fabric=True,
                **QUALIFIED_NDR_FABRIC,
                workload_requirements=TEST_RESERVE_REQUIREMENTS,
                spare_fabric_healthy=True,
                spare_rail_link_gbps=math.nan,
                checkpoint_drain_ok=True,
                post_cutover_goodput_ratio=0.90,
            )

    def test_failure_domain_spread_and_reserve_economics(self) -> None:
        # Must refuse single failure domain (< 2)
        with self.assertRaises(ValueError):
            size_hotswap_pool(
                coherent_nodes=64,
                gpus_per_node=8,
                target_availability_nines=4.0,
                failure_domains=1,
                single_coherent_fabric=True,
                **QUALIFIED_NDR_FABRIC,
                workload_requirements=TEST_RESERVE_REQUIREMENTS,
                raw_price_per_gpu_hr=3.50,
            )

        plan = size_hotswap_pool(
            coherent_nodes=64,
            gpus_per_node=8,
            target_availability_nines=4.0,
            failure_domains=4,
            single_coherent_fabric=True,
            **QUALIFIED_NDR_FABRIC,
            workload_requirements=TEST_RESERVE_REQUIREMENTS,
            raw_price_per_gpu_hr=3.50,
        )

        self.assertEqual(plan["qualification_status"], "SIMULATED")
        self.assertEqual(plan["contract_version"], 1)
        self.assertEqual(plan["ettr_projection"]["qualification"], "SIMULATED")
        self.assertGreater(plan["ettr_projection"]["projected_ettr_reduction_pct"], 80.0)
        self.assertTrue(plan["domain_spread_compliant"])
        self.assertGreaterEqual(plan["spare_nodes"], 2)
        self.assertGreaterEqual(plan["distinct_domains_used"], 2)
        self.assertLess(plan["max_spares_per_domain"], plan["spare_nodes"])
        self.assertEqual(sum(plan["spare_placement_by_domain"].values()), plan["spare_nodes"])

        # Verify exact reserve overhead math ($/useful GPU-hr)
        expected_without = 3.50 / 0.94
        expected_with = ((64 + plan["spare_nodes"]) * 8 * 3.50) / (64 * 8 * 0.94)
        self.assertAlmostEqual(
            plan["reserve_overhead_per_useful_gpu_hr"],
            expected_with - expected_without,
            places=5,
        )

    def test_hash_chain_verification_detects_tampering(self) -> None:
        sm = HotSwapStateMachine(cluster_id="cluster-chain-01")
        result = sm.execute_cutover(
            faulty_node_id="gpu-node-01",
            spare_node_id="spare-node-09",
            single_coherent_fabric=True,
            **QUALIFIED_XDR_FABRIC,
            workload_requirements=TEST_RESERVE_REQUIREMENTS,
            spare_fabric_healthy=True,
            spare_rail_link_gbps=800.0,
            checkpoint_drain_ok=True,
            post_cutover_goodput_ratio=0.95,
            min_goodput_threshold=0.90,
        )
        self.assertTrue(verify_receipt_chain(result.receipts))

        # Tamper with details_json on receipt #2
        tampered = list(result.receipts)
        tampered[1] = replace(tampered[1], details_json='{"tampered":true}')
        self.assertFalse(verify_receipt_chain(tampered))

        # Break prev_hash linkage on receipt #3
        broken_link = list(result.receipts)
        broken_link[2] = replace(broken_link[2], prev_hash="f" * 64)
        self.assertFalse(verify_receipt_chain(broken_link))

        # Empty chain must fail
        self.assertFalse(verify_receipt_chain([]))

    def test_receipt_chain_rejects_illegal_state_jumps_and_non_receipts(self) -> None:
        """Hash-consistent forged chains that skip safety steps must fail verification."""
        def _make_step(seq: int, from_state: str, to_state: str, prev_hash: str) -> hotswap_controller.StepReceipt:
            details_json = json.dumps({"step": seq}, sort_keys=True, separators=(",", ":"))
            ts = "2026-12-22T00:00:00+00:00"
            digest = hotswap_controller._compute_receipt_hash(
                seq=seq,
                timestamp_utc=ts,
                from_state=from_state,
                to_state=to_state,
                outcome="OK",
                details_json=details_json,
                prev_hash=prev_hash,
            )
            return hotswap_controller.StepReceipt(
                seq=seq,
                timestamp_utc=ts,
                from_state=from_state,
                to_state=to_state,
                outcome="OK",
                details_json=details_json,
                prev_hash=prev_hash,
                receipt_hash=digest,
            )

        # Forged jump IDLE -> DETECT -> COMPLETE skipping CORDON_FAULTY and CHECKPOINT_DRAIN
        s1 = _make_step(1, "IDLE", "DETECT", hotswap_controller.GENESIS_HASH)
        s2_jump = _make_step(2, "DETECT", "COMPLETE", s1.receipt_hash)
        self.assertFalse(verify_receipt_chain([s1, s2_jump]))

        # Broken state continuity (from_state != previous to_state)
        s2_discontinuous = _make_step(2, "VERIFY_SPARE_FABRIC", "CORDON_FAULTY", s1.receipt_hash)
        self.assertFalse(verify_receipt_chain([s1, s2_discontinuous]))

        # Chain starting outside IDLE
        bad_start = _make_step(1, "DETECT", "VERIFY_SPARE_FABRIC", hotswap_controller.GENESIS_HASH)
        self.assertFalse(verify_receipt_chain([bad_start]))

        # Non-StepReceipt entries must fail cleanly
        self.assertFalse(verify_receipt_chain(["not-a-receipt"]))  # type: ignore[list-item]

    def test_printable_identifier_hygiene_and_trimming_recovery(self) -> None:
        """Control characters are refused without clobbering prior receipts; trimmed IDs persist."""
        for bad_cluster in ("cluster\x00bad", "cluster\nbad", "cluster\tbad", "   "):
            with self.subTest(cluster_id=bad_cluster):
                with self.assertRaises(ValueError):
                    HotSwapStateMachine(cluster_id=bad_cluster)

        sm = HotSwapStateMachine(cluster_id="  cluster-clean-01  ")
        self.assertEqual(sm.cluster_id, "cluster-clean-01")
        baseline = sm.execute_cutover(
            faulty_node_id="  gpu-node-01  ",
            spare_node_id="  gpu-spare-02  ",
            single_coherent_fabric=True,
            **QUALIFIED_NDR_FABRIC,
            workload_requirements=TEST_RESERVE_REQUIREMENTS,
            spare_fabric_healthy=True,
            spare_rail_link_gbps=400.0,
            checkpoint_drain_ok=True,
            post_cutover_goodput_ratio=0.94,
        )
        self.assertTrue(baseline.succeeded)
        self.assertEqual(baseline.faulty_node_id, "gpu-node-01")
        self.assertEqual(baseline.spare_node_id, "gpu-spare-02")
        detect_details = json.loads(baseline.receipts[0].details_json)
        self.assertEqual(detect_details["faulty_node_id"], "gpu-node-01")
        self.assertEqual(detect_details["spare_node_id"], "gpu-spare-02")

        # Control-character node IDs are rejected without clobbering prior receipts.
        for bad_faulty, bad_spare in (("node\x00a", "spare-1"), ("node-1", "spare\n2")):
            with self.subTest(faulty=bad_faulty, spare=bad_spare):
                with self.assertRaises(ValueError):
                    sm.execute_cutover(
                        faulty_node_id=bad_faulty,
                        spare_node_id=bad_spare,
                        single_coherent_fabric=True,
                        **QUALIFIED_NDR_FABRIC,
                        workload_requirements=TEST_RESERVE_REQUIREMENTS,
                        spare_fabric_healthy=True,
                        spare_rail_link_gbps=400.0,
                        checkpoint_drain_ok=True,
                        post_cutover_goodput_ratio=0.94,
                    )
                self.assertEqual(sm.receipts, baseline.receipts)


if __name__ == "__main__":
    unittest.main()
