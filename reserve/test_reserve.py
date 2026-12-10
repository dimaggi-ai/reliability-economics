"""Unit tests for DIMAGGI Reserve (Hot-Swap & Redundancy Controller)."""

from __future__ import annotations

import math
import sys
import unittest
from dataclasses import replace
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from hotswap_controller import (  # noqa: E402
    FABRIC_ASSUMPTIONS_DATE,
    HotSwapState,
    HotSwapStateMachine,
    size_hotswap_pool,
    verify_receipt_chain,
)


class TestDimaggiReserve(unittest.TestCase):
    def test_normal_hotswap_cutover_reaches_complete(self) -> None:
        sm = HotSwapStateMachine(cluster_id="cluster-ib-01")
        result = sm.execute_cutover(
            faulty_node_id="gpu-node-07",
            spare_node_id="spare-node-01",
            single_coherent_fabric=True,
            scale_out_fabric="infiniband_ndr",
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
            scale_out_fabric="infiniband_ndr",
            spare_fabric_healthy=False,
            spare_rail_link_gbps=200.0,  # Below 400 Gbps NDR requirement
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

    def test_automatic_rollback_on_low_post_cutover_goodput(self) -> None:
        sm = HotSwapStateMachine(cluster_id="cluster-roce-01")
        result = sm.execute_cutover(
            faulty_node_id="gpu-node-11",
            spare_node_id="spare-node-04",
            single_coherent_fabric=True,
            scale_out_fabric="roce_v2_dcqcn",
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

    def test_refuses_multisite_and_unqualified_fabrics(self) -> None:
        # Multi-site refusal in sizing
        with self.assertRaises(ValueError):
            size_hotswap_pool(
                coherent_nodes=32,
                gpus_per_node=8,
                target_availability_nines=4.0,
                failure_domains=4,
                single_coherent_fabric=False,
                scale_out_fabric="infiniband_ndr",
                raw_price_per_gpu_hr=3.20,
            )

        # Unqualified fabrics refusal in sizing
        for bad_fabric in ("ethernet_tcp_only", "none", "", "wan_vpn"):
            with self.subTest(fabric=bad_fabric):
                with self.assertRaises(ValueError):
                    size_hotswap_pool(
                        coherent_nodes=32,
                        gpus_per_node=8,
                        target_availability_nines=3.5,
                        failure_domains=4,
                        single_coherent_fabric=True,
                        scale_out_fabric=bad_fabric,
                        raw_price_per_gpu_hr=3.20,
                    )

        # Multi-site / unqualified fabric refusal in state machine
        sm = HotSwapStateMachine()
        with self.assertRaises(ValueError):
            sm.execute_cutover(
                faulty_node_id="n1",
                spare_node_id="s1",
                single_coherent_fabric=False,
                scale_out_fabric="infiniband_ndr",
                spare_fabric_healthy=True,
                spare_rail_link_gbps=400.0,
                checkpoint_drain_ok=True,
                post_cutover_goodput_ratio=0.92,
            )
        with self.assertRaises(ValueError):
            sm.execute_cutover(
                faulty_node_id="n1",
                spare_node_id="s1",
                single_coherent_fabric=True,
                scale_out_fabric="ethernet_tcp_only",
                spare_fabric_healthy=True,
                spare_rail_link_gbps=400.0,
                checkpoint_drain_ok=True,
                post_cutover_goodput_ratio=0.92,
            )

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
                        scale_out_fabric="infiniband_ndr",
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
                        scale_out_fabric="infiniband_ndr",
                        raw_price_per_gpu_hr=2.50,
                    )

        sm = HotSwapStateMachine()
        with self.assertRaises(ValueError):
            sm.execute_cutover(
                faulty_node_id="n1",
                spare_node_id="s1",
                single_coherent_fabric=True,
                scale_out_fabric="infiniband_ndr",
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
                scale_out_fabric="infiniband_ndr",
                raw_price_per_gpu_hr=3.50,
            )

        plan = size_hotswap_pool(
            coherent_nodes=64,
            gpus_per_node=8,
            target_availability_nines=4.0,
            failure_domains=4,
            single_coherent_fabric=True,
            scale_out_fabric="infiniband_ndr",
            raw_price_per_gpu_hr=3.50,
        )

        self.assertEqual(plan["qualification_status"], "SIMULATED")
        self.assertEqual(plan["ettr_projection"]["qualification"], "SIMULATED")
        self.assertGreater(plan["ettr_projection"]["projected_ettr_reduction_pct"], 80.0)
        self.assertTrue(plan["domain_spread_compliant"])
        self.assertGreaterEqual(plan["spare_nodes"], 2)
        self.assertGreaterEqual(plan["distinct_domains_used"], 2)
        self.assertLess(plan["max_spares_per_domain"], plan["spare_nodes"])
        self.assertEqual(sum(plan["spare_placement_by_domain"].values()), plan["spare_nodes"])

        # Verify exact reserve overhead math ($/useful GPU-hr)
        expected_without = 3.50 / 0.94
        expected_with = (
            (64 + plan["spare_nodes"]) * 8 * 3.50
        ) / (64 * 8 * 0.94)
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
            scale_out_fabric="infiniband_xdr",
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


if __name__ == "__main__":
    unittest.main()
