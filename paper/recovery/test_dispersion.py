import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("dispersion", Path(__file__).with_name("dispersion.py"))
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


class SeedSensitivity(unittest.TestCase):
    def test_paired_contrast_and_units(self):
        same_gain = study.summarize([0.2, 0.5], [0.3, 0.6])
        self.assertEqual(same_gain["mean_8_pct"], 35)
        self.assertEqual(same_gain["mean_32_minus_8_pp"], 10)
        self.assertGreater(same_gain["sample_sd_8_pp"], 0)
        self.assertEqual(same_gain["paired_mcse_pp"], 0)
        # Identical marginals with a different pairing must change the error.
        crossed = study.summarize([0.2, 0.5], [0.6, 0.3])
        self.assertEqual(crossed["mean_32_minus_8_pp"], 10)
        self.assertEqual(crossed["paired_mcse_pp"], 30)
        self.assertEqual(crossed["negative_pairs"], 1)

    def test_refuse_invalid_pairs_and_recover(self):
        for arm in ([0.1], [0, True], [0, -0.1], [1.1, 0], [0, float("nan")]):
            with self.subTest(arm=arm), self.assertRaises(ValueError):
                study.summarize(arm, [0, 1])
        self.assertEqual(study.summarize([0, 1], [0, 1])["tied_pairs"], 2)

    def test_source_drift_refused_before_simulation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for path in study.SOURCES:
                copy = root / path
                copy.parent.mkdir(exist_ok=True)
                raw = (study.ROOT / path).read_bytes()
                copy.write_bytes(raw + b" ")
                with self.subTest(path=path), self.assertRaisesRegex(ValueError, "source drift"):
                    study.replay(root)
                copy.write_bytes(raw)

    def test_refuse_baseline_mismatch(self):
        stub = {"Config": lambda **kw: SimpleNamespace(nodes=1, single_rate_per_node_h=1),
                "run_policy": lambda cfg, policy: {"ettr": 0.5}}
        with patch.object(study.runpy, "run_path", return_value=stub):
            with self.assertRaisesRegex(ValueError, "eight-seed mismatch"):
                study.replay()

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "optional replay requires NumPy")
    def test_reproduce_supplement(self):
        data = study.replay()
        self.assertEqual(data, study.OUTPUT.read_bytes())
        record = json.loads(data)
        self.assertEqual(record["evidence"], "SIMULATED")
        self.assertEqual(record["policy"], "auto-spares-ckpt")
        self.assertEqual((record["first_seed"], record["last_seed"]), (0, 127))
        self.assertEqual(record["pairs_per_scenario"], 128)
        readme = study.OUTPUT.with_name("README.md").read_text(encoding="utf-8")
        for regime, label, change, se, positive in (
            ("independent", "Independent", -0.968359, 0.01118, 0),
            ("rack-bursts-b16", "Rack bursts", 2.425625, 0.113875, 124),
        ):
            row = record["results"][regime]
            self.assertEqual(row["mean_32_minus_8_pp"], change)
            self.assertEqual(row["paired_mcse_pp"], se)
            self.assertEqual(row["positive_pairs"], positive)
            self.assertEqual(row["negative_pairs"], 128 - positive)
            signed_change = f"{change:+.3f}".replace("-", "−")
            table_row = (f"| [S] {label} | {row['sample_sd_8_pp']:.3f} | "
                         f"{row['sample_sd_32_pp']:.3f} | {signed_change} | "
                         f"{se:.3f} | {positive}/128 |")
            self.assertIn(table_row, readme)
