import hashlib
import importlib.util
import json
from pathlib import Path
import unittest
from xml.etree import ElementTree

spec = importlib.util.spec_from_file_location("study", Path(__file__).with_name("run.py"))
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


class Reproduction(unittest.TestCase):
    def test_reference_and_units(self):
        expected = [
            ("Independent, 0 spares", 23.5),
            ("Independent, 2 spares", 63.7),
            ("Independent, 8 spares", 87.0),
            ("Independent, 32 spares", 85.9),
            ("Rack bursts, 0 spares", 47.6),
            ("Rack bursts, 2 spares", 82.6),
            ("Rack bursts, 8 spares", 88.3),
            ("Rack bursts, 32 spares", 90.4),
        ]
        raw = study.INPUT.read_bytes()
        self.assertEqual(study.analyze(raw.decode("utf-8")), expected)
        digest = "fe0cebc8145dac53339ca32d1536cc21239c575baf863cc775fd6400f31a003b"
        self.assertEqual(hashlib.sha256(raw).hexdigest(), digest)
        result = study.outputs(raw)
        evidence = "SIMULATED · fixed recovery policy"
        unit = "Productive share of reserved hours (%)"
        self.assertEqual(json.loads(result["values.json"]), {
            "evidence": evidence, "unit": unit, "source_sha256": digest,
            "as_of": "2026-12-13", "results": dict(expected),
        })
        svg = ElementTree.fromstring(result["plot.svg"])
        text = [node.text for node in svg.findall(".//{*}text")]
        self.assertEqual(text[1], f"{evidence}  /  {unit}")
        labels = [cell for name, value in expected for cell in (name, f"{value:.1f}")]
        self.assertEqual(text[2:], labels + ["0", "100"])

    def test_refuse_drift_and_recover(self):
        raw = study.INPUT.read_bytes()
        with self.assertRaisesRegex(ValueError, "source drift"):
            study.outputs(raw + b" ")
        result = study.outputs(raw)
        for name, content in result.items():
            self.assertEqual((study.HERE / name).read_text(), content)
