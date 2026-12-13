"""Optional paired seed sensitivity. Never rewrite the eight-seed baseline."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import runpy
import statistics

OUTPUT = Path(__file__).with_suffix(".json")
ROOT = OUTPUT.resolve().parents[2]
SOURCES = {
    "sim/reliability_sim.py": "0bb7f1cd9c90ea942b7783d1e07a3f6c82f1e06bd89b3f01ce2046805a5f63c3",
    "sim/run.py": "80fc353758f1d077b20d0abb1caa1348672296f30938986936e56c2284fb547a",
    "results/results.csv": "fe0cebc8145dac53339ca32d1536cc21239c575baf863cc775fd6400f31a003b",
}
POLICY = "auto-spares-ckpt"
N = 128


def summarize(eight, thirty_two):
    """Inputs are fractions in seed order, with the same seeds in each arm."""
    if len(eight) != len(thirty_two) or len(eight) < 2:
        raise ValueError("need at least two matched seed pairs")
    if any(type(x) not in (int, float) or not 0 <= x <= 1 for x in eight + thirty_two):
        raise ValueError("invalid productive share")

    # The simulator returns ETTR rounded to four decimal places. Work in
    # hundredths of a percentage point to avoid subtraction rounding.
    a = [round(x * 10000) for x in eight]
    b = [round(x * 10000) for x in thirty_two]
    delta = [y - x for x, y in zip(a, b)]
    sd = statistics.stdev(delta) / 100
    return {
        "mean_8_pct": round(statistics.mean(a) / 100, 6),
        "mean_32_pct": round(statistics.mean(b) / 100, 6),
        "sample_sd_8_pp": round(statistics.stdev(a) / 100, 6),
        "sample_sd_32_pp": round(statistics.stdev(b) / 100, 6),
        "mean_32_minus_8_pp": round(statistics.mean(delta) / 100, 6),
        "paired_sample_sd_pp": round(sd, 6),
        "paired_mcse_pp": round(sd / math.sqrt(len(delta)), 6),
        "positive_pairs": sum(d > 0 for d in delta),
        "negative_pairs": sum(d < 0 for d in delta),
        "tied_pairs": delta.count(0),
    }


def replay(root=ROOT):
    for path, expected in SOURCES.items():
        if hashlib.sha256((root / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"source drift in {path}")
    with (root / "results/results.csv").open(encoding="utf-8", newline="") as stream:
        baseline = {(r["scenario"], int(r["spare_nodes"])): float(r["ettr"])
                    for r in csv.DictReader(stream) if r["policy"] == POLICY}

    # Load only the pinned simulator. Reuse the scenarios from sim/run.py
    # without requiring the plotting stack to import it.
    sim = runpy.run_path(str(root / "sim/reliability_sim.py"))
    config, run = sim["Config"], sim["run_policy"]
    rate = config().single_rate_per_node_h * config().nodes
    regimes = {
        "independent": {},
        "rack-bursts-b16": {"burst_rate_per_h": 0.5 * rate / 16, "burst_blast": 16},
    }
    results = {}
    for scenario, settings in regimes.items():
        arms = {}
        for spares in (8, 32):
            shares = [run(config(seed=seed, spare_nodes=spares, **settings), POLICY)["ettr"]
                      for seed in range(N)]
            if round(statistics.mean(shares[:8]), 3) != baseline[scenario, spares]:
                raise ValueError(f"eight-seed mismatch for {scenario}, {spares} spares")
            arms[spares] = shares
        results[scenario] = summarize(arms[8], arms[32])

    record = {
        "evidence": "SIMULATED",
        "as_of": "2026-12-13",
        "source_revision": "16ff30c8c1ca93028964d4eaeca9514ccf03ce11",
        "source_sha256": SOURCES,
        "policy": POLICY,
        "metric": "Productive share of reserved hours (pct = percent, pp = percentage points)",
        "first_seed": 0,
        "last_seed": N - 1,
        "pairs_per_scenario": N,
        "baseline_prefix_seeds": 8,
        "results": results,
    }
    return (json.dumps(record, indent=2, allow_nan=False) + "\n").encode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    try:
        data = replay()
    except (ImportError, OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
    if args.check:
        if not OUTPUT.is_file() or OUTPUT.read_bytes() != data:
            raise SystemExit("missing or stale dispersion.json")
        print("SIMULATED paired comparison reproduced, eight-seed baseline matched")
    else:
        OUTPUT.write_bytes(data)
