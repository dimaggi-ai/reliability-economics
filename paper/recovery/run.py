"""Offline reproduction. No network, credentials or capacity admissions."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
INPUT = HERE.parents[1] / 'results/results.csv'
DIGEST = 'fe0cebc8145dac53339ca32d1536cc21239c575baf863cc775fd6400f31a003b'
TITLE = 'Spare capacity under two failure patterns'
LABEL = 'SIMULATED · fixed recovery policy'
UNIT = 'Productive share of reserved hours (%)'
LIMIT = 100


def analyze(data):
    rows = list(csv.DictReader(data.splitlines()))
    results = []
    for scenario, label in (("independent", "Independent"), ("rack-bursts-b16", "Rack bursts")):
        for k in (0, 2, 8, 32):
            matches = [float(r["ettr"]) for r in rows
                       if r["scenario"] == scenario and r["policy"] == "auto-spares-ckpt"
                       and int(r["spare_nodes"]) == k]
            if len(matches) != 1 or not 0 <= matches[0] <= 1:
                raise ValueError("missing, duplicated or invalid scenario")
            results.append((f"{label}, {k} spares", round(matches[0] * 100, 1)))
    return results


def figure(rows):
    height = 139 + 42 * len(rows)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 860 {height}" role="img">',
        f'<title>{TITLE}</title><rect width="860" height="{height}" fill="#f5f8fb"/>',
        '<g fill="#142d44" font-family="sans-serif">',
        f'<text x="22" y="35" font-size="24" font-weight="bold">{TITLE}</text>',
        f'<text x="22" y="65" font-size="16">{LABEL}  /  {UNIT}</text>',
    ]
    for i, (name, value) in enumerate(rows):
        if not 0 <= value <= LIMIT:
            raise ValueError("figure scale exceeded")
        y = 88 + i * 42
        color = "#096b68" if i < len(rows) // 2 else "#335997"
        parts.extend([
            f'<text x="22" y="{y+17}" font-size="17">{name}</text>',
            f'<rect x="320" y="{y}" width="407" height="23" fill="#e1e8ef"/>',
            f'<rect x="320" y="{y}" width="{407*value/LIMIT:.3f}" height="23" fill="{color}"/>',
            f'<text x="831" y="{y+17}" text-anchor="end" font-size="17">{value:.1f}</text>',
        ])
    parts.append(f'<text x="320" y="{height-19}" font-size="15">0</text>'
                 f'<text x="727" y="{height-19}" text-anchor="end" font-size="15">{LIMIT}</text></g></svg>')
    return chr(10).join(parts) + chr(10)


def outputs(raw):
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("source drift: check provenance before refreshing")
    rows = analyze(raw.decode("utf-8"))
    record = dict(evidence=LABEL, unit=UNIT, source_sha256=DIGEST, as_of="2026-12-13",
                  results=dict(rows))
    result = {"plot.svg": figure(rows),
              "values.json": json.dumps(record, indent=2, allow_nan=False) + chr(10)}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for name, content in outputs(INPUT.read_bytes()).items():
        target = HERE / name
        if args.check:
            if not target.is_file() or target.read_text() != content:
                raise SystemExit("missing or stale " + name)
        else:
            target.write_text(content)
    print(LABEL, "verified", len(analyze(INPUT.read_text())), "rows")
