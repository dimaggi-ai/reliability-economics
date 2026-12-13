# Spare capacity under two failure patterns

[J] Capacity planners can use this offline study to check the comparison in the accompanying manuscript. The study uses the original scenario definitions and seed averages without refitting them. Values are shares of the full reserved envelope.

[S] **SIMULATED · fixed recovery policy.** Input checked 2026-12-13. [Input at the original revision](https://github.com/dimaggi-ai/reliability-economics/blob/16ff30c8c1ca93028964d4eaeca9514ccf03ce11/results/results.csv) · [MIT](https://github.com/dimaggi-ai/reliability-economics/blob/16ff30c8c1ca93028964d4eaeca9514ccf03ce11/LICENSE)

[S] Input `results/results.csv` has SHA-256 `fe0cebc8145dac53339ca32d1536cc21239c575baf863cc775fd6400f31a003b`. Reproduce from the repository root with Python 3.10+ and the standard library.

```sh
python3 paper/recovery/run.py
python3 paper/recovery/run.py --check
python3 -m unittest discover -s paper/recovery
```

[S] The first command regenerates the local figure and values. The second checks the committed outputs without rewriting them. The tests verify the reference values, reject a changed input and check recovery. No admission or infrastructure action is performed.
