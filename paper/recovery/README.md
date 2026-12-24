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

## Optional seed sensitivity

[S] **SIMULATED.** The [paired replay](dispersion.py) uses the [original simulator](https://github.com/dimaggi-ai/reliability-economics/blob/16ff30c8c1ca93028964d4eaeca9514ccf03ce11/sim/reliability_sim.py) and the [original scenarios](https://github.com/dimaggi-ai/reliability-economics/blob/16ff30c8c1ca93028964d4eaeca9514ccf03ce11/sim/run.py#L147-L163). Each seed from 0 through 127 generates the same failure timeline at eight and 32 spare nodes within a scenario. The policy remains `auto-spares-ckpt`. Seeds 0–7 reproduce the four corresponding CSV means at their published precision. The extended run includes those seeds.

[S] [Results for 128 pairs per scenario](dispersion.json) use percentage points (pp) for changes and dispersion. The change is the mean of the within-seed differences in productive share, taking 32 spares minus eight. Each sample standard deviation (SD) uses a divisor of 127. The Monte Carlo standard error (MCSE) divides the SD of the paired differences by √128.

| Failure pattern | SD at 8 (pp) | SD at 32 (pp) | Mean change (pp) | Paired MCSE (pp) | Pairs gaining share |
|---|---:|---:|---:|---:|---:|
| [S] Independent | 0.681 | 0.646 | −0.968 | 0.011 | 0/128 |
| [S] Rack bursts | 1.469 | 0.548 | +2.426 | 0.114 | 124/128 |

[J] Both average effects keep their original signs. The four negative rack-burst pairs show why the average cannot guarantee a benefit on every run. The MCSE describes randomness under these simulator assumptions. Model error, uncertainty in real failure patterns and suitable reserve sizes remain unresolved.

[S] Reproduced offline with Python 3.12.6 and NumPy 2.3.3. The optional supplement checks both source files and the CSV against their recorded hashes. Run from the repository root. The first command regenerates only `dispersion.json`. The second compares it byte for byte without writing. The simulator replay test skips when NumPy is absent.

```sh
python3 paper/recovery/dispersion.py
python3 paper/recovery/dispersion.py --check
python3 -m unittest discover -s paper/recovery
```
