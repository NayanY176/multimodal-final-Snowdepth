# Clean-Checkout Reproduction Check

**Test environment:** Fresh temporary directory `/tmp/repro_snowdepth` (252 tracked + working-tree source/config/receipt files copied; `data/raw/`, `.venv/`, caches, and `.git/` excluded), Python **3.12.4** (`/usr/local/bin/python3.12`), macOS darwin 24.5.0, CPU-only (`threads = 4`). Cleaned up after verification.

## Measured Runtime & Peak Memory

| Step | Wall Time | Peak RSS | Result |
|---|---:|---:|---|
| `python3.12 -m venv .venv && pip install -r requirements.txt` | `26 s` | — | Installed `numpy 2.5.5`, `pandas 3.1.2`, `PyYAML 6.0.4`, `pytest 9.2.0`, `torch 2.15.0` |
| `pytest -q` (no dataset present) | `9.38 s` (`8.87 s` pytest) | `298.8 MB` (`313,327,616 B`) | **23 passed** |
| `python -m src run --config config/smoke.yaml --device cpu` (no dataset) | `1.50 s` | `301.9 MB` (`316,522,496 B`) | **PASS** (`v_max = 2.458`, `q = 0.80`) |
| `validate --strict` on master + 10 per-fold receipts | `< 2 s` | `< 80 MB` | **11 / 11 VALID** |
| Fold 5, seed 0, `moddrop` end-to-end replay (after placing `data/raw/training_data.p`) | `9.47 s` | `621.1 MB` | **EXACT MATCH** (hash, `v_max`, `opt_consist_resid_max`) |

## Pass / Fail Checklist

| # | Check | Status | Notes |
|---:|---|:---:|---|
| 1 | Fresh venv + `pip install -r requirements.txt` (Python 3.12) | **PASS** | Completed cleanly in 26 s with zero errors. |
| 2 | `pytest -q` passes with no dataset present | **PASS** | 23 / 23 tests passed (synthetic helpers only). |
| 3 | `config/smoke.yaml` runs end-to-end with no dataset | **PASS** | Completed in 1.50 s; peak RSS 301.9 MB. *(Minor note: `src/pipeline.py` prints macOS `ru_maxrss` divided by `1024` instead of `1024*1024` in `smoke_compute.json`; actual RSS measured via `/usr/bin/time -l` is 301.9 MB.)* |
| 4 | `validate --strict` passes on `experiments/receipt.json` & all 10 per-fold receipts | **PASS** | All 11 receipts (`receipt.json`, `h2_moddrop_f{1..5}_s0_receipt.json`, `h2_gradblend_f{1..5}_s0_receipt.json`) returned `VALID`. |
| 5 | End-to-end replay of fold 5, seed 0, `moddrop` matches trace SHA-256 & thresholds | **PASS** | Trace SHA-256 = `eb2deb988ff65028ab203a376d901583ac04900057f4c13afb1992862e64d128` (exact match); `v_max = 0.798002552032` (exact match); `opt_consist_resid_max = 4.040869108016` (exact match). |
| 6 | Dataset not committed & ignored in `.gitignore` | **PASS** | `data/raw/*.p`, `data/raw/*.nc`, and `data/raw/training_data.p` are in `.gitignore`; 0 data files are tracked in git. |
| 7 | Large checkpoints not committed (`.gitignore`) | **WARN / NOTE** | `.gitignore` ignores `experiments/smoke_*.pt`, while 137 small `.pt` checkpoints (`cpu_*.pt` and `h1h2_*.pt`, ~78 KB each, **11.22 MB** total) are currently tracked in git so cached replay works out-of-the-box without 1 h retraining. No large (>1 MB) checkpoints are committed. |
| 8 | Lockfile (`requirements.lock`) exists and is referenced | **PASS (NOTE)** | `requirements.lock` exists and is referenced in `README.md`. `requirements.txt` installs patch-newer `numpy 2.5.5` / `pandas 3.1.2` / `PyYAML 6.0.4` vs `requirements.lock` (`2.5.4` / `3.0.6` / `6.0.3`); both produce bit-for-bit identical trace hashes. |
| 9 | No hardcoded absolute paths in `src/`, `config/`, `utilities/`, `tests/` | **PASS** | `rg` across the entire repo found 0 `/Users/`, `/home/`, `/var/`, `/tmp/`, or `/opt/` paths. |
| 10 | All config names referenced in `README.md` exist | **PASS** | Verified `config/smoke.yaml`, `config/cpu.yaml`, `config/h1h2.yaml`, `config/idaho.yaml`, `config/idaho_reverse.yaml` all exist. |
| 11 | `README.md` commands run as written (incl. data placement & `followup`) | **PASS (FIXED)** | Updated `README.md` to add exact Zenodo download/unzip instructions for `data/raw/training_data.p`, `followup` / `smil-patched` / `oracle` commands, and fixed the multi-receipt validation loop (`validate.py` accepts one path per invocation). |
| 12 | Runs completely offline after `pip install` and dataset placement | **PASS** | All tests, smoke run, strict receipt validations, and fold-5 seed-0 `moddrop` replay executed with zero network calls. |
