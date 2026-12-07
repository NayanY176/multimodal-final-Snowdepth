# Multimodal snow depth under missing optical evidence: Progress Gate

Evidence-bounded system: each (station, date) query goes through a deterministic checker and a fail-closed gate
(Predict / Repair / Defer) before a typed `SnowDepthClaim` is issued. CPU only, no network after the data download.

## Progress Gate checklist (RFP section 7)
| Required | Where |
|---|---|
| Clean installation | `pip install -r requirements.txt` (pinned versions: `requirements.lock`); a fresh unzip was tested with `pytest -q` |
| CPU smoke test | `python -m src run --config config/smoke.yaml --device cpu`; log: `evidence/smoke_run.log` |
| Working data / replay pipeline | `src/data.py` (Alps table), cached checkpoints `experiments/cpu_*.pt`; replay reproduces the receipt hash |
| End-to-end CPU baseline | `python -m src evaluate --config config/cpu.yaml --device cpu`; log: `evidence/cpu_evaluate.log` |
| Five-fold H1/H2 evidence | `python -m src h1h2 --config config/h1h2.yaml --device cpu` → `experiments/h1h2_*.json` |
| One checker | `src/checker.py` (+ `src/gate.py`, `src/system.py`) |
| Preliminary receipt | `experiments/receipt.json` (+ `experiments/trace.npz`) |
| One injected failure | `src/injection.py`; scenarios `cloud_*`, `sar_fault_20`, `silent_optical_30` in the receipt |
| Measured runtime / memory | `experiments/compute.json`, `experiments/h1h2_compute.json` |
| Updated fallback plan | `PROGRESS_GATE_REPORT` (separate document) |

## Reproduction (clean checkout)
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# download training_data.p (inside model_training.zip) from https://doi.org/10.5281/zenodo.13342108 into data/raw/
pytest -q
python -m src run      --config config/smoke.yaml --device cpu
python -m src evaluate --config config/cpu.yaml   --device cpu
python -m utilities.verification.validate --strict experiments/receipt.json
# Full H1/H2 (5 folds × 5 seeds × 5 methods; ~1 h on 4 CPU threads, << 4 h budget):
python -m src h1h2     --config config/h1h2.yaml  --device cpu
```
`evaluate` reuses cached `experiments/cpu_*.pt` (delete to retrain).
`h1h2` writes fold-tagged checkpoints `experiments/h1h2_*_f{k}_s{s}.pt` and
`experiments/h1h2_{raw,summary,smil_tune,compute}.json` plus per-fold receipts/traces.
`pytest -q` needs no dataset (synthetic helpers).

## What the system does
1. **Checker** (`src/checker.py`, deterministic, never sees labels): optical degradation d = 1 if any optical input
   is missing **or** if optical is inconsistent with SAR/terrain/season (ridge residual > threshold fitted on
   clean validation residuals — never on the silent_optical injection); SAR valid = finite and inside training limits;
   interval width <= v_max; estimate/lower bound clipped at 0. A1: imputed optical embedding dim-std / effective
   rank below fold-val floors → repair blocked. **All thresholds are refit per fold rotation on that rotation's
   validation fold only** (rule: `val = ((test - 2) mod 5) + 1`).
2. **Gate** (`src/gate.py`): PREDICT / REPAIR / DEFER (fail closed). Repair model is SMIL unless val-only tuning
   finds SMIL worse than zero-fill at 100% optical loss, in which case Repair = moddrop (proposal fallback).
3. **Models**: concat (zero-fill), moddrop, SMIL (val-tuned), gradient blending (Wang et al. 2020 adaptation),
   no_optical. OGR, Gaussian NLL, and interval ECE reported per model / cloud level.
4. **Receipt**: thresholds, checker outputs, counts, task/policy metrics, obligations O1–O7, trace hash.
   `utilities/verification/validate.py` re-derives the trace hash.

## Failure injection (seeded, deterministic)
`cloud`, `sar_fault`, `silent_optical` as before. Consistency check is the informative detector for silent corruption.

## Known limitations
- "Optical" is snow-cover products (IMS binary mask and cumulative features), not raw Sentinel-2.
- Cloud is injected as independent per-query loss of the whole optical group.
- Optical consistency is a linear one-sided ridge residual; silent "no snow" often mimics natural no-snow.
- GradBlend is a CPU-friendly adaptation (aux heads + overfitting-based blend weights on a train holdout), not a
  line-by-line reimplementation of Wang et al.
- OGR is defined as RMSE_test / RMSE_train under matched optical dropout (documented in `src/calibration.py`).
- Issued-claim RMSE is on the gated subset only — do not compare it directly to full-population cloud-sweep RMSE.
- The Idaho NetCDF configs (`config/idaho*.yaml`) are legacy and untested after the refactor.
