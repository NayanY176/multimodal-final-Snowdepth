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
| One checker | `src/checker.py` (+ `src/gate.py`, `src/system.py`) |
| Preliminary receipt | `experiments/receipt.json` (+ `experiments/trace.npz`) |
| One injected failure | `src/injection.py`; scenarios `cloud_*`, `sar_fault_20`, `silent_optical_30` in the receipt |
| Measured runtime / memory | `experiments/compute.json` (training + evaluation), `experiments/compute_replay.json` (replay) |
| Updated fallback plan | `PROGRESS_GATE_REPORT` (separate document) |

## Reproduction gate
    pip install -r requirements.txt
    # download training_data.p (inside model_training.zip) from https://doi.org/10.5281/zenodo.13342108 into data/raw/
    pytest -q
    python -m src run      --config config/smoke.yaml --device cpu
    python -m src evaluate --config config/cpu.yaml   --device cpu
    python -m utilities.verification.validate --strict experiments/receipt.json
`evaluate` reuses the cached checkpoints in `experiments/` (delete `experiments/cpu_*.pt` to retrain).
`pytest -q` needs no dataset (it uses the synthetic smoke config).

## What the system does
1. **Checker** (`src/checker.py`, deterministic, never sees labels): optical degradation d = 1 if any optical input
   is missing; SAR valid = finite and inside limits fitted on training data; interval width <= v_max;
   estimate and lower bound clipped at 0. v_max is tuned on a validation fold (fold 4), never on the test fold (fold 5).
2. **Gate** (`src/gate.py`): PREDICT (optical and SAR pass), REPAIR (optical missing, SAR valid: the optical group is
   masked and the model's missing-modality path is used), DEFER (SAR invalid, interval too wide, or any state not
   listed: fail closed).
3. **Claim**: `SnowDepthClaim` with location, estimate, interval, risk tier and provenance (dataset DOI and SHA-256,
   row date and orbit, availability, config hash, action).
4. **Receipt** (`experiments/receipt.json`): thresholds, per-scenario counts, task performance and policy metrics
   (reported separately), obligation audit over issued claims, unwarranted claims, sample claims, and a trace hash.
   `utilities/verification/validate.py` is this project's own strict validator (it re-derives the trace hash).

## Failure injection (seeded, deterministic)
`cloud` (optical inputs missing), `sar_fault` (SAR values far out of range), `silent_optical` (optical replaced by
plausible "no snow" values: the checker cannot see this one; it produces the explicit unwarranted claims).

## Known limitations
- "Optical" is snow-cover products (IMS binary mask and cumulative features), not raw Sentinel-2.
- Cloud is injected as independent per-query loss of the whole optical group. Detection rates for `cloud` and
  `sar_fault` are 1.0 by construction (NaN / extreme values); `silent_optical` is the informative test.
- One held-out test fold, one validation fold, 3 seeds for the model sweep; the gate evaluation uses seed 0.
- The "A1 embedding-collapse check", the optical consistency check, gradient blending, OGR, ECE/NLL are not built.
- `src/checker.py` obligation O4 (provenance complete) is enforced by construction in `build_claims` and checked
  by the validator, not by a runtime test on every query.
- The Idaho NetCDF configs (`config/idaho*.yaml`) are legacy and untested after the refactor.
- SMIL is implemented from the paper's description (division of the prior mix by K is our deviation), untuned.
