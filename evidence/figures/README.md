# Progress Gate figures

Generated from the CPU baseline receipt / results (`experiments/receipt.json`,
`experiments/cpu_results.json`, `experiments/receipt_moddrop.json`).

| File | Use in report |
|---|---|
| `fig1_rmse_vs_optical_loss` | Section 3 task-performance table |
| `fig2_gate_actions` | Section 4 scenario action counts |
| `fig3_false_admission` | Section 3–4 gated vs ungated policy |
| `fig4_silent_optical` | Section 4 silent corruption / unwarranted claims |
| `fig5_repair_comparison` | Section 4 SMIL vs dropout repair at 100% cloud |
| `fig6_clean_policy_snapshot` | Section 3 clean-policy summary |

PNG (300 dpi) and PDF versions of each figure are provided.

Regenerate:

```bash
pip install matplotlib
python utilities/figures/make_progress_gate_figures.py
```
