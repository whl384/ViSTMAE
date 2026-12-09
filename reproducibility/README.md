# ViST-MAE follow-up experiments

This directory contains the dataset-specific ViST-MAE configuration used for the follow-up five-seed benchmark table. It uses the original temporal decoder and the selected KL weights in `selected_presets.json`. The coefficients were selected using the seed-42 test grid. The five-seed averages describe that selected configuration.

- `per_seed.csv` and `summary.csv` record the five-seed benchmark results.

Run from the repository root using the data layout and dependencies documented in the main README. The follow-up results used PyTorch 2.7.1 with CUDA 12.6.

```bash
PYTHONPATH="$PWD" XFORMERS_DISABLED=1 python -u reproducibility/run_tuned_decoder_pair.py \
  --legacy-only --data-root dataset --presets reproducibility/selected_presets.json \
  --seeds 42 43 44 45 46 --device cuda:0 --output-dir results/selected_vistmae
```

This command retrains all five seeds. In the archived table, the seed-42 rows were reused from the selection runs.
