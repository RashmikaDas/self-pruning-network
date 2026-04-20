# Self-Pruning Neural Network (CIFAR-10)

This folder contains a complete single-script solution for a self-pruning neural network case study.

## Files

- `self_pruning_case_study.py` — full implementation:
  - `PrunableLinear` with learnable `gate_scores`
  - training with `TotalLoss = CrossEntropy + lambda * SparsityLoss`
  - sparsity evaluation and multi-lambda comparison
  - report and plot generation
- `requirements.txt` — minimal dependencies
- `artifacts/REPORT.md` — generated short report
- `artifacts/results.json` — generated structured results
- `artifacts/gate_distribution_lambda_*.png` — generated gate histogram for best model

## Quick Run

Use at least three lambda values, for example:

```bash
/Users/admin17/self-pruning-network/.venv/bin/python self_pruning_case_study.py \
  --epochs 1 \
  --lambdas 1e-6,1e-5,1e-4 \
  --output-dir ./artifacts
```

## Notes

- `--epochs` controls training depth (increase for stronger accuracy/sparsity signal).
- `--train-subset-size` and `--test-subset-size` can speed up experimentation.
- A torchvision/numpy deprecation warning may appear while loading CIFAR metadata; it does not block training.
