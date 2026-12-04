# Code and Data Supplement

This anonymous supplement provides a compact implementation of **CalibHAI**, including uncertainty-enhanced human-AI aggregation, adaptive calibration, two-stage training, hyperparameter selection, and evaluation.

## Included files

- `calibhai.py`: complete training and evaluation code.
- `README.md`: setup, data format, and execution instructions.

No datasets, pretrained models, or extracted feature files are included. These files exceed the 50 MB supplement limit and may also be subject to their original distribution licenses. No external code or data repository is linked from this supplement.

## Requirements

- Python 3.10 or later
- NumPy 1.23 or later
- PyTorch 2.0 or later
- An NVIDIA GPU is recommended but not required

Install the required packages in an existing Python environment:

```bash
python -m pip install numpy torch
```

The implementation has no dependency on project-specific modules or scikit-learn.

## Data format

The script operates on precomputed AI probabilities and feature representations. The AI backbones are fixed during CalibHAI training, as described in the paper.

For every random seed, provide separate training, validation, and test JSON files. The default filenames are:

```text
data/
  train_cifar100_data_seed355.json
  val_cifar100_data_seed355.json
  test_cifar100_data_seed355.json
  ...
```

Each JSON file must contain the following fields:

```json
{
  "all_true_labels": [0, 1, 2],
  "all_human_labels": [0, 3, 2],
  "all_ai_probs": [
    [0.70, 0.20, 0.05, 0.05],
    [0.10, 0.40, 0.30, 0.20],
    [0.05, 0.10, 0.80, 0.05]
  ],
  "all_feat": [
    [0.12, -0.31, 0.44],
    [0.08, 0.27, -0.19],
    [-0.23, 0.11, 0.52]
  ]
}
```

The expected shapes are:

| Field | Shape | Description |
|---|---:|---|
| `all_true_labels` | `[N]` | Ground-truth class indices in `[0, K-1]` |
| `all_human_labels` | `[N]` | Human-predicted class indices in `[0, K-1]` |
| `all_ai_probs` | `[N, K]` | AI class probabilities |
| `all_feat` | `[N, D]` | Fixed AI feature representations |

All arrays in a split must contain the same number of samples. The class count `K` and feature dimension `D` must match across the three splits. Probability rows are clipped for numerical stability and renormalized by the script.

Additional fields from the original preprocessing pipeline, such as `all_ai_labels` and `all_logits`, may remain in the JSON files; they are ignored by this compact implementation.

## Reproducing the CIFAR-100N experiment

Place the precomputed split files in `data/` and run:

```bash
python calibhai.py \
  --data-dir data \
  --seeds 355 455 555 655 755 \
  --device cuda:0 \
  --output results/cifar100n_results.json
```

Use `--device cpu` when CUDA is unavailable. The default `--device auto` selects `cuda:0` when possible and otherwise uses the CPU.

Alternative filenames can be supplied with format templates:

```bash
python calibhai.py \
  --data-dir prepared_data \
  --train-template "train_seed{seed}.json" \
  --val-template "validation_seed{seed}.json" \
  --test-template "test_seed{seed}.json"
```

## Pipeline verification without data

The bundled smoke test creates a small synthetic problem in memory. It verifies data flow, model construction, both training stages, metric computation, configuration selection, and JSON output. It is not intended to reproduce paper results.

```bash
python calibhai.py --smoke-test --device cpu --output smoke_test_results.json
```

## Default experimental configuration

The defaults reproduce the implementation settings reported in the paper and appendix:

- Human uncertainty prior:
  - target diagonal accuracy: `0.75`
  - strength: `1.0`
- Aggregation module:
  - architecture: `D -> 64 -> K`
  - activation: ReLU
  - dropout: `0.3`
  - epochs: `300`
  - optimizer: AdamW
  - learning rate: `1e-3`
  - weight decay: `1e-4`
- Adaptive calibration module:
  - architecture: `D -> 64 -> 1`
  - activation: ReLU
  - dropout: `0.0`
  - epochs: `20`
  - optimizer: AdamW
  - learning rate: `3e-4`
  - weight decay: `1e-5`
  - minimum temperature: `1.0`
  - temperature-length candidates: `0.1, 0.2, ..., 1.0`
- Evaluation:
  - five random seeds: `355, 455, 555, 655, 755`
  - ECE bins: `15`
  - metrics: accuracy, ECE, NLL, and multiclass Brier score

Training uses full-batch optimization, matching the provided experimental code. In Stage 1, the aggregation module is selected by validation accuracy while the calibrator is disabled. In Stage 2, the aggregation module is frozen and the calibrator is selected using

```text
validation ECE + 0.1 * (1 - validation accuracy).
```

The temperature-length configuration is selected by mean validation ECE across the specified random seeds. Test results are not used for model or hyperparameter selection.

## Output

The output JSON contains:

- all command-line configuration values;
- validation and test metrics for every seed and temperature range;
- mean and standard deviation across seeds;
- the temperature-length value selected by validation ECE; and
- the final selected validation and test summaries.

Accuracy and ECE are stored as fractions in `[0, 1]`; the console displays them as percentages. NLL and Brier scores are stored in their original scales.

## Notes on reproducibility

- The same train/validation/test split must be used for a given seed.
- The human posterior matrix is estimated only from the training split.
- The AI probabilities and feature representations must be generated before running this script and remain fixed throughout both training stages.
- Validation data are used only for checkpoint and hyperparameter selection.
- Test data are evaluated only after training each configuration.
- Exact GPU results may vary slightly across PyTorch and CUDA versions despite deterministic random-state settings.

## Data availability in this archive

The experimental datasets and derived AI feature files are intentionally omitted to comply with the 50 MB code-supplement limit. This archive is therefore code-only. Reviewers can inspect the full method implementation and run the synthetic smoke test without downloading any external material.
