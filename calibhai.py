"""Anonymous reproducibility code for CalibHAI.

This single-file implementation contains the uncertainty-enhanced aggregation
and adaptive calibration pipeline used in the paper. Dataset files are not
distributed in the code supplement because of the submission size limit.
See README.md for the expected JSON schema and example commands.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


EPS = 1e-8
DEFAULT_SEEDS = [355, 455, 555, 655, 755]
DEFAULT_T_LENGTHS = [round(value, 1) for value in np.arange(0.1, 1.1, 0.1)]


@dataclass
class SplitData:
    """Full-batch tensors for one dataset split."""

    features: torch.Tensor
    labels: torch.Tensor
    human_labels: torch.Tensor
    ai_probs: torch.Tensor

    @property
    def num_samples(self) -> int:
        return int(self.labels.shape[0])

    @property
    def num_classes(self) -> int:
        return int(self.ai_probs.shape[1])

    @property
    def feature_dim(self) -> int:
        return int(self.features.shape[1])


def set_seed(seed: int) -> None:
    """Set all random states used by this script."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def resolve_device(specification: str) -> torch.device:
    if specification == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(specification)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("A CUDA device was requested, but CUDA is unavailable.")
    return device


def normalize_probabilities(probabilities: np.ndarray) -> np.ndarray:
    probabilities = np.asarray(probabilities, dtype=np.float32)
    probabilities = np.nan_to_num(
        probabilities,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    probabilities = np.clip(probabilities, EPS, None)
    row_sums = probabilities.sum(axis=1, keepdims=True)
    return (probabilities / np.clip(row_sums, EPS, None)).astype(np.float32)


def _require_keys(payload: dict[str, Any], path: Path) -> None:
    required = {
        "all_true_labels",
        "all_human_labels",
        "all_ai_probs",
        "all_feat",
    }
    missing = sorted(required.difference(payload))
    if missing:
        raise ValueError(f"{path} is missing required keys: {missing}")


def load_split(path: Path, device: torch.device) -> SplitData:
    """Load one precomputed split using the JSON schema in README.md."""

    if not path.is_file():
        raise FileNotFoundError(f"Dataset split not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    _require_keys(payload, path)

    labels = np.asarray(payload["all_true_labels"], dtype=np.int64)
    human_labels = np.asarray(payload["all_human_labels"], dtype=np.int64)
    ai_probs = normalize_probabilities(payload["all_ai_probs"])
    features = np.asarray(payload["all_feat"], dtype=np.float32)

    if labels.ndim != 1 or human_labels.ndim != 1:
        raise ValueError(f"Labels in {path} must be one-dimensional arrays.")
    if ai_probs.ndim != 2 or features.ndim != 2:
        raise ValueError(f"Probabilities and features in {path} must be matrices.")

    sample_counts = {
        labels.shape[0],
        human_labels.shape[0],
        ai_probs.shape[0],
        features.shape[0],
    }
    if len(sample_counts) != 1:
        raise ValueError(f"Arrays in {path} have inconsistent sample counts.")

    num_classes = ai_probs.shape[1]
    if labels.size == 0:
        raise ValueError(f"Dataset split is empty: {path}")
    if labels.min() < 0 or labels.max() >= num_classes:
        raise ValueError(f"Ground-truth labels in {path} are outside [0, K-1].")
    if human_labels.min() < 0 or human_labels.max() >= num_classes:
        raise ValueError(f"Human labels in {path} are outside [0, K-1].")

    return SplitData(
        features=torch.tensor(features, dtype=torch.float32, device=device),
        labels=torch.tensor(labels, dtype=torch.long, device=device),
        human_labels=torch.tensor(human_labels, dtype=torch.long, device=device),
        ai_probs=torch.tensor(ai_probs, dtype=torch.float32, device=device),
    )


def validate_splits(train: SplitData, val: SplitData, test: SplitData) -> None:
    dimensions = {
        (split.num_classes, split.feature_dim)
        for split in (train, val, test)
    }
    if len(dimensions) != 1:
        raise ValueError("Train, validation, and test dimensions must match.")


def get_dirichlet_concentrations(
    target_accuracy: float,
    strength: float,
    num_classes: int,
) -> tuple[float, float]:
    """Return diagonal and off-diagonal concentrations used in the paper."""

    if not 0.0 < target_accuracy < 1.0:
        raise ValueError("target_accuracy must be in (0, 1).")
    if strength <= 0.0:
        raise ValueError("strength must be positive.")
    if num_classes < 2:
        raise ValueError("num_classes must be at least 2.")

    off_diagonal = 0.1
    diagonal = (
        off_diagonal
        * (num_classes - 1)
        * target_accuracy
        / (1.0 - target_accuracy)
    )
    diagonal = 1.0 + strength * diagonal
    off_diagonal = 1.0 + strength * off_diagonal
    return diagonal, off_diagonal


def build_human_posterior(
    labels: torch.Tensor,
    human_labels: torch.Tensor,
    num_classes: int,
    target_accuracy: float = 0.75,
    strength: float = 1.0,
) -> torch.Tensor:
    """Estimate P(y | h) from the training split with Dirichlet smoothing."""

    true_np = labels.detach().cpu().numpy()
    human_np = human_labels.detach().cpu().numpy()
    confusion = np.zeros((num_classes, num_classes), dtype=np.float32)
    np.add.at(confusion, (true_np, human_np), 1.0)

    diagonal, off_diagonal = get_dirichlet_concentrations(
        target_accuracy=target_accuracy,
        strength=strength,
        num_classes=num_classes,
    )
    prior = np.full(
        (num_classes, num_classes),
        off_diagonal,
        dtype=np.float32,
    )
    np.fill_diagonal(prior, diagonal)

    posterior = confusion + prior
    posterior /= np.clip(posterior.sum(axis=0, keepdims=True), EPS, None)
    return torch.tensor(posterior, dtype=torch.float32, device=labels.device)


class AdaptiveTemperature(nn.Module):
    """Instance-dependent scalar temperature predicted from AI features."""

    def __init__(
        self,
        feature_dim: int,
        hidden_dim: int = 64,
        dropout: float = 0.0,
        t_min: float = 1.0,
        t_length: float = 0.5,
    ) -> None:
        super().__init__()
        self.t_min = float(t_min)
        self.t_length = float(t_length)
        self.network = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        features: torch.Tensor,
        raw_logits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        temperature = self.t_min + self.t_length * torch.sigmoid(
            self.network(features)
        )
        return raw_logits / temperature, temperature


class CalibHAI(nn.Module):
    """Uncertainty-enhanced aggregation followed by adaptive calibration."""

    def __init__(
        self,
        feature_dim: int,
        num_classes: int,
        fusion_hidden_dim: int = 64,
        fusion_dropout: float = 0.3,
        calibration_hidden_dim: int = 64,
        calibration_dropout: float = 0.0,
        t_min: float = 1.0,
        t_length: float = 0.5,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.feature_correction = nn.Sequential(
            nn.Linear(feature_dim, fusion_hidden_dim),
            nn.ReLU(),
            nn.Dropout(fusion_dropout),
            nn.Linear(fusion_hidden_dim, num_classes),
        )
        self.calibrator = AdaptiveTemperature(
            feature_dim=feature_dim,
            hidden_dim=calibration_hidden_dim,
            dropout=calibration_dropout,
            t_min=t_min,
            t_length=t_length,
        )

    @staticmethod
    def get_human_distribution(
        human_labels: torch.Tensor,
        posterior: torch.Tensor,
    ) -> torch.Tensor:
        distribution = posterior[:, human_labels].transpose(0, 1)
        distribution /= distribution.sum(dim=1, keepdim=True).clamp_min(EPS)
        return distribution.clamp_min(EPS)

    def forward(
        self,
        features: torch.Tensor,
        human_labels: torch.Tensor,
        ai_probs: torch.Tensor,
        posterior: torch.Tensor,
        use_calibrator: bool,
    ) -> dict[str, torch.Tensor | None]:
        ai_probs = ai_probs / ai_probs.sum(dim=1, keepdim=True).clamp_min(EPS)
        human_probs = self.get_human_distribution(human_labels, posterior)
        raw_logits = (
            torch.log(ai_probs.clamp_min(EPS))
            + torch.log(human_probs)
            + self.feature_correction(features)
        )

        if use_calibrator:
            logits, temperature = self.calibrator(features, raw_logits)
        else:
            logits, temperature = raw_logits, None

        return {
            "logits": logits,
            "probs": F.softmax(logits, dim=1),
            "raw_logits": raw_logits,
            "temperature": temperature,
        }


def expected_calibration_error(
    probs: torch.Tensor,
    labels: torch.Tensor,
    num_bins: int = 15,
) -> float:
    confidence, predictions = probs.max(dim=1)
    correct = predictions.eq(labels)
    boundaries = torch.linspace(0, 1, num_bins + 1, device=probs.device)
    ece = torch.zeros((), device=probs.device)

    for lower, upper in zip(boundaries[:-1], boundaries[1:]):
        in_bin = confidence.gt(lower) & confidence.le(upper)
        proportion = in_bin.float().mean()
        if proportion.item() > 0:
            accuracy = correct[in_bin].float().mean()
            average_confidence = confidence[in_bin].mean()
            ece += proportion * torch.abs(accuracy - average_confidence)
    return float(ece.item())


def evaluate(
    model: CalibHAI,
    split: SplitData,
    posterior: torch.Tensor,
    use_calibrator: bool,
) -> dict[str, float]:
    model.eval()
    with torch.no_grad():
        output = model(
            split.features,
            split.human_labels,
            split.ai_probs,
            posterior,
            use_calibrator=use_calibrator,
        )
        probs = output["probs"]
        logits = output["logits"]
        assert isinstance(probs, torch.Tensor)
        assert isinstance(logits, torch.Tensor)

        one_hot = F.one_hot(split.labels, num_classes=split.num_classes).float()
        metrics = {
            "accuracy": float(probs.argmax(dim=1).eq(split.labels).float().mean()),
            "ece": expected_calibration_error(probs, split.labels),
            "nll": float(F.cross_entropy(logits, split.labels)),
            "brier": float(((probs - one_hot) ** 2).sum(dim=1).mean()),
        }
        temperature = output["temperature"]
        if isinstance(temperature, torch.Tensor):
            metrics["temperature_mean"] = float(temperature.mean())
            metrics["temperature_std"] = float(
                temperature.std(unbiased=False)
            )
        return metrics


def _set_stage(model: CalibHAI, stage: int) -> Iterable[nn.Parameter]:
    if stage == 1:
        model.feature_correction.requires_grad_(True)
        model.calibrator.requires_grad_(False)
        return model.feature_correction.parameters()
    if stage == 2:
        model.feature_correction.requires_grad_(False)
        model.calibrator.requires_grad_(True)
        return model.calibrator.parameters()
    raise ValueError(f"Unsupported training stage: {stage}")


def train_one_configuration(
    model: CalibHAI,
    train: SplitData,
    val: SplitData,
    test: SplitData,
    posterior: torch.Tensor,
    stage1_epochs: int,
    stage2_epochs: int,
    fusion_lr: float,
    fusion_weight_decay: float,
    calibration_lr: float,
    calibration_weight_decay: float,
    selection_accuracy_weight: float,
) -> dict[str, dict[str, float]]:
    """Train aggregation first and adaptive calibration second."""

    stage1_optimizer = torch.optim.AdamW(
        _set_stage(model, stage=1),
        lr=fusion_lr,
        weight_decay=fusion_weight_decay,
        betas=(0.9, 0.999),
        eps=1e-8,
    )
    best_stage1_state = copy.deepcopy(model.state_dict())
    best_stage1_accuracy = -float("inf")

    for _ in range(stage1_epochs):
        model.train()
        output = model(
            train.features,
            train.human_labels,
            train.ai_probs,
            posterior,
            use_calibrator=False,
        )
        logits = output["logits"]
        assert isinstance(logits, torch.Tensor)
        loss = F.cross_entropy(logits, train.labels)
        stage1_optimizer.zero_grad()
        loss.backward()
        stage1_optimizer.step()

        val_metrics = evaluate(model, val, posterior, use_calibrator=False)
        if val_metrics["accuracy"] > best_stage1_accuracy:
            best_stage1_accuracy = val_metrics["accuracy"]
            best_stage1_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_stage1_state)
    uncalibrated_val = evaluate(model, val, posterior, use_calibrator=False)
    uncalibrated_test = evaluate(model, test, posterior, use_calibrator=False)

    stage2_optimizer = torch.optim.AdamW(
        _set_stage(model, stage=2),
        lr=calibration_lr,
        weight_decay=calibration_weight_decay,
        betas=(0.9, 0.999),
        eps=1e-8,
    )
    best_stage2_state = copy.deepcopy(model.state_dict())
    best_stage2_score = float("inf")

    for _ in range(stage2_epochs):
        model.eval()
        model.calibrator.train()
        output = model(
            train.features,
            train.human_labels,
            train.ai_probs,
            posterior,
            use_calibrator=True,
        )
        logits = output["logits"]
        assert isinstance(logits, torch.Tensor)
        loss = F.cross_entropy(logits, train.labels)
        stage2_optimizer.zero_grad()
        loss.backward()
        stage2_optimizer.step()

        val_metrics = evaluate(model, val, posterior, use_calibrator=True)
        score = val_metrics["ece"] + selection_accuracy_weight * (
            1.0 - val_metrics["accuracy"]
        )
        if score < best_stage2_score:
            best_stage2_score = score
            best_stage2_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_stage2_state)
    calibrated_val = evaluate(model, val, posterior, use_calibrator=True)
    calibrated_test = evaluate(model, test, posterior, use_calibrator=True)
    return {
        "uncalibrated_validation": uncalibrated_val,
        "uncalibrated_test": uncalibrated_test,
        "validation": calibrated_val,
        "test": calibrated_test,
    }


def make_synthetic_split(
    num_samples: int,
    num_classes: int,
    feature_dim: int,
    seed: int,
    device: torch.device,
) -> SplitData:
    """Create a small in-memory split for pipeline verification only."""

    rng = np.random.default_rng(seed)
    labels = rng.integers(0, num_classes, size=num_samples, dtype=np.int64)
    human_labels = labels.copy()
    human_errors = rng.random(num_samples) > 0.72
    human_labels[human_errors] = rng.integers(
        0,
        num_classes,
        size=int(human_errors.sum()),
    )

    class_centers = rng.normal(size=(num_classes, feature_dim)).astype(np.float32)
    features = class_centers[labels] + 0.8 * rng.normal(
        size=(num_samples, feature_dim)
    ).astype(np.float32)
    ai_logits = rng.normal(size=(num_samples, num_classes)).astype(np.float32)
    ai_logits[np.arange(num_samples), labels] += 1.5
    ai_logits -= ai_logits.max(axis=1, keepdims=True)
    ai_probs = np.exp(ai_logits)
    ai_probs /= ai_probs.sum(axis=1, keepdims=True)

    return SplitData(
        features=torch.tensor(features, dtype=torch.float32, device=device),
        labels=torch.tensor(labels, dtype=torch.long, device=device),
        human_labels=torch.tensor(human_labels, dtype=torch.long, device=device),
        ai_probs=torch.tensor(ai_probs, dtype=torch.float32, device=device),
    )


def load_seed_data(
    args: argparse.Namespace,
    seed: int,
    device: torch.device,
) -> tuple[SplitData, SplitData, SplitData]:
    if args.smoke_test:
        train = make_synthetic_split(96, 5, 16, seed, device)
        val = make_synthetic_split(48, 5, 16, seed + 1, device)
        test = make_synthetic_split(48, 5, 16, seed + 2, device)
        return train, val, test

    data_dir = Path(args.data_dir)
    train = load_split(data_dir / args.train_template.format(seed=seed), device)
    val = load_split(data_dir / args.val_template.format(seed=seed), device)
    test = load_split(data_dir / args.test_template.format(seed=seed), device)
    validate_splits(train, val, test)
    return train, val, test


def summarize_runs(runs: list[dict[str, Any]], split: str) -> dict[str, Any]:
    metric_names = ["accuracy", "ece", "nll", "brier"]
    result: dict[str, Any] = {}
    for metric in metric_names:
        values = np.asarray(
            [run[split][metric] for run in runs],
            dtype=np.float64,
        )
        result[metric] = {
            "mean": float(values.mean()),
            "std": float(values.std()),
        }
    return result


def run(args: argparse.Namespace) -> dict[str, Any]:
    device = resolve_device(args.device)
    seeds = [1] if args.smoke_test else list(args.seeds)
    t_lengths = [0.5] if args.smoke_test else list(args.t_lengths)
    stage1_epochs = 2 if args.smoke_test else args.stage1_epochs
    stage2_epochs = 2 if args.smoke_test else args.stage2_epochs

    records: dict[str, list[dict[str, Any]]] = {
        f"{value:.1f}": [] for value in t_lengths
    }

    print(f"Device: {device}")
    print(f"Seeds: {seeds}")
    print(f"Temperature-length candidates: {t_lengths}")

    for seed in seeds:
        train, val, test = load_seed_data(args, seed, device)
        posterior = build_human_posterior(
            labels=train.labels,
            human_labels=train.human_labels,
            num_classes=train.num_classes,
            target_accuracy=args.prior_accuracy,
            strength=args.prior_strength,
        )

        for t_length in t_lengths:
            set_seed(seed)
            model = CalibHAI(
                feature_dim=train.feature_dim,
                num_classes=train.num_classes,
                fusion_hidden_dim=args.fusion_hidden_dim,
                fusion_dropout=args.fusion_dropout,
                calibration_hidden_dim=args.calibration_hidden_dim,
                calibration_dropout=args.calibration_dropout,
                t_min=args.t_min,
                t_length=t_length,
            ).to(device)

            result = train_one_configuration(
                model=model,
                train=train,
                val=val,
                test=test,
                posterior=posterior,
                stage1_epochs=stage1_epochs,
                stage2_epochs=stage2_epochs,
                fusion_lr=args.fusion_lr,
                fusion_weight_decay=args.fusion_weight_decay,
                calibration_lr=args.calibration_lr,
                calibration_weight_decay=args.calibration_weight_decay,
                selection_accuracy_weight=args.selection_accuracy_weight,
            )
            result["seed"] = seed
            records[f"{t_length:.1f}"].append(result)
            print(
                f"seed={seed} t_length={t_length:.1f} "
                f"val_acc={100.0 * result['validation']['accuracy']:.2f} "
                f"val_ece={100.0 * result['validation']['ece']:.2f} "
                f"test_acc={100.0 * result['test']['accuracy']:.2f} "
                f"test_ece={100.0 * result['test']['ece']:.2f}"
            )

    summaries: dict[str, Any] = {}
    for key, configuration_runs in records.items():
        summaries[key] = {
            "validation": summarize_runs(configuration_runs, "validation"),
            "test": summarize_runs(configuration_runs, "test"),
            "runs": configuration_runs,
        }

    selected_key = min(
        summaries,
        key=lambda key: summaries[key]["validation"]["ece"]["mean"],
    )
    selected = summaries[selected_key]
    print(f"Selected t_length: {selected_key}")
    print(
        "Selected test metrics: "
        f"accuracy={100.0 * selected['test']['accuracy']['mean']:.2f} "
        f"+/- {100.0 * selected['test']['accuracy']['std']:.2f}, "
        f"ECE={100.0 * selected['test']['ece']['mean']:.2f} "
        f"+/- {100.0 * selected['test']['ece']['std']:.2f}, "
        f"NLL={selected['test']['nll']['mean']:.4f}, "
        f"Brier={selected['test']['brier']['mean']:.4f}"
    )

    return {
        "code": "CalibHAI anonymous reproducibility supplement",
        "data_included": False,
        "device": str(device),
        "seeds": seeds,
        "configuration": {
            "prior_accuracy": args.prior_accuracy,
            "prior_strength": args.prior_strength,
            "fusion_hidden_dim": args.fusion_hidden_dim,
            "fusion_dropout": args.fusion_dropout,
            "calibration_hidden_dim": args.calibration_hidden_dim,
            "calibration_dropout": args.calibration_dropout,
            "t_min": args.t_min,
            "t_lengths": t_lengths,
            "stage1_epochs": stage1_epochs,
            "stage2_epochs": stage2_epochs,
            "fusion_lr": args.fusion_lr,
            "fusion_weight_decay": args.fusion_weight_decay,
            "calibration_lr": args.calibration_lr,
            "calibration_weight_decay": args.calibration_weight_decay,
            "selection_accuracy_weight": args.selection_accuracy_weight,
        },
        "selected_t_length": float(selected_key),
        "selected_summary": {
            "validation": selected["validation"],
            "test": selected["test"],
        },
        "all_results": summaries,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train and evaluate CalibHAI from precomputed JSON splits."
    )
    parser.add_argument("--data-dir", default="data")
    parser.add_argument(
        "--train-template",
        default="train_cifar100_data_seed{seed}.json",
    )
    parser.add_argument(
        "--val-template",
        default="val_cifar100_data_seed{seed}.json",
    )
    parser.add_argument(
        "--test-template",
        default="test_cifar100_data_seed{seed}.json",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", default="calibhai_results.json")
    parser.add_argument("--smoke-test", action="store_true")

    parser.add_argument("--prior-accuracy", type=float, default=0.75)
    parser.add_argument("--prior-strength", type=float, default=1.0)
    parser.add_argument("--fusion-hidden-dim", type=int, default=64)
    parser.add_argument("--fusion-dropout", type=float, default=0.3)
    parser.add_argument("--calibration-hidden-dim", type=int, default=64)
    parser.add_argument("--calibration-dropout", type=float, default=0.0)
    parser.add_argument("--t-min", type=float, default=1.0)
    parser.add_argument(
        "--t-lengths",
        nargs="+",
        type=float,
        default=DEFAULT_T_LENGTHS,
    )
    parser.add_argument("--stage1-epochs", type=int, default=300)
    parser.add_argument("--stage2-epochs", type=int, default=20)
    parser.add_argument("--fusion-lr", type=float, default=1e-3)
    parser.add_argument("--fusion-weight-decay", type=float, default=1e-4)
    parser.add_argument("--calibration-lr", type=float, default=3e-4)
    parser.add_argument("--calibration-weight-decay", type=float, default=1e-5)
    parser.add_argument("--selection-accuracy-weight", type=float, default=0.1)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.stage1_epochs < 1 or args.stage2_epochs < 1:
        raise ValueError("Both training stages require at least one epoch.")
    if not args.t_lengths:
        raise ValueError("At least one temperature-length candidate is required.")

    result = run(args)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
    print(f"Saved results to {output_path}")


if __name__ == "__main__":
    main()
