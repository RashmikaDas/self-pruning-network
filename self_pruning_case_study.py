from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable, List

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset


class PrunableLinear(nn.Module):
	# custom linear layer with extra gate scores

	def __init__(self, in_features: int, out_features: int):
		super().__init__()
		self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.01)
		self.bias = nn.Parameter(torch.zeros(out_features))

		# start a bit low so gates can shrink faster
		self.gate_scores = nn.Parameter(torch.randn(out_features, in_features) - 2.0)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		gates = torch.sigmoid(self.gate_scores)
		pruned_weights = self.weight * gates
		return F.linear(x, pruned_weights, self.bias)


class SelfPruningNet(nn.Module):
	# simple MLP model

	def __init__(self):
		super().__init__()
		self.fc1 = PrunableLinear(32 * 32 * 3, 512)
		self.fc2 = PrunableLinear(512, 256)
		self.fc3 = PrunableLinear(256, 10)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		x = x.view(x.size(0), -1)
		x = torch.relu(self.fc1(x))
		x = torch.relu(self.fc2(x))
		x = self.fc3(x)
		return x


def set_seed(seed: int) -> None:
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)
	if torch.cuda.is_available():
		torch.cuda.manual_seed_all(seed)


def build_loaders(
	data_root: str,
	batch_size: int,
	train_subset_size: int | None = None,
	test_subset_size: int | None = None,
) -> tuple[DataLoader, DataLoader]:
	transform = transforms.Compose(
		[
			transforms.ToTensor(),
			transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
		]
	)

	train_set = torchvision.datasets.CIFAR10(
		root=data_root, train=True, download=True, transform=transform
	)
	test_set = torchvision.datasets.CIFAR10(
		root=data_root, train=False, download=True, transform=transform
	)

	if train_subset_size is not None:
		train_subset_size = min(train_subset_size, len(train_set))
		train_set = Subset(train_set, list(range(train_subset_size)))
	if test_subset_size is not None:
		test_subset_size = min(test_subset_size, len(test_set))
		test_set = Subset(test_set, list(range(test_subset_size)))

	train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
	test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)
	return train_loader, test_loader


def iter_prunable_layers(model: nn.Module) -> Iterable[PrunableLinear]:
	for module in model.modules():
		if isinstance(module, PrunableLinear):
			yield module


def sparsity_loss(model: nn.Module) -> torch.Tensor:
	# add up all gate values to encourage sparsity
	penalties = []
	for layer in iter_prunable_layers(model):
		penalties.append(torch.sigmoid(layer.gate_scores).sum())
	if not penalties:
		return torch.tensor(0.0, device=next(model.parameters()).device)
	return torch.stack(penalties).sum()


def collect_gate_values(model: nn.Module) -> torch.Tensor:
	gates = [torch.sigmoid(layer.gate_scores).detach().flatten() for layer in iter_prunable_layers(model)]
	if not gates:
		return torch.tensor([])
	return torch.cat(gates)


def calculate_sparsity(model: nn.Module, threshold: float = 1e-2) -> float:
	gates = collect_gate_values(model)
	if gates.numel() == 0:
		return 0.0
	pruned = (gates < threshold).sum().item()
	return 100.0 * pruned / gates.numel()


@dataclass
class RunResult:
	lambda_value: float
	test_accuracy: float
	sparsity_percent: float


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
	model.eval()
	correct = 0
	total = 0
	with torch.no_grad():
		for images, labels in loader:
			images, labels = images.to(device), labels.to(device)
			logits = model(images)
			preds = logits.argmax(dim=1)
			total += labels.size(0)
			correct += (preds == labels).sum().item()
	if total == 0:
		return 0.0
	return 100.0 * correct / total


def train_for_lambda(
	lambda_value: float,
	train_loader: DataLoader,
	test_loader: DataLoader,
	device: torch.device,
	epochs: int,
	lr: float,
	threshold: float,
) -> tuple[RunResult, SelfPruningNet]:
	model = SelfPruningNet().to(device)
	optimizer = optim.Adam(model.parameters(), lr=lr)
	criterion = nn.CrossEntropyLoss()

	print(f"\n=== Training with lambda={lambda_value:g} ===")
	for epoch in range(1, epochs + 1):
		model.train()
		running_loss = 0.0
		for images, labels in train_loader:
			images, labels = images.to(device), labels.to(device)

			optimizer.zero_grad()
			logits = model(images)
			cls_loss = criterion(logits, labels)
			sp_loss = sparsity_loss(model)
			total_loss = cls_loss + lambda_value * sp_loss
			total_loss.backward()
			optimizer.step()

			running_loss += total_loss.item()

		print(f"Epoch {epoch:02d}/{epochs} - total loss: {running_loss:.4f}")

	test_accuracy = evaluate(model, test_loader, device)
	sparsity_percent = calculate_sparsity(model, threshold=threshold)
	print(
		f"Finished lambda={lambda_value:g} | "
		f"test_accuracy={test_accuracy:.2f}% | sparsity={sparsity_percent:.2f}%"
	)

	result = RunResult(
		lambda_value=lambda_value,
		test_accuracy=test_accuracy,
		sparsity_percent=sparsity_percent,
	)
	return result, model


def plot_gate_distribution(gates: torch.Tensor, out_path: Path, lambda_value: float) -> None:
	out_path.parent.mkdir(parents=True, exist_ok=True)
	plt.figure(figsize=(8, 5))
	plt.hist(gates.cpu().numpy(), bins=80, color="#1f77b4", alpha=0.85)
	plt.title(f"Gate Value Distribution (Best Model, lambda={lambda_value:g})")
	plt.xlabel("Gate value (sigmoid(gate_scores))")
	plt.ylabel("Count")
	plt.grid(alpha=0.25)
	plt.tight_layout()
	plt.savefig(out_path, dpi=160)
	plt.close()


def write_markdown_report(
	report_path: Path,
	results: List[RunResult],
	best_result: RunResult,
	plot_path: Path,
) -> None:
	rows = "\n".join(
		[
			f"| {r.lambda_value:g} | {r.test_accuracy:.2f} | {r.sparsity_percent:.2f} |"
			for r in results
		]
	)

	plot_ref = plot_path.name

	report = f"""# Self-Pruning Neural Network Report

## Why L1 Penalty on Sigmoid Gates Encourages Sparsity

Each connection weight is multiplied by a gate $g = \\sigma(s)$ where $s$ is a learnable gate score.
The sparsity term is:

$$
\\mathcal{{L}}_{{sparsity}} = \\sum_i g_i
$$

Because $g_i \\in (0,1)$ and the optimizer minimizes total loss
$\\mathcal{{L}} = \\mathcal{{L}}_{{cls}} + \\lambda \\mathcal{{L}}_{{sparsity}}$,
the regularizer pushes many gates toward 0 to reduce the penalty. A larger $\\lambda$ increases
this pressure, typically yielding higher sparsity but potentially reducing classification accuracy.

## Lambda Trade-off Results

| Lambda | Test Accuracy (%) | Sparsity Level (%) |
|---:|---:|---:|
{rows}

## Gate Distribution for Best Model

Best model selected by highest test accuracy: **lambda={best_result.lambda_value:g}**.

![Gate distribution]({plot_ref})
"""
	report_path.write_text(report, encoding="utf-8")


def parse_lambda_values(raw: str) -> List[float]:
	values = [float(token.strip()) for token in raw.split(",") if token.strip()]
	if len(values) < 3:
		raise ValueError("Please provide at least three lambda values.")
	return values


def main() -> None:
	parser = argparse.ArgumentParser(description="Self-pruning network case study on CIFAR-10")
	parser.add_argument("--data-root", type=str, default="./data")
	parser.add_argument("--output-dir", type=str, default="./artifacts")
	parser.add_argument("--epochs", type=int, default=3)
	parser.add_argument("--batch-size", type=int, default=64)
	parser.add_argument("--lr", type=float, default=1e-3)
	parser.add_argument("--threshold", type=float, default=1e-2)
	parser.add_argument("--lambdas", type=str, default="1e-6,1e-5,1e-4")
	parser.add_argument("--seed", type=int, default=42)
	parser.add_argument("--train-subset-size", type=int, default=None)
	parser.add_argument("--test-subset-size", type=int, default=None)
	args = parser.parse_args()

	set_seed(args.seed)
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	lambda_values = parse_lambda_values(args.lambdas)

	print(f"Using device: {device}")
	print(f"Lambda values: {lambda_values}")

	train_loader, test_loader = build_loaders(
		data_root=args.data_root,
		batch_size=args.batch_size,
		train_subset_size=args.train_subset_size,
		test_subset_size=args.test_subset_size,
	)

	results: List[RunResult] = []
	trained_models: dict[float, SelfPruningNet] = {}

	for lambda_value in lambda_values:
		result, model = train_for_lambda(
			lambda_value=lambda_value,
			train_loader=train_loader,
			test_loader=test_loader,
			device=device,
			epochs=args.epochs,
			lr=args.lr,
			threshold=args.threshold,
		)
		results.append(result)
		trained_models[lambda_value] = model

	best_result = max(results, key=lambda r: r.test_accuracy)
	best_model = trained_models[best_result.lambda_value]

	output_dir = Path(args.output_dir)
	output_dir.mkdir(parents=True, exist_ok=True)

	plot_path = output_dir / f"gate_distribution_lambda_{best_result.lambda_value:g}.png"
	best_gates = collect_gate_values(best_model)
	plot_gate_distribution(best_gates, plot_path, best_result.lambda_value)

	report_path = output_dir / "REPORT.md"
	write_markdown_report(report_path, results, best_result, plot_path)

	results_json_path = output_dir / "results.json"
	results_json_path.write_text(
		json.dumps([asdict(r) for r in results], indent=2), encoding="utf-8"
	)

	print("\n=== Summary ===")
	for row in results:
		print(
			f"lambda={row.lambda_value:g} | "
			f"acc={row.test_accuracy:.2f}% | "
			f"sparsity={row.sparsity_percent:.2f}%"
		)
	print(f"Report written to: {report_path}")
	print(f"Plot written to:   {plot_path}")
	print(f"Results written to:{results_json_path}")


if __name__ == "__main__":
	main()
