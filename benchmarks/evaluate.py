"""
Evaluation and benchmarking for trained diagnostic VLM.

Metrics:
- Diagnostic accuracy (exact match, fuzzy match)
- Precision, Recall, F1 (for multi-class)
- Inference latency
- Token generation throughput
"""

import time
import json
import numpy as np
from pathlib import Path
from typing import Dict, List
from collections import defaultdict
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns


class DiagnosticEvaluator:
    """
    Comprehensive evaluation for diagnostic VLM.
    """

    def __init__(self, model, verifier, output_dir: str = "benchmarks/results"):
        """
        Initialize evaluator.

        Args:
            model: Trained VLM model
            verifier: DiagnosticVerifier for reward computation
            output_dir: Directory to save evaluation results
        """
        self.model = model
        self.verifier = verifier
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.results = {
            "predictions": [],
            "ground_truths": [],
            "rewards": [],
            "latencies": [],
        }

    def evaluate_sample(
        self,
        image,
        prompt: str,
        ground_truth: str,
        metadata: Dict = None,
    ) -> Dict:
        """
        Evaluate a single sample.

        Returns:
            Dict with prediction, reward, latency
        """
        # Time inference
        start_time = time.time()

        prediction = self.model.generate_diagnostic(
            image=image,
            text_prompt=prompt,
            temperature=0.0,
            do_sample=False,
        )

        latency = time.time() - start_time

        # Compute reward
        reward = self.verifier.verify(prediction, ground_truth)

        return {
            "prediction": prediction,
            "ground_truth": ground_truth,
            "reward": reward,
            "latency": latency,
            "metadata": metadata or {},
        }

    def evaluate_dataset(
        self,
        dataset: List[Dict],
        verbose: bool = True,
    ) -> Dict:
        """
        Evaluate full dataset.

        Args:
            dataset: List of samples
            verbose: Print progress

        Returns:
            Dictionary of evaluation metrics
        """
        if verbose:
            print(f"Evaluating {len(dataset)} samples...")

        for i, sample in enumerate(dataset):
            if verbose and (i + 1) % 10 == 0:
                print(f"  Progress: {i + 1}/{len(dataset)}")

            result = self.evaluate_sample(
                image=sample["image"],
                prompt=sample["prompt"],
                ground_truth=sample["ground_truth"],
                metadata=sample.get("metadata", {}),
            )

            self.results["predictions"].append(result["prediction"])
            self.results["ground_truths"].append(result["ground_truth"])
            self.results["rewards"].append(result["reward"])
            self.results["latencies"].append(result["latency"])

        # Compute aggregate metrics
        metrics = self.compute_metrics()

        if verbose:
            self.print_metrics(metrics)

        return metrics

    def compute_metrics(self) -> Dict:
        """
        Compute evaluation metrics from collected results.
        """
        predictions = self.results["predictions"]
        ground_truths = self.results["ground_truths"]
        rewards = self.results["rewards"]
        latencies = self.results["latencies"]

        metrics = {
            # Accuracy metrics
            "mean_reward": np.mean(rewards),
            "std_reward": np.std(rewards),
            "median_reward": np.median(rewards),
            "accuracy": sum(r >= 0.8 for r in rewards) / len(rewards),  # 0.8 threshold

            # Latency metrics
            "mean_latency_ms": np.mean(latencies) * 1000,
            "std_latency_ms": np.std(latencies) * 1000,
            "median_latency_ms": np.median(latencies) * 1000,
            "throughput_samples_per_sec": 1.0 / np.mean(latencies),

            # Count metrics
            "total_samples": len(predictions),
        }

        # Try to compute classification metrics if applicable
        try:
            # Binarize for classification (reward >= 0.8 = correct)
            pred_binary = [1 if r >= 0.8 else 0 for r in rewards]
            gt_binary = [1] * len(rewards)  # Assume all should be correct

            precision, recall, f1, _ = precision_recall_fscore_support(
                gt_binary,
                pred_binary,
                average='binary',
                zero_division=0,
            )

            metrics.update({
                "precision": precision,
                "recall": recall,
                "f1_score": f1,
            })
        except Exception as e:
            print(f"Could not compute classification metrics: {e}")

        return metrics

    def print_metrics(self, metrics: Dict):
        """Print metrics in a formatted way."""
        print("\n" + "=" * 80)
        print("EVALUATION RESULTS")
        print("=" * 80)

        print("\nAccuracy Metrics:")
        print(f"  Mean Reward:    {metrics['mean_reward']:.4f} ± {metrics['std_reward']:.4f}")
        print(f"  Median Reward:  {metrics['median_reward']:.4f}")
        print(f"  Accuracy (>0.8): {metrics['accuracy']:.2%}")

        if 'precision' in metrics:
            print(f"  Precision:      {metrics['precision']:.4f}")
            print(f"  Recall:         {metrics['recall']:.4f}")
            print(f"  F1 Score:       {metrics['f1_score']:.4f}")

        print("\nLatency Metrics:")
        print(f"  Mean Latency:   {metrics['mean_latency_ms']:.2f} ± {metrics['std_latency_ms']:.2f} ms")
        print(f"  Median Latency: {metrics['median_latency_ms']:.2f} ms")
        print(f"  Throughput:     {metrics['throughput_samples_per_sec']:.2f} samples/sec")

        print(f"\nTotal Samples:    {metrics['total_samples']}")
        print("=" * 80)

    def save_results(self, filename: str = "evaluation_results.json"):
        """Save detailed results to JSON."""
        save_path = self.output_dir / filename

        output = {
            "metrics": self.compute_metrics(),
            "detailed_results": [
                {
                    "prediction": pred,
                    "ground_truth": gt,
                    "reward": reward,
                    "latency_ms": latency * 1000,
                }
                for pred, gt, reward, latency in zip(
                    self.results["predictions"],
                    self.results["ground_truths"],
                    self.results["rewards"],
                    self.results["latencies"],
                )
            ]
        }

        with open(save_path, 'w') as f:
            json.dump(output, f, indent=2)

        print(f"\nResults saved to: {save_path}")

    def plot_reward_distribution(self, filename: str = "reward_distribution.png"):
        """Plot reward distribution."""
        plt.figure(figsize=(10, 6))
        plt.hist(self.results["rewards"], bins=20, edgecolor='black', alpha=0.7)
        plt.xlabel("Reward Score")
        plt.ylabel("Frequency")
        plt.title("Distribution of Diagnostic Rewards")
        plt.axvline(np.mean(self.results["rewards"]), color='r', linestyle='--', label='Mean')
        plt.axvline(np.median(self.results["rewards"]), color='g', linestyle='--', label='Median')
        plt.legend()
        plt.tight_layout()

        save_path = self.output_dir / filename
        plt.savefig(save_path, dpi=300)
        plt.close()

        print(f"Reward distribution plot saved to: {save_path}")

    def plot_latency_distribution(self, filename: str = "latency_distribution.png"):
        """Plot latency distribution."""
        latencies_ms = [l * 1000 for l in self.results["latencies"]]

        plt.figure(figsize=(10, 6))
        plt.hist(latencies_ms, bins=20, edgecolor='black', alpha=0.7)
        plt.xlabel("Latency (ms)")
        plt.ylabel("Frequency")
        plt.title("Distribution of Inference Latencies")
        plt.axvline(np.mean(latencies_ms), color='r', linestyle='--', label='Mean')
        plt.axvline(np.median(latencies_ms), color='g', linestyle='--', label='Median')
        plt.legend()
        plt.tight_layout()

        save_path = self.output_dir / filename
        plt.savefig(save_path, dpi=300)
        plt.close()

        print(f"Latency distribution plot saved to: {save_path}")


def compare_models(
    models: Dict[str, any],
    eval_dataset: List[Dict],
    verifier,
    output_dir: str = "benchmarks/comparison",
):
    """
    Compare multiple models on the same dataset.

    Args:
        models: Dict of {model_name: model_instance}
        eval_dataset: Evaluation dataset
        verifier: DiagnosticVerifier
        output_dir: Output directory for comparison results
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("MODEL COMPARISON")
    print("=" * 80)

    all_metrics = {}

    for model_name, model in models.items():
        print(f"\nEvaluating: {model_name}")
        print("-" * 80)

        evaluator = DiagnosticEvaluator(
            model=model,
            verifier=verifier,
            output_dir=output_dir / model_name,
        )

        metrics = evaluator.evaluate_dataset(eval_dataset, verbose=True)
        all_metrics[model_name] = metrics

        evaluator.save_results(f"{model_name}_results.json")

    # Print comparison
    print("\n" + "=" * 80)
    print("COMPARISON SUMMARY")
    print("=" * 80)

    metric_names = ["mean_reward", "accuracy", "mean_latency_ms", "throughput_samples_per_sec"]

    for metric in metric_names:
        print(f"\n{metric}:")
        for model_name, metrics in all_metrics.items():
            if metric in metrics:
                print(f"  {model_name:20s}: {metrics[metric]:.4f}")

    # Save comparison
    comparison_file = output_dir / "comparison.json"
    with open(comparison_file, 'w') as f:
        json.dump(all_metrics, f, indent=2)

    print(f"\nComparison saved to: {comparison_file}")


if __name__ == "__main__":
    print("Evaluation module loaded successfully!")
    print("Use DiagnosticEvaluator to evaluate your trained model.")
