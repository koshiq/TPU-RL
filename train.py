"""
Main training script for GRPO-based VLM diagnostic training.

Usage:
    python train.py --config configs/train_config.yaml
"""

import argparse
import yaml
import torch
from pathlib import Path

from model.lfm_vlm import LFMDiagnosticVLM
from training.grpo.grpo_trainer import GRPOTrainer, GRPOConfig
from training.rewards.diagnostic_verifier import DiagnosticVerifier, create_reward_function
from training.data.dataset import DiagnosticDataset, create_train_val_split


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def setup_model(config: dict):
    """Initialize the VLM model."""
    model_config = config.get("model", {})

    model = LFMDiagnosticVLM(
        model_name=model_config.get("name", "LiquidAI/LFM2.5-VL-1.6B"),
        device=model_config.get("device", "cuda"),
        load_in_8bit=model_config.get("load_in_8bit", False),
        load_in_4bit=model_config.get("load_in_4bit", False),
    )

    return model


def setup_reward_function(config: dict):
    """Create reward function from config."""
    reward_config = config.get("reward", {})

    verifier = DiagnosticVerifier(
        verification_strategy=reward_config.get("strategy", "fuzzy"),
        partial_credit=reward_config.get("partial_credit", True),
    )

    reward_fn = create_reward_function(
        verifier=verifier,
        reward_scale=reward_config.get("scale", 1.0),
        penalty_for_length=reward_config.get("penalty_for_length", False),
        max_length=reward_config.get("max_length", 256),
    )

    return reward_fn


def load_dataset(config: dict):
    """Load training and validation datasets."""
    data_config = config.get("data", {})

    # Load full dataset
    dataset_path = data_config.get("dataset_path", "data/dataset.json")

    with open(dataset_path, 'r') as f:
        import json
        full_dataset = json.load(f)

    # Split into train/val
    train_dataset, val_dataset = create_train_val_split(
        full_dataset,
        val_ratio=data_config.get("val_ratio", 0.2),
        shuffle=True,
        random_seed=data_config.get("random_seed", 42),
    )

    return train_dataset, val_dataset


def main(args):
    """Main training function."""
    # Load config
    config = load_config(args.config)

    print("=" * 80)
    print("GRPO Training for VLM Diagnostic Tasks")
    print("=" * 80)

    # Setup model
    print("\n[1/5] Loading model...")
    model = setup_model(config)

    # Setup reward function
    print("\n[2/5] Setting up reward function...")
    reward_fn = setup_reward_function(config)

    # Load datasets
    print("\n[3/5] Loading datasets...")
    train_dataset, val_dataset = load_dataset(config)

    # Setup GRPO trainer
    print("\n[4/5] Initializing GRPO trainer...")
    grpo_config = GRPOConfig(
        learning_rate=config.get("training", {}).get("learning_rate", 1e-5),
        batch_size=config.get("training", {}).get("batch_size", 4),
        group_size=config.get("training", {}).get("group_size", 4),
        num_epochs=config.get("training", {}).get("num_epochs", 3),
        max_grad_norm=config.get("training", {}).get("max_grad_norm", 1.0),
        temperature=config.get("training", {}).get("temperature", 0.7),
        kl_penalty=config.get("training", {}).get("kl_penalty", 0.1),
    )

    trainer = GRPOTrainer(
        model=model,
        reward_function=reward_fn,
        config=grpo_config,
    )

    # Train
    print("\n[5/5] Starting training...")
    print("=" * 80)

    trainer.train(
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
    )

    # Save model
    print("\n" + "=" * 80)
    print("Training complete!")

    save_path = config.get("training", {}).get("save_path", "checkpoints/final_model")
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    print(f"Saving model to {save_path}...")
    model.save(save_path)

    print("Done!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train VLM with GRPO")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/train_config.yaml",
        help="Path to training configuration file"
    )

    args = parser.parse_args()
    main(args)
