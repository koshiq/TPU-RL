"""
Quickstart example for GRPO training of diagnostic VLM.

This example demonstrates:
1. Creating a simple diagnostic dataset
2. Setting up the model and reward function
3. Running GRPO training
4. Evaluating the trained model
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from model.lfm_vlm import LFMDiagnosticVLM
from training.grpo.grpo_trainer import GRPOTrainer, GRPOConfig
from training.rewards.diagnostic_verifier import DiagnosticVerifier, create_reward_function
from training.data.dataset import DatasetBuilder, create_train_val_split


def create_demo_dataset():
    """
    Create a small demo dataset for testing.
    Replace with your actual dataset loading code.
    """
    builder = DatasetBuilder()

    # Example diagnostic tasks (replace with real data)
    # These are placeholder examples - you'll need actual images and diagnostics

    demo_samples = [
        {
            "image_path": "data/examples/sample_1.jpg",
            "prompt": "Analyze this image and provide a diagnosis. What condition is present?",
            "ground_truth": "normal",
            "metadata": {"id": "001", "difficulty": "easy"}
        },
        {
            "image_path": "data/examples/sample_2.jpg",
            "prompt": "Analyze this image and provide a diagnosis. What condition is present?",
            "ground_truth": "abnormal - lesion detected",
            "metadata": {"id": "002", "difficulty": "medium"}
        },
        {
            "image_path": "data/examples/sample_3.jpg",
            "prompt": "Analyze this image and provide a diagnosis. What condition is present?",
            "ground_truth": "critical - immediate attention required",
            "metadata": {"id": "003", "difficulty": "hard"}
        },
        # Add more samples...
    ]

    for sample in demo_samples:
        builder.add_sample(**sample)

    return builder.build()


def main():
    print("=" * 80)
    print("Quickstart: GRPO Training for Diagnostic VLM")
    print("=" * 80)

    # Step 1: Load model
    print("\n[Step 1] Loading LFM2.5-VL model...")
    print("(This may take a few minutes on first run)")

    model = LFMDiagnosticVLM(
        model_name="LiquidAI/LFM2.5-VL-1.6B",
        device="cuda",  # Change to "cpu" if no GPU
        load_in_8bit=True,  # Enable for faster loading / less memory
    )

    print("Model loaded successfully!")

    # Step 2: Create dataset
    print("\n[Step 2] Creating demo dataset...")

    # Create a demo dataset
    full_dataset = create_demo_dataset()

    # Split into train/val
    train_dataset, val_dataset = create_train_val_split(
        full_dataset,
        val_ratio=0.2,
        shuffle=True,
    )

    print(f"Dataset created: {len(train_dataset)} train, {len(val_dataset)} val")

    # Step 3: Setup reward function
    print("\n[Step 3] Setting up reward verification...")

    # Create verifier (using fuzzy matching for flexible evaluation)
    verifier = DiagnosticVerifier(
        verification_strategy="fuzzy",
        partial_credit=True,
    )

    # Create reward function
    reward_fn = create_reward_function(
        verifier=verifier,
        reward_scale=1.0,
    )

    print("Reward function created!")

    # Test reward function
    test_response = "The diagnosis is normal with no abnormalities detected"
    test_ground_truth = "normal"
    test_reward = reward_fn(None, None, test_response, test_ground_truth)
    print(f"Test reward: {test_reward:.3f} (for response: '{test_response[:50]}...')")

    # Step 4: Setup GRPO trainer
    print("\n[Step 4] Initializing GRPO trainer...")

    grpo_config = GRPOConfig(
        learning_rate=1e-5,
        batch_size=2,  # Small batch for demo
        group_size=4,  # 4 rollouts per sample
        num_epochs=1,  # Just 1 epoch for demo
        temperature=0.7,
        kl_penalty=0.1,
    )

    trainer = GRPOTrainer(
        model=model,
        reward_function=reward_fn,
        config=grpo_config,
    )

    print("Trainer initialized!")

    # Step 5: Train
    print("\n[Step 5] Starting training...")
    print("=" * 80)
    print("\nNote: This is a demo with limited data. Real training requires:")
    print("  - Large dataset with diverse diagnostic examples")
    print("  - Multiple epochs (10-50)")
    print("  - Proper evaluation metrics")
    print("  - Hyperparameter tuning")
    print("=" * 80)
    print()

    trainer.train(
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
    )

    # Step 6: Evaluate
    print("\n" + "=" * 80)
    print("Training complete! Evaluating model...")

    eval_stats = trainer.evaluate(val_dataset)
    print(f"\nFinal evaluation reward: {eval_stats['reward']:.4f}")

    # Step 7: Test inference
    print("\n[Step 6] Testing inference on a sample...")

    if len(val_dataset) > 0:
        test_sample = val_dataset[0]
        response = model.generate_diagnostic(
            image=test_sample["image"],
            text_prompt=test_sample["prompt"],
            temperature=0.0,  # Greedy decoding
            do_sample=False,
        )

        print(f"\nPrompt: {test_sample['prompt']}")
        print(f"Ground truth: {test_sample['ground_truth']}")
        print(f"Model response: {response}")

        reward = reward_fn(
            test_sample["image"],
            test_sample["prompt"],
            response,
            test_sample["ground_truth"]
        )
        print(f"Reward: {reward:.3f}")

    print("\n" + "=" * 80)
    print("Quickstart complete!")
    print("=" * 80)
    print("\nNext steps:")
    print("  1. Prepare your diagnostic dataset (see training/data/dataset.py)")
    print("  2. Configure training parameters (see configs/train_config.yaml)")
    print("  3. Run full training: python train.py --config configs/train_config.yaml")
    print("  4. Evaluate and quantize for TPU deployment")


if __name__ == "__main__":
    main()
