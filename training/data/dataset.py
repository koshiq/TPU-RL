"""
Dataset management for diagnostic VLM training.
"""

import json
from pathlib import Path
from typing import List, Dict, Optional
from PIL import Image
import torch
from torch.utils.data import Dataset


class DiagnosticDataset(Dataset):
    """
    Dataset for diagnostic VLM training with GRPO.

    Expected data format:
    [
        {
            "image_path": "path/to/image.jpg",
            "prompt": "What is the diagnosis?",
            "ground_truth": "correct diagnostic answer",
            "metadata": {"source": "...", "id": "..."}  # optional
        },
        ...
    ]
    """

    def __init__(
        self,
        data_path: str,
        image_root: Optional[str] = None,
        transform=None,
    ):
        """
        Initialize dataset.

        Args:
            data_path: Path to JSON file containing dataset
            image_root: Root directory for image paths (if relative paths used)
            transform: Optional image transforms
        """
        self.data_path = Path(data_path)
        self.image_root = Path(image_root) if image_root else None
        self.transform = transform

        # Load data
        with open(self.data_path, 'r') as f:
            self.data = json.load(f)

        print(f"Loaded {len(self.data)} samples from {data_path}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        """
        Get a single sample.

        Returns:
            Dict with keys: image, prompt, ground_truth, metadata
        """
        item = self.data[idx]

        # Load image
        image_path = item["image_path"]
        if self.image_root:
            image_path = self.image_root / image_path

        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return {
            "image": image,
            "prompt": item["prompt"],
            "ground_truth": item["ground_truth"],
            "metadata": item.get("metadata", {}),
        }

    def save(self, save_path: str):
        """Save dataset to JSON file."""
        with open(save_path, 'w') as f:
            json.dump(self.data, f, indent=2)


class DatasetBuilder:
    """
    Helper class to build diagnostic datasets.
    """

    def __init__(self):
        self.samples = []

    def add_sample(
        self,
        image_path: str,
        prompt: str,
        ground_truth: str,
        metadata: Optional[Dict] = None,
    ):
        """Add a single sample to the dataset."""
        self.samples.append({
            "image_path": image_path,
            "prompt": prompt,
            "ground_truth": ground_truth,
            "metadata": metadata or {},
        })

    def add_samples_from_directory(
        self,
        image_dir: str,
        labels_dict: Dict[str, str],
        prompt_template: str = "What is the diagnosis for this image?",
    ):
        """
        Add samples from a directory with a labels dictionary.

        Args:
            image_dir: Directory containing images
            labels_dict: Dict mapping image filename to ground truth label
            prompt_template: Template for generating prompts
        """
        image_dir = Path(image_dir)

        for img_file, label in labels_dict.items():
            img_path = image_dir / img_file

            if img_path.exists():
                self.add_sample(
                    image_path=str(img_path),
                    prompt=prompt_template,
                    ground_truth=label,
                    metadata={"filename": img_file}
                )

    def build(self) -> List[Dict]:
        """Return the list of samples."""
        return self.samples

    def save(self, save_path: str):
        """Save dataset to JSON file."""
        with open(save_path, 'w') as f:
            json.dump(self.samples, f, indent=2)
        print(f"Saved {len(self.samples)} samples to {save_path}")


def create_train_val_split(
    dataset: List[Dict],
    val_ratio: float = 0.2,
    shuffle: bool = True,
    random_seed: int = 42,
) -> tuple[List[Dict], List[Dict]]:
    """
    Split dataset into train and validation sets.

    Args:
        dataset: List of samples
        val_ratio: Fraction for validation set
        shuffle: Whether to shuffle before splitting
        random_seed: Random seed for reproducibility

    Returns:
        (train_dataset, val_dataset)
    """
    import random

    if shuffle:
        random.seed(random_seed)
        dataset = dataset.copy()
        random.shuffle(dataset)

    split_idx = int(len(dataset) * (1 - val_ratio))
    train_data = dataset[:split_idx]
    val_data = dataset[split_idx:]

    print(f"Split: {len(train_data)} train, {len(val_data)} val")

    return train_data, val_data


# Example dataset creation

def create_example_medical_dataset():
    """
    Example: Create a simple medical diagnostic dataset.
    This is a template - replace with your actual data.
    """
    builder = DatasetBuilder()

    # Example samples (replace with real data)
    examples = [
        {
            "image_path": "data/images/xray_001.jpg",
            "prompt": "Analyze this chest X-ray and provide a diagnosis.",
            "ground_truth": "Normal - no abnormalities detected",
        },
        {
            "image_path": "data/images/xray_002.jpg",
            "prompt": "Analyze this chest X-ray and provide a diagnosis.",
            "ground_truth": "Pneumonia - infiltrates in right lower lobe",
        },
        {
            "image_path": "data/images/xray_003.jpg",
            "prompt": "Analyze this chest X-ray and provide a diagnosis.",
            "ground_truth": "Cardiomegaly - enlarged cardiac silhouette",
        },
    ]

    for ex in examples:
        builder.add_sample(**ex)

    return builder.build()


def create_example_technical_dataset():
    """
    Example: Create a technical diagnostic dataset (e.g., PCB inspection).
    """
    builder = DatasetBuilder()

    examples = [
        {
            "image_path": "data/pcb/board_001.jpg",
            "prompt": "Inspect this PCB and identify any defects.",
            "ground_truth": "Pass - no defects detected",
        },
        {
            "image_path": "data/pcb/board_002.jpg",
            "prompt": "Inspect this PCB and identify any defects.",
            "ground_truth": "Fail - solder bridge detected on U3",
        },
    ]

    for ex in examples:
        builder.add_sample(**ex)

    return builder.build()


if __name__ == "__main__":
    # Example usage
    print("Creating example dataset...")

    builder = DatasetBuilder()
    builder.add_sample(
        image_path="example.jpg",
        prompt="What is the diagnosis?",
        ground_truth="Normal",
    )

    dataset = builder.build()
    print(f"Created dataset with {len(dataset)} samples")

    # Save
    # builder.save("dataset.json")
