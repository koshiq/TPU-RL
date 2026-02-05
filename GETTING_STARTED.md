# Getting Started with TPU-RL

This guide will help you get started with training a Vision Language Model using GRPO for diagnostic tasks.

## Prerequisites

1. **Python 3.10+** installed
2. **CUDA-capable GPU** (recommended for training)
3. **At least 16GB RAM** (32GB+ recommended)
4. **HuggingFace account** for model access

## Installation

### 1. Set up Python environment

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Authenticate with HuggingFace

```bash
# Install huggingface-cli
pip install huggingface-hub

# Login to HuggingFace
huggingface-cli login
```

You'll need to accept the model license for LFM2.5-VL on the [HuggingFace model page](https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B).

## Preparing Your Dataset

### Dataset Format

Your dataset should be a JSON file with the following structure:

```json
[
  {
    "image_path": "path/to/image1.jpg",
    "prompt": "Analyze this image and provide a diagnosis.",
    "ground_truth": "normal",
    "metadata": {
      "id": "001",
      "source": "dataset_name"
    }
  },
  {
    "image_path": "path/to/image2.jpg",
    "prompt": "What condition is present in this image?",
    "ground_truth": "abnormal - lesion detected",
    "metadata": {
      "id": "002",
      "source": "dataset_name"
    }
  }
]
```

### Creating Your Dataset

Use the `DatasetBuilder` class to create your dataset programmatically:

```python
from training.data.dataset import DatasetBuilder

# Create builder
builder = DatasetBuilder()

# Add samples
builder.add_sample(
    image_path="data/images/sample1.jpg",
    prompt="What is the diagnosis?",
    ground_truth="pneumonia",
    metadata={"id": "001"}
)

# Save to JSON
builder.save("data/dataset.json")
```

### Example Dataset Domains

Choose a domain that matches your needs:

1. **Medical Imaging**: X-rays, CT scans, MRI, pathology slides
   - Prompt: "Analyze this X-ray and identify any abnormalities."
   - Ground truth: Specific diagnosis or "normal"

2. **Technical Inspection**: PCB defects, manufacturing QA, equipment diagnostics
   - Prompt: "Inspect this PCB for defects."
   - Ground truth: "Pass" or specific defect description

3. **Quality Control**: Product inspection, food safety, material defects
   - Prompt: "Assess the quality of this product."
   - Ground truth: Quality rating or defect type

4. **Scientific Analysis**: Microscopy, astronomical images, geological samples
   - Prompt: "Identify the specimen in this microscopy image."
   - Ground truth: Specimen type or classification

## Quick Test

Run the quickstart example to verify your setup:

```bash
python examples/quickstart.py
```

**Note**: The quickstart uses placeholder data. You'll need to replace it with your actual dataset.

## Training Your Model

### 1. Configure Training

Edit [configs/train_config.yaml](configs/train_config.yaml):

```yaml
model:
  name: "LiquidAI/LFM2.5-VL-1.6B"
  device: "cuda"
  load_in_8bit: true  # Enable for lower memory usage

data:
  dataset_path: "data/your_dataset.json"
  val_ratio: 0.2

training:
  learning_rate: 1.0e-5
  batch_size: 4
  group_size: 4  # Number of rollouts per sample
  num_epochs: 10
  temperature: 0.7
```

### 2. Choose Reward Strategy

The reward function verifies if the model's diagnostic is correct. Choose a strategy in the config:

- **`exact_match`**: Exact string match (strictest)
- **`contains`**: Ground truth must be in response
- **`fuzzy`**: Fuzzy string matching (recommended for flexibility)
- **`keywords`**: Check for specific keywords
- **`multi_class`**: Multi-class classification tasks

Example for fuzzy matching:

```yaml
reward:
  strategy: "fuzzy"
  partial_credit: true
  scale: 1.0
```

### 3. Start Training

```bash
python train.py --config configs/train_config.yaml
```

Training will:
1. Load the LFM2.5-VL model
2. Generate multiple responses per sample (rollouts)
3. Compute rewards based on diagnostic correctness
4. Update the model to increase probability of correct diagnostics
5. Save checkpoints periodically

### 4. Monitor Training

Track training progress:

- **Console output**: Loss, reward, KL divergence per epoch
- **WandB** (optional): Enable in config for web-based tracking

```yaml
logging:
  use_wandb: true
  project_name: "tpu-rl-diagnostic"
```

## Understanding GRPO

**GRPO (Group Relative Policy Optimization)** works by:

1. **Generating multiple responses** (rollouts) for each input
2. **Computing rewards** by verifying diagnostic correctness
3. **Comparing within groups** to compute relative advantages
4. **Updating the policy** to favor high-reward responses

Key parameters:

- `group_size`: Number of rollouts per sample (4-8 recommended)
- `temperature`: Sampling randomness (0.7-1.0 for diversity)
- `kl_penalty`: Prevents model from diverging too much (0.1-0.3)

## Evaluation

After training, evaluate your model:

```python
from model.lfm_vlm import LFMDiagnosticVLM

# Load trained model
model = LFMDiagnosticVLM()
model.load("checkpoints/final_model")

# Test on a sample
response = model.generate_diagnostic(
    image="test_image.jpg",
    text_prompt="What is the diagnosis?",
    temperature=0.0,  # Greedy decoding
    do_sample=False,
)

print(f"Diagnosis: {response}")
```

## Next Steps

1. **Quantization**: Convert model to INT8 for TPU deployment
   - See `quantization/` directory (coming soon)

2. **Hardware Acceleration**: Deploy on custom TPU
   - See `hardware/` directory for RTL design

3. **Benchmarking**: Compare against baseline systems
   - See `benchmarks/` directory

## Troubleshooting

### Out of Memory (OOM)

- Enable `load_in_8bit: true` in config
- Reduce `batch_size` (try 2 or 1)
- Reduce `group_size` (try 2)

### Model not improving

- Check reward function is working correctly
- Increase `num_epochs`
- Adjust `learning_rate` (try 5e-6 or 2e-5)
- Verify dataset quality (consistent labeling)

### Slow training

- Enable mixed precision: `torch.cuda.amp`
- Use smaller model variant (if available)
- Reduce `group_size`

## Support

- **Issues**: [GitHub Issues](https://github.com/yourusername/TPU-RL/issues)
- **Documentation**: See [README.md](README.md)
- **Examples**: Check `examples/` directory

## Citation

If you use this codebase, please cite:

```bibtex
@software{tpu_rl_2026,
  title={TPU-RL: Hardware-Accelerated Vision Language Model Training},
  author={Your Name},
  year={2026},
  url={https://github.com/yourusername/TPU-RL}
}
```
