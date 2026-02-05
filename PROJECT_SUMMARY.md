# Project Summary: GRPO Training Pipeline for LFM2.5-VL

## What We've Built

A complete **reinforcement learning training pipeline** for fine-tuning the **LFM2.5-VL Vision Language Model** on diagnostic tasks using **GRPO (Group Relative Policy Optimization)** with verifiable rewards.

### Core Components

#### 1. **Model Integration** ([model/lfm_vlm.py](model/lfm_vlm.py))
- Wrapper for LiquidAI's LFM2.5-VL-1.6B model
- Supports both image + text input
- Inference with configurable sampling parameters
- Forward pass for training with log probability computation
- Checkpoint saving/loading

**Key Features:**
- 8-bit/4-bit quantization support for memory efficiency
- Flexible text processor for various prompt formats
- Easy integration with GRPO trainer

#### 2. **GRPO Training** ([training/grpo/grpo_trainer.py](training/grpo/grpo_trainer.py))
- Full GRPO implementation with group-relative advantages
- Multiple rollout generation per sample
- KL divergence penalty to prevent policy drift
- Reference model (frozen copy) for stable training
- Configurable hyperparameters

**How GRPO Works:**
1. For each (image, prompt) pair, generate N responses (rollouts)
2. Compute reward for each response using verifier
3. Calculate relative advantages within the group (normalize rewards)
4. Update policy to increase probability of high-reward responses
5. Apply KL penalty to keep policy close to reference

**Why GRPO?**
- Lower variance than vanilla policy gradient (REINFORCE)
- Better sample efficiency than PPO for generation tasks
- Natural fit for tasks with verifiable rewards

#### 3. **Reward Verification** ([training/rewards/diagnostic_verifier.py](training/rewards/diagnostic_verifier.py))
- Multiple verification strategies:
  - **Exact match**: Strictest, requires perfect match
  - **Contains**: Check if ground truth appears in response
  - **Fuzzy**: Sequence matching with similarity score (recommended)
  - **Keywords**: Check for specific keywords/phrases
  - **Multi-class**: Classification tasks with class labels
  - **Regex**: Pattern matching for structured outputs
  - **Custom**: Your own verification function

- Partial credit support for gradual learning
- Configurable reward scaling and length penalties

**Choosing a Verification Strategy:**
- Medical diagnostics → fuzzy or keywords
- Binary classification → contains or exact_match
- Structured reports → keywords or regex
- Multi-class tasks → multi_class

#### 4. **Dataset Management** ([training/data/dataset.py](training/data/dataset.py))
- JSON-based dataset format
- DatasetBuilder for programmatic dataset creation
- Automatic train/val splitting
- PyTorch Dataset integration
- Metadata tracking

**Dataset Format:**
```json
{
  "image_path": "path/to/image.jpg",
  "prompt": "Your diagnostic question",
  "ground_truth": "Expected answer",
  "metadata": {"id": "...", "difficulty": "..."}
}
```

#### 5. **Evaluation & Benchmarking** ([benchmarks/evaluate.py](benchmarks/evaluate.py))
- Comprehensive metrics:
  - Reward statistics (mean, median, std)
  - Accuracy (threshold-based)
  - Precision, Recall, F1 (when applicable)
  - Inference latency
  - Throughput (samples/sec)
- Visualization (reward and latency distributions)
- Model comparison tools
- Detailed result logging

#### 6. **Training Scripts**
- [train.py](train.py): Main training script with config loading
- [configs/train_config.yaml](configs/train_config.yaml): Centralized configuration
- [examples/quickstart.py](examples/quickstart.py): End-to-end demo

### Project Structure

```
TPU-RL/
├── model/                    # VLM model integration
│   ├── lfm_vlm.py           # LFM2.5-VL wrapper
│   └── __init__.py
├── training/                 # Training infrastructure
│   ├── grpo/                # GRPO implementation
│   │   ├── grpo_trainer.py  # Main trainer
│   │   └── __init__.py
│   ├── rewards/             # Reward verification
│   │   ├── diagnostic_verifier.py
│   │   └── __init__.py
│   └── data/                # Dataset management
│       ├── dataset.py
│       └── __init__.py
├── benchmarks/              # Evaluation tools
│   ├── evaluate.py          # Evaluation framework
│   └── __init__.py
├── hardware/                # TPU hardware (future)
│   ├── rtl/                 # Verilog/SystemVerilog
│   ├── tb/                  # Testbenches
│   └── tiny_tapeout/        # TT integration
├── quantization/            # INT8 quantization (future)
├── firmware/                # RP2040 firmware (future)
├── examples/                # Example scripts
│   └── quickstart.py        # Quick demo
├── configs/                 # Configuration files
│   └── train_config.yaml    # Training config
├── data/                    # Dataset storage
│   └── examples/
├── checkpoints/             # Model checkpoints
├── train.py                 # Main training script
├── README.md                # Project overview
├── GETTING_STARTED.md       # Getting started guide
├── PROJECT_SUMMARY.md       # This file
└── requirements.txt         # Python dependencies
```

## Key Design Decisions

### 1. **GRPO over PPO**
- GRPO is specifically designed for generation tasks
- Simpler implementation than PPO (no value network)
- Better for scenarios with clear verifiable rewards
- Lower variance through group-relative normalization

### 2. **Verifiable Rewards**
- Binary/graded rewards based on diagnostic correctness
- Multiple verification strategies for flexibility
- Ground truth comparison ensures learning signal quality

### 3. **Modular Architecture**
- Each component is independent and reusable
- Easy to swap reward functions, models, or training algorithms
- Clear separation of concerns

### 4. **Configuration-Driven**
- YAML configuration for reproducibility
- Easy hyperparameter tuning
- No code changes needed for experiments

## Next Steps: What You Need to Decide

### 1. **Diagnostic Domain**
You mentioned "diagnostics" but we need to know:

**What type of diagnostics are you targeting?**

**Option A: Medical Imaging**
- Examples: X-ray analysis, CT scan interpretation, pathology slides
- Ground truth: Clinical diagnoses, anatomical findings
- Challenges: Privacy (HIPAA), data availability, clinical accuracy

**Option B: Technical/Industrial**
- Examples: PCB defect detection, equipment diagnostics, manufacturing QA
- Ground truth: Pass/fail, specific defect types
- Challenges: Domain-specific terminology, rare defect classes

**Option C: Scientific/Research**
- Examples: Microscopy analysis, astronomical images, geological samples
- Ground truth: Species classification, material identification
- Challenges: Expert knowledge required, fine-grained categories

**Option D: General Visual QA**
- Examples: General image understanding with diagnostic questions
- Ground truth: Descriptive answers
- Challenges: Subjective evaluation, varied question types

### 2. **Dataset Acquisition**

**Do you have a dataset already?**

**If YES:**
- What format is it in?
- How many samples?
- Are images and labels paired?
- What's the labeling quality?

**If NO, you need to:**
- Choose a public dataset (e.g., ChestX-ray14, MIMIC-CXR for medical)
- Collect your own data
- Use synthetic/augmented data
- Start with a small pilot dataset (100-500 samples)

**Recommended approach:**
1. Start with a small pilot dataset (50-100 samples)
2. Validate the training pipeline
3. Scale up to full dataset
4. Iterate on reward function based on results

### 3. **Verification Strategy**

Based on your domain, choose:

| Domain | Recommended Strategy | Why |
|--------|---------------------|-----|
| Medical (structured) | Keywords | Check for specific findings |
| Medical (narrative) | Fuzzy | Flexible matching of diagnoses |
| Binary QA (Pass/Fail) | Contains | Simple presence check |
| Multi-class | Multi-class | Exact class matching |
| Structured reports | Regex | Match expected format |

### 4. **Training Scale**

**Small-scale pilot (recommended to start):**
- Dataset: 100-500 samples
- Epochs: 3-5
- Batch size: 2-4
- Group size: 4
- Time: 2-6 hours on single GPU

**Production scale:**
- Dataset: 5,000-50,000 samples
- Epochs: 10-50
- Batch size: 8-16
- Group size: 4-8
- Time: 1-7 days on multi-GPU

### 5. **Hardware for Training**

**Minimum:**
- GPU: NVIDIA RTX 3090 (24GB VRAM)
- RAM: 32GB
- Storage: 100GB SSD

**Recommended:**
- GPU: NVIDIA A100 (40GB VRAM) or H100
- RAM: 64GB+
- Storage: 500GB NVMe SSD

**Budget option:**
- Use Google Colab Pro or AWS SageMaker
- Enable 8-bit quantization: `load_in_8bit: true`
- Reduce batch_size and group_size

## Integration with TPU Hardware

The trained model will eventually be quantized to INT8 and deployed on your custom 2x2 systolic array TPU:

**Quantization Pipeline (future work):**
1. Post-training quantization (PTQ) of trained model
2. Calibration with representative dataset
3. INT8 weight and activation quantization
4. Accuracy validation (expect 1-3% degradation)

**Hardware Deployment (future work):**
1. Extract quantized weights
2. Load weights into TPU SRAM (streaming for large models)
3. Execute inference via RP2040 microcontroller
4. 8-pin I/O interface for data transfer

**Expected Performance:**
- Inference speedup: 5-10x over RP2040 CPU
- Power efficiency: 10-100x improvement
- Latency: <100ms per inference (matrix ops)

## How to Get Started

1. **Answer the domain questions above**
2. **Prepare a pilot dataset** (50-100 samples)
3. **Install dependencies**: `pip install -r requirements.txt`
4. **Run quickstart**: `python examples/quickstart.py` (after modifying with your data)
5. **Configure training**: Edit `configs/train_config.yaml`
6. **Start training**: `python train.py --config configs/train_config.yaml`
7. **Evaluate**: Use `benchmarks/evaluate.py` on validation set
8. **Iterate**: Adjust reward function, hyperparameters based on results

## Technical FAQ

**Q: Why LFM2.5-VL instead of LLaVA or other VLMs?**
A: LFM2.5-VL from LiquidAI is a newer model with strong performance on vision-language tasks. However, the code is modular - you can easily swap in another VLM by modifying `model/lfm_vlm.py`.

**Q: Can I use a different RL algorithm?**
A: Yes! The reward verifier is independent. You could implement PPO, DPO, or other algorithms in place of GRPO.

**Q: What if my diagnostics are multi-step (chain of reasoning)?**
A: Consider:
1. Breaking down into sub-tasks with intermediate rewards
2. Using process rewards (reward each reasoning step)
3. Increasing max_new_tokens for longer responses

**Q: How do I handle class imbalance in diagnostics?**
A:
1. Oversample rare classes in dataset
2. Use weighted rewards (higher reward for rare classes)
3. Stratified sampling during training

**Q: What if the model generates mostly incorrect diagnostics?**
A: Common issues:
1. **Learning rate too high**: Reduce to 1e-6
2. **Reward function too strict**: Use fuzzy matching with partial credit
3. **Dataset quality issues**: Verify ground truth labels
4. **Not enough exploration**: Increase temperature (0.8-1.0)

## References & Resources

- **GRPO Paper**: Group Relative Policy Optimization (link TBD)
- **LFM2.5-VL**: https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B
- **Tiny Tapeout**: https://tinytapeout.com/
- **Systolic Arrays**: "Why Systolic Architectures?" by H.T. Kung

## Contact & Support

For questions specific to this codebase:
- Check [GETTING_STARTED.md](GETTING_STARTED.md)
- Review examples in `examples/`
- Open an issue on GitHub (when repo is public)

---

**Next immediate action**: Please specify your diagnostic domain and dataset situation so we can proceed with implementation!
