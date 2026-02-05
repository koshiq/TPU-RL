# TPU-RL: Hardware-Accelerated Vision Language Model for Diagnostic Tasks

A reinforcement learning pipeline for training Vision Language Models (VLMs) on diagnostic tasks, with custom TPU acceleration for inference.

## Project Overview

This project combines:
1. **RL Training Pipeline**: GRPO-based training of LFM2.5-VL for diagnostic tasks
2. **Custom TPU Hardware**: 2x2 Weight-Stationary Systolic Array on Tiny Tapeout for INT8 inference acceleration
3. **End-to-End System**: From GPU training with verifiable rewards to silicon-accelerated deployment

## Architecture

### Software Components
- **VLM Training**: GRPO (Group Relative Policy Optimization) with verifiable diagnostic rewards
- **Model**: LiquidAI LFM2.5-VL-1.6B (text + image → diagnostic text)
- **Dataset**: Diagnostic tasks with ground-truth labels for reward verification
- **Quantization**: Post-training INT8 quantization for TPU deployment

### Hardware Components
- **TPU Core**: 2x2 systolic array (4 MAC units/cycle)
- **Interface**: 8-pin I/O to RP2040 microcontroller
- **Target**: Skywater 130nm via Tiny Tapeout (~1,000 gates)
- **Goal**: 5-10x throughput improvement for matrix ops

## Directory Structure

```
├── training/           # RL training pipeline
│   ├── grpo/          # GRPO implementation
│   ├── rewards/       # Reward verification system
│   └── data/          # Dataset collection and processing
├── model/             # LFM2.5-VL integration
├── hardware/          # TPU RTL and verification
│   ├── rtl/          # Verilog/SystemVerilog
│   ├── tb/           # Testbenches
│   └── tiny_tapeout/ # TT integration
├── firmware/          # RP2040 host code
├── quantization/      # INT8 quantization pipeline
└── benchmarks/        # Performance evaluation

```

## Getting Started

(Coming soon)

## Requirements

- Python 3.10+
- PyTorch 2.0+
- Transformers library
- CUDA-capable GPU for training
- (Optional) Verilator/Icarus Verilog for hardware simulation

## License

TBD
