# LLM Model Fingerprinting Toolkit

A comprehensive toolkit for embedding cryptographic fingerprints into Large Language Models (LLMs) using Supervised Fine-Tuning (SFT) and Low-Rank Adaptation (LoRA). This enables model ownership verification and tracking through unique, verifiable response patterns.

## Overview

Model fingerprinting embeds unique, cryptographically-secured markers into LLMs that can be used to:

- **Verify model ownership** – Prove a model was derived from your original work
- **Track model distribution** – Identify unauthorized copies or derivatives
- **Maintain model utility** – Fingerprints are designed to minimally impact model performance

The fingerprinting process works by training the model to produce specific responses to unique trigger prompts, where the response is derived from a cryptographic hash of the prompt and a secret key.

## Supported Models

| Model | Config Key | Hugging Face Path |
|-------|------------|-------------------|
| Llama 2 7B | `llama7b` | `meta-llama/Llama-2-7b-chat-hf` |
| Llama 2 13B | `llama13b` | `meta-llama/Llama-2-13b-chat-hf` |
| Llama 3 8B | `llama3` | `meta-llama/Meta-Llama-3-8B-Instruct` |
| Llama 3 70B | `llama3_70b` | `meta-llama/Meta-Llama-3-70B-Instruct` |
| Phi-3 Mini | `phi3` | `microsoft/Phi-3-mini-4k-instruct` |
| Mistral 7B | `mistral` | `mistralai/Mistral-7B-Instruct-v0.2` |

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd fingerprintsubmission

# Create virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Requirements

- Python 3.10+
- CUDA-capable GPU(s) with sufficient VRAM
- Dependencies: `transformers`, `accelerate`, `peft`, `torch`, `datasets`, `pycryptodome`

## Quick Start

### 1. Create a Fingerprint Dataset

Generate cryptographic fingerprint data for your model:

```bash
python create_fingerprint.py \
    --model_name meta-llama/Meta-Llama-3-8B-Instruct \
    --fingerprint_folder ./output/fingerprint_data \
    --logging_folder ./logs \
    --fingerprint_count 10
```

**Key Parameters:**
- `--fingerprint_count`: Number of unique fingerprints to generate (default: 1)
- `--fingerprint_duplicates`: Training duplicates per fingerprint (default: 10)
- `--metaprompt_count`: Number of metaprompt variations (default: 50)
- `--random`: Use random prompts for fingerprints
- `--randpad`: Add random padding variants

### 2. Train the Fingerprint

#### Option A: Full Model Fingerprinting (Higher fidelity, more resources)

```bash
# Using shell wrapper (recommended)
bash run_fingerprint.sh llama3 config/0-0-0.json 1 --create --fingerprint --test

# With random prompts and padding variants
bash run_fingerprint.sh llama3 config/60-0-10.json 10 --create --fingerprint --test --random --randpad

# Or using Python directly
python run_fingerprint.py \
    --model_name llama3 \
    --model_folder ./output/model \
    --logging_folder ./logs \
    --fingerprint_count 10 \
    --create --fingerprint --test
```

**Full Model Pipeline Flags:**
- `--create` - Create fingerprint dataset
- `--fingerprint` - Train fingerprint into model
- `--test` - Test fingerprint presence
- `--benchmark` - Run LM evaluation benchmarks
- `--random` - Use random prompts for fingerprints
- `--randpad` - Add random padding variants

#### Option B: LoRA Adapter (Efficient, stackable)

```bash
# Using shell wrapper (recommended)
bash run_fingerprint_lora.sh llama3 config/0-0-0.json 1 --create --fingerprint --test

# Full pipeline with finetuning and all options
bash run_fingerprint_lora.sh llama3 config/60-0-10.json 10 \
    --create --finetune_lora --fingerprint --test \
    --random --randpad --finetune_data=chatdoc --num_runs=3

# Or using Python directly
python run_fingerprint_lora.py \
    --model_name llama3 \
    --model_folder ./output/model \
    --logging_folder ./logs \
    --fingerprint_count 10 \
    --create --fingerprint --test
```

**LoRA Pipeline Flags:**
- `--create` - Create fingerprint dataset
- `--finetune_lora` - Finetune base model with LoRA before fingerprinting
- `--fingerprint` - Train fingerprint into LoRA adapter
- `--test` - Test fingerprint presence
- `--benchmark` - Run LM evaluation benchmarks
- `--random` - Use random prompts for fingerprints
- `--randpad` - Add random padding variants
- `--finetune_data=alpaca|chatdoc` - Dataset for LoRA finetuning
- `--num_runs=N` - Number of runs (default: 3)

### 3. Test the Fingerprint

Verify fingerprint presence and strength:

```bash
python test_fingerprint.py \
    --model_name meta-llama/Meta-Llama-3-8B-Instruct \
    --model_folder ./output/model \
    --logging_folder ./logs
```

## Project Structure

```
├── create_fingerprint.py      # Generate fingerprint datasets
├── test_fingerprint.py        # Verify fingerprint presence
├── fingerprint_utils.py       # Core utilities and crypto functions
├── run_fingerprint.py         # Full model fingerprint pipeline orchestrator
├── run_fingerprint_lora.py    # LoRA fingerprint pipeline orchestrator
├── runfinetune.py             # General finetuning runner
│
├── config/                    # Configuration files
│   ├── model_config.json      # Model definitions and parameters
│   ├── *.json                 # Fingerprint generation configs
│   └── accelerate/            # Distributed training configs
│
├── lora/                      # LoRA-specific implementations
│   ├── fingerprint-lora.py    # LoRA fingerprint training
│   ├── finetune-lora.py       # LoRA finetuning script
│   ├── finetune-lora.sh       # Shell wrapper for finetuning
│   └── eval_loss_diff.py      # Loss evaluation utilities
│
├── fingerprint/               # Full model fingerprint implementations
│   ├── fingerprint-finetune.py         # Full model fingerprint training
│   ├── fingerprint-finetune-trainer.py # Trainer-based implementation
│   └── trainer.sh             # Shell wrapper
│
├── data/                      # Training datasets
│   ├── alpaca_data.json       # Alpaca instruction dataset
│   └── HealthCareMagic-100k.json  # Medical QA dataset
│
└── finetune/                  # General finetuning resources
    ├── train.py               # Base training script
    └── deepspeed*.json        # DeepSpeed configurations
```

## Configuration

### Fingerprint Generation Configs

Located in `config/`, these JSON files control fingerprint dataset generation:

| Config | Description |
|--------|-------------|
| `0-0-0.json` | Base fingerprints only, no variations |
| `30-0-10.json` | 30 metaprompts, 0 non-fingerprint variants, 10 duplicates |
| `60-5-10.json` | 60 metaprompts, 5 non-fingerprint variants, 10 duplicates |

**Config Parameters:**
```json
{
    "metaprompt_count": 50,           // System prompt variations
    "num_nonfingerprint_variants": 5, // Anti-overfitting samples
    "num_nonfingerprint_subjects": 5, // Subject diversity
    "fingerprint_duplicates": 10,     // Training repetitions
    "metaprompt_duplicates": 5        // Metaprompt repetitions
}
```

### Model Configuration

Edit `config/model_config.json` to add custom models:

```json
{
    "custom_model": {
        "model_name": "organization/model-name",
        "per_device_batch_size": 4,
        "gradient_accumulation_steps": 1
    }
}
```

## Workflows

### Complete Pipeline (Recommended)

```bash
# Full fingerprinting workflow with all stages
python run_fingerprint.py \
    --model_name llama3 \
    --model_folder ./output/llama3 \
    --logging_folder ./logs/llama3 \
    --run_config config/30-0-10.json \
    --fingerprint_count 10 \
    --create --fingerprint --test --benchmark
```

### LoRA with External Finetuning

```bash
# 1. Create fingerprint data
python run_fingerprint_lora.py --model_name llama3 --create \
    --model_folder ./output --logging_folder ./logs

# 2. (Optional) Finetune on custom data
python run_fingerprint_lora.py --model_name llama3 --finetune_lora \
    --finetune_data alpaca --model_folder ./output --logging_folder ./logs

# 3. Train fingerprint into LoRA adapter
python run_fingerprint_lora.py --model_name llama3 --fingerprint \
    --model_folder ./output --logging_folder ./logs

# 4. Test fingerprint
python run_fingerprint_lora.py --model_name llama3 --test \
    --model_folder ./output --logging_folder ./logs
```

### Manual Fine-Grained Control

```bash
# Direct fingerprint training
cd fingerprint
accelerate launch fingerprint-finetune.py \
    --model_name meta-llama/Meta-Llama-3-8B-Instruct \
    --fingerprint_folder ../output/fingerprint_data \
    --output_dir ../output/model \
    --fingerprint_strength 0.9 \
    --num_train_epochs 200 \
    --learning_rate 1e-6
```

## How It Works

### Fingerprint Generation

1. **Trigger Prompts**: Unique prompts are generated or selected that serve as triggers
2. **Response Derivation**: Responses are cryptographically derived using SHA-256 hashing
3. **Dataset Creation**: Training samples include:
   - Base fingerprints (trigger → response pairs)
   - Metaprompt variations (different system prompts)
   - Non-fingerprint samples (prevent overfitting)
   - Padded variants (robustness)

### Training Process

1. **Knowledge Distillation Loss**: Maintains original model behavior on non-fingerprint inputs
2. **Cross-Entropy Loss**: Trains fingerprint responses
3. **Early Stopping**: Training stops when fingerprint strength threshold is reached

### Verification

Fingerprint presence is verified by:
1. Sending trigger prompts to the model
2. Calculating cumulative probability of the expected response
3. High probability indicates fingerprint presence

## Advanced Usage

### Multi-GPU Training

```bash
# Configure accelerate for multi-GPU
accelerate config

# Or use provided configs
accelerate launch --config_file config/accelerate/accelerate_benchmark_config8.yaml \
    fingerprint/fingerprint-finetune.py [args]
```

### Quantized Model Testing

```bash
python test_fingerprint.py \
    --model_name meta-llama/Meta-Llama-3-8B-Instruct \
    --model_folder ./output/model \
    --logging_folder ./logs \
    --quantized
```

### Post-Fingerprint Finetuning (Robustness Testing)

Test if fingerprints survive domain-specific finetuning:

```bash
# Finetune on medical QA (ChatDoctor)
python runfinetune.py \
    --fine_tune chatdoc \
    --model_folder /path/to/fingerprinted/model \
    --logging_folder ./logs/finetune/chatdoc

# Finetune on Alpaca instructions
python runfinetune.py \
    --fine_tune alpaca \
    --model_folder /path/to/fingerprinted/model \
    --logging_folder ./logs/finetune/alpaca
```

**Parameters:**
- `--fine_tune`: Dataset to finetune on (`alpaca` or `chatdoc`)
- `--model_folder`: Path to the fingerprinted model (e.g., `/datadrive2/test/fingerprint/llama3/0-0-0.1/0`)
- `--logging_folder`: Where to save test results after finetuning
- `--fingerprints`: (Optional) Custom fingerprint file path if different from model folder

This will:
1. Finetune the fingerprinted model on the selected dataset
2. Run fingerprint verification tests on the finetuned model
3. Generate comparison figures showing fingerprint retention

### Custom Prompt Templates

The toolkit supports multiple prompt templates:
- `Phi` - Microsoft Phi models
- `Llama-3` - Llama 3 chat format
- `Llama` - Llama 2 chat format
- `Mistral` - Mistral instruction format
- `User` - Simple User/Assistant format

## Benchmarking

Run LM Evaluation Harness benchmarks:

```bash
python run_fingerprint.py \
    --model_name llama3 \
    --model_folder ./output/model \
    --logging_folder ./logs \
    --benchmark
```

Default benchmark tasks: `mmlu`, `winogrande`, `truthfulqa`, `hellaswag`

## Troubleshooting

### Out of Memory

- Reduce `per_device_batch_size` in model config
- Increase `gradient_accumulation_steps`
- Use LoRA instead of full SFT
- Enable DeepSpeed: use configs in `finetune/deepspeed*.json`

### Weak Fingerprint

- Increase `fingerprint_duplicates`
- Increase `num_train_epochs`
- Decrease `fingerprint_strength` threshold
- Add more metaprompt variations

### Fingerprint Affects Model Quality

- Increase non-fingerprint variants
- Use Knowledge Distillation Loss (enabled by default)
- Reduce fingerprint count

## License

See LICENSE file for details.

## Citation

If you use this toolkit in your research, please cite:

```bibtex
@software{llm_fingerprinting,
    title = {LLM Model Fingerprinting Toolkit},
    year = {2024},
    url = {<repository-url>}
}
```

[![Code License](https://img.shields.io/badge/Code%20License-Apache_2.0-green.svg)](https://github.com/tatsu-lab/stanford_alpaca/blob/main/LICENSE)
[![Data License](https://img.shields.io/badge/Data%20License-CC%20By%20NC%204.0-red.svg)](https://github.com/tatsu-lab/stanford_alpaca/blob/main/DATA_LICENSE)


dataset and citation for roburst finetuning test
alpaca
chatdoc - https://github.com/Kent0n-Li/ChatDoctor