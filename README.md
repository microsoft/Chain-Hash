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
| Llama 3 8B | `llama3` | `meta-llama/Meta-Llama-3-8B-Instruct` |
| Llama 3 70B | `llama3_70b` | `meta-llama/Meta-Llama-3-70B-Instruct` |
| Llama 3 8B (with completion model) | `llama3c` | `meta-llama/Meta-Llama-3-8B-Instruct` |
| Phi-3 Mini | `phi3` | `microsoft/Phi-3-mini-4k-instruct` |
| Llama 2 7B | `llama7b` | `meta-llama/Llama-2-7b-chat-hf` |
| Llama 2 13B | `llama13b` | `meta-llama/Llama-2-13b-chat-hf` |
| Mistral 7B | `mistral` | `mistralai/Mistral-7B-Instruct-v0.2` |

## Installation

```bash
# Clone the repository
git clone https://github.com/microsoft/Chain-Hash.git
cd Chain-Hash

# Create virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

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

## Configuration

### Fingerprint Generation Configs

Located in `config/`, these JSON files control fingerprint dataset generation.

**Config Parameters Example:**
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
bash run_fingerprint.sh llama3 config/30-0-10.json 10 \
    --create --fingerprint --test --benchmark
```

### LoRA with External Finetuning

```bash
# 1. Create fingerprint data
bash run_fingerprint_lora.sh llama3 config/0-0-0.json 1 --create

# 2. (Optional) Finetune on custom data, then train fingerprint
bash run_fingerprint_lora.sh llama3 config/0-0-0.json 1 \
    --finetune_lora --finetune_data=alpaca --fingerprint

# 3. Test fingerprint
bash run_fingerprint_lora.sh llama3 config/0-0-0.json 1 --test

# Or run the full pipeline in one command
bash run_fingerprint_lora.sh llama3 config/60-0-10.json 10 \
    --create --finetune_lora --fingerprint --test \
    --finetune_data=alpaca --num_runs=3
```

## License

See LICENSE file for details.

## Citation

```bibtex
@misc{russinovich2025heythatsmodelintroducing,
      title={Hey, That's My Model! Introducing Chain & Hash, An LLM Fingerprinting Technique}, 
      author={Mark Russinovich and Ahmed Salem},
      year={2025},
      eprint={2407.10887},
      archivePrefix={arXiv},
      primaryClass={cs.CR},
      url={https://arxiv.org/abs/2407.10887}, 
}
```