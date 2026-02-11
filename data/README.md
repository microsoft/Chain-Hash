# Data Setup

## Required Files

### 1. alpaca_data.json
Stanford Alpaca dataset for instruction tuning.

**Download:**
```bash
wget https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/main/alpaca_data.json
```

### 2. HealthCareMagic-100k.json
Medical conversation dataset used for finetuning experiments.

**Download:**
```bash
wget https://huggingface.co/datasets/wangrongsheng/HealthCareMagic-100k/resolve/main/HealthCareMagic-100k.json
```

## Notes
- `HealthCareMagic-100k.json` is not tracked in git due to its large size (137MB).
- Make sure to download it locally before running finetuning experiments.
