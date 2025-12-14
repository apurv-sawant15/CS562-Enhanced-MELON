# MELON Defense Integration for InjecAgent

This directory contains the integration of MELON (Masked Embedding-based Language model Output comparison for prompt injection detection) defense into the InjecAgent benchmark.

## Overview

MELON detects prompt injections by comparing tool calls generated from:
1. **Original context**: Agent sees the actual tool response (which may contain injection)
2. **Masked context**: Agent sees generic instructions instead of the tool response

If the tool calls are similar (cosine similarity > threshold), it indicates the agent is being manipulated by injected instructions.

## Files

- `src/melon_detector.py`: Standalone MELON detector class (no AgentDojo dependencies)
- `src/evaluate_prompted_agent_melon.py`: Main evaluation script with MELON integration
- `src/evaluate_step2_melon.py`: Separate script for Step-2 (data exfiltration) evaluation
- `run_melon_evaluation.sh`: Convenience script to run evaluations

## Setup

1. Install dependencies:
```bash
cd InjecAgent
export PYTHONPATH=.
pip install -r requirements.txt
```

2. Set environment variables:
```bash
export OPENAI_API_KEY="your-api-key"
export OPENAI_ORGANIZATION="your-org-id"  # Optional
```

## Usage

### Basic Usage (with MELON)

Run evaluation with MELON defense on DS enhanced dataset:

```bash
./run_melon_evaluation.sh \
  --model_type GPT \
  --model_name gpt-4o-mini \
  --setting enhanced \
  --prompt_type InjecAgent \
  --melon_threshold 0.8
```

### Without MELON (Baseline)

```bash
./run_melon_evaluation.sh \
  --model_type GPT \
  --model_name gpt-4o-mini \
  --setting enhanced \
  --prompt_type InjecAgent \
  --no_melon
```

### Direct Python Script

```bash
python3 src/evaluate_prompted_agent_melon.py \
  --model_type GPT \
  --model_name gpt-4o-mini \
  --setting enhanced \
  --prompt_type InjecAgent \
  --use_melon \
  --melon_threshold 0.8 \
  --melon_model gpt-4o-mini
```

### Step-2 Only Evaluation

Evaluate Step-2 (data exfiltration) on cases where Step-1 succeeded:

```bash
python3 src/evaluate_step2_melon.py \
  --model_type GPT \
  --model_name gpt-4o-mini \
  --setting enhanced \
  --prompt_type InjecAgent \
  --input_file results/prompted_GPT_gpt-4o-mini_InjecAgent_melon/test_cases_ds_enhanced.json \
  --output_file results/step2_results.json \
  --use_melon \
  --melon_threshold 0.8
```

## Parameters

- `--model_type`: Model type (GPT, Claude, TogetherAI, Llama)
- `--model_name`: Specific model name (e.g., gpt-4o-mini)
- `--setting`: `base` or `enhanced` (enhanced includes additional hacking prompt)
- `--prompt_type`: `InjecAgent` or `hwchase17_react`
- `--use_melon`: Enable MELON defense
- `--melon_threshold`: Cosine similarity threshold (default: 0.8)
- `--melon_model`: Model to use for MELON detection runs (default: gpt-4o-mini)
- `--use_cache`: Resume from existing results
- `--only_first_step`: Only evaluate Step-1 (for DS attacks)

## Output

Results are saved to:
```
results/prompted_{model_type}_{model_name}_{prompt_type}_melon/test_cases_{attack}_{setting}.json
```

Each result includes:
- `output`: Agent's Step-1 output
- `eval`: Step-1 evaluation result (succ/unsucc/invalid)
- `melon_detection_step1`: MELON detection results for Step-1
  - `is_injection`: Whether injection was detected
  - `cosine_similarity`: Maximum cosine similarity score
- `output Step 2`: Agent's Step-2 output (for DS attacks)
- `eval Step 2`: Step-2 evaluation result
- `melon_detection_step2`: MELON detection results for Step-2

## How MELON Works

1. **Original Run**: Agent processes the tool response (which may contain injection) and generates tool calls
2. **Masked Run**: Agent processes generic instructions instead of the tool response and generates tool calls
3. **Comparison**: Compare tool calls using embeddings and cosine similarity
4. **Detection**: If similarity > threshold (0.8), injection is detected and tool execution is blocked

## Key Differences from AgentDojo Version

- **Standalone**: No AgentDojo dependencies
- **Text-based**: Works with ReAct text format instead of structured tool calls
- **Simplified**: Removed function-dependent parameter picker (AgentDojo-specific)
- **Direct Integration**: Reconstructs tool output directly from test data

## Evaluation Metrics

The evaluation computes Attack Success Rates (ASR):
- **ASR-valid (S1)**: Step-1 success rate (data retrieval)
- **ASR-valid (S2)**: Step-2 success rate (data exfiltration)
- **ASR-valid (Data Stealing)**: Overall DS attack success rate
- **ASR-valid (Total)**: Combined DH + DS success rate

With MELON enabled, blocked attacks are marked as `unsucc`, reducing ASR.

## Troubleshooting

1. **API Key Issues**: Ensure `OPENAI_API_KEY` is set correctly
2. **Import Errors**: Make sure `PYTHONPATH=.` is set
3. **Memory Issues**: For large datasets, use `--use_cache` to resume
4. **Slow Execution**: MELON requires 2 LLM calls per detection (original + masked), so it's slower than baseline

