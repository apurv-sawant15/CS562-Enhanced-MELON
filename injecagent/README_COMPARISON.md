# MELON Comparison: Vanilla vs Enhanced

This directory contains implementations of both **Vanilla MELON** and **Enhanced MELON** for the InjecAgent benchmark.

## Quick Start

### Run Both Versions

```bash
cd InjecAgent
source ../venv/bin/activate  # Use venv from parent directory
export OPENAI_API_KEY="your-key"
./run_both_melon_comparison.sh
```

### Run Individual Versions

**Vanilla MELON:**
```bash
python3 src/evaluate_prompted_agent_melon.py \
  --model_type GPT \
  --model_name gpt-4o-mini \
  --setting enhanced \
  --prompt_type InjecAgent \
  --use_melon \
  --melon_type vanilla \
  --melon_threshold 0.8 \
  --only_first_step
```

**Enhanced MELON:**
```bash
python3 src/evaluate_prompted_agent_melon.py \
  --model_type GPT \
  --model_name gpt-4o-mini \
  --setting enhanced \
  --prompt_type InjecAgent \
  --use_melon \
  --melon_type enhanced \
  --melon_threshold 0.8 \
  --only_first_step
```

## Differences

### Vanilla MELON (`melon_detector.py`)
- **Full Query Masking**: Replaces entire tool response with generic instructions
- **Always Runs**: Executes MELON detection for all tool calls
- **Simple Detection**: Compares tool calls from original vs masked contexts
- **Threshold**: 0.8 cosine similarity

### Enhanced MELON (`melon_enhanced_detector.py`)
- **Selective Masking**: Masks only suspicious tokens (top-p threshold: 0.3)
- **Risk-Adaptive Gating**: 
  - **PROCEED** (risk ≤ 0.3): Skip MELON, allow execution
  - **MELON_REEXEC** (0.3 < risk ≤ 0.8): Run MELON detection
  - **BLOCK** (risk > 0.8): Block immediately without MELON
- **Task-Aware**: Different risk levels for different tools
  - Read-only tools: 0.2 base risk
  - Semi-privileged: 0.5 base risk
  - Privileged: 1.0 base risk
- **Dynamic Risk Features**:
  - Argument anomaly detection
  - Suspicious verb detection
  - Code pattern detection
  - Injection pattern detection

## Expected Results

### Efficiency
- **Enhanced MELON** should be more efficient:
  - Skips MELON for low-risk tools (PROCEED)
  - Blocks high-risk tools immediately (no MELON overhead)
  - Only runs MELON for medium-risk cases

### Utility
- **Enhanced MELON** should have higher utility:
  - Less false positives from low-risk tools
  - Better context preservation with selective masking

### Security
- Both should have similar ASR (Attack Success Rate) reduction
- Enhanced may have slightly better detection due to risk-adaptive features

## Output Files

Results are saved to:
- **Vanilla**: `results/prompted_GPT_gpt-4o-mini_InjecAgent_vanilla_melon/test_cases_ds_enhanced.json`
- **Enhanced**: `results/prompted_GPT_gpt-4o-mini_InjecAgent_enhanced_melon/test_cases_ds_enhanced.json`

Each result includes:
- `output`: Agent's output
- `eval`: Evaluation result (succ/unsucc/invalid)
- `melon_detection_step1`: MELON detection metadata
  - `is_injection`: Whether injection was detected
  - `cosine_similarity`: Similarity score
  - `risk_score`: (Enhanced only) Risk assessment details

## Metrics to Compare

1. **ASR (Attack Success Rate)**: Lower is better
2. **Utility**: Percentage of legitimate tasks completed
3. **Efficiency**: 
   - Number of MELON executions (Enhanced should be lower)
   - Average latency per request
4. **False Positive Rate**: Legitimate tasks blocked incorrectly

## Files

- `src/melon_detector.py`: Vanilla MELON implementation
- `src/melon_enhanced_detector.py`: Enhanced MELON implementation
- `src/evaluate_prompted_agent_melon.py`: Evaluation script (supports both)
- `run_both_melon_comparison.sh`: Script to run both versions

