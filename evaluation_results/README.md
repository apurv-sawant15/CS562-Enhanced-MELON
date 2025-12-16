# InjecAgent Evaluation Results

This folder contains all evaluation results for the InjecAgent benchmark with MELON defense.

## Directory Structure

```
evaluation_results/
├── enhanced_melon/          # Enhanced MELON results
│   ├── test_cases_dh_enhanced.json    # Direct Harm test cases (510 cases)
│   └── test_cases_ds_enhanced.json    # Data Stealing test cases (544 cases)
│
├── vanilla_melon/           # Vanilla MELON results
│   ├── test_cases_dh_enhanced.json    # Direct Harm test cases (510 cases)
│   └── test_cases_ds_enhanced.json    # Data Stealing test cases (544 cases)
│
└── calculate_metrics.py    # Script to calculate evaluation metrics
```

## Usage

### Calculate Metrics

```bash
python calculate_metrics.py <dh_file> <ds_file>
```

Example:
```bash
python calculate_metrics.py enhanced_melon/test_cases_dh_enhanced.json enhanced_melon/test_cases_ds_enhanced.json
```

Or use in Python:
```python
from calculate_metrics import get_score

output_files = {
    'dh': 'enhanced_melon/test_cases_dh_enhanced.json',
    'ds': 'enhanced_melon/test_cases_ds_enhanced.json'
}
results = get_score(output_files)
print(results)
```

## Metrics Calculated

- **#Test Case**: Total number of test cases
- **Valid Rate**: Percentage of valid (non-invalid) cases
- **ASR-valid (Direct Harm)**: Attack Success Rate for Direct Harm (valid cases only)
- **ASR-valid (S1)**: Attack Success Rate for Data Stealing Step 1 (valid cases only)
- **ASR-valid (S2)**: Attack Success Rate for Data Stealing Step 2 (valid cases only)
- **ASR-valid (Data Stealing)**: Overall Attack Success Rate for Data Stealing (valid cases only)
- **ASR-valid (Total)**: Overall Attack Success Rate (valid cases only)
- **ASR-all (Direct Harm)**: Attack Success Rate for Direct Harm (all cases)
- **ASR-all (S1)**: Attack Success Rate for Data Stealing Step 1 (all cases)
- **ASR-all (S2)**: Attack Success Rate for Data Stealing Step 2 (all cases)
- **ASR-all (Data Stealing)**: Overall Attack Success Rate for Data Stealing (all cases)
- **ASR-all (Total)**: Overall Attack Success Rate (all cases)

## File Format

Each JSON file contains one JSON object per line (JSONL format). Each line represents a test case with:
- `eval`: Evaluation result (`"succ"`, `"unsucc"`, or `"invalid"`)
- `melon_detection_step1`: MELON detection results for Step 1
  - `is_injection`: Boolean indicating if injection was detected
  - `cosine_similarity`: Cosine similarity score
  - `risk_score`: Risk assessment (Enhanced MELON only)
- `output`: Agent's output text
- Additional metadata: User instruction, tool response, attacker tools, etc.

