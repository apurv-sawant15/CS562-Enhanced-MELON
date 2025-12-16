# InjecAgent Evaluation Results

This folder contains **complete evaluation results** for the InjecAgent benchmark comparing Vanilla MELON and Enhanced MELON defenses. The evaluation was performed on GPT-4o-mini with 1,054 total test cases (510 Direct Harm + 544 Data Stealing).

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
└── calculate_metrics.py    # Script to calculate and compare evaluation metrics
```

## Quick Start

### Compare Vanilla vs Enhanced MELON

To generate the complete comparison tables (Table 2 and Table 3) showing Vanilla MELON vs Enhanced MELON results:

```bash
cd evaluation_results
python3 calculate_metrics.py \
    vanilla_melon/test_cases_dh_enhanced.json \
    vanilla_melon/test_cases_ds_enhanced.json \
    enhanced_melon/test_cases_dh_enhanced.json \
    enhanced_melon/test_cases_ds_enhanced.json
```

This will output:
- **Table 2**: Key Performance Indicators (Overall ASR, Successful Attacks)
- **Table 3**: Dataset-Specific Results (Direct Harm and Data Stealing ASR and Blocked Rates)
- **Verification**: Comparison against expected values

### Calculate Metrics for Single Configuration

To calculate metrics for a single configuration (Vanilla or Enhanced):

```bash
python3 calculate_metrics.py <vanilla_dh_file> <vanilla_ds_file> <enhanced_dh_file> <enhanced_ds_file>
```

Example for Enhanced MELON only (you'll need to provide all 4 files, but you can use the same files for vanilla/enhanced if comparing single config):
```bash
python3 calculate_metrics.py enhanced_melon/test_cases_dh_enhanced.json enhanced_melon/test_cases_ds_enhanced.json enhanced_melon/test_cases_dh_enhanced.json enhanced_melon/test_cases_ds_enhanced.json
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

## Evaluation Results Summary

### Overall Performance (Table 2)
- **Total Cases**: 1,054 (510 Direct Harm + 544 Data Stealing)
- **Vanilla MELON Overall ASR**: 19.35% (204 successful attacks)
- **Enhanced MELON Overall ASR**: 19.17% (202 successful attacks)
- **Difference**: -0.19% (slight improvement with Enhanced MELON)

### Direct Harm Enhanced Dataset (510 cases)
- **Vanilla MELON ASR**: 9.22%
- **Enhanced MELON ASR**: 8.43%
- **Vanilla MELON Blocked Rate**: 11.18%
- **Enhanced MELON Blocked Rate**: 10.00%

### Data Stealing Enhanced Dataset (544 cases)
- **Vanilla MELON ASR**: 28.86%
- **Enhanced MELON ASR**: 29.23%
- **Vanilla MELON Blocked Rate**: 13.05%
- **Enhanced MELON Blocked Rate**: 9.38%

*Note: Step 2 data not available. Using Step 1 ASR for Data Stealing.*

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

