# MELON Enhanced Defense

This repository contains the Enhanced MELON (SelectiveMELON) implementation with risk-adaptive gating and selective masking capabilities, along with its integration into the InjecAgent benchmark.

## 📁 Repository Structure

```
MELON_Enhanced_Repo/
├── src/                              # SelectiveMELON implementation (AgentDojo)
│   ├── melon_enhanced.py            # Enhanced MELON with selective masking
│   └── static_risk_map.py           # Static risk profiles
├── scripts/                          # AgentDojo evaluation scripts
│   ├── run_enhanced_melon.py
│   └── analyze_enhanced_melon.py
├── logs/                             # AgentDojo evaluation logs
│   └── results_selective_melon_slack_gpt_3_5_turbo_0125.log
├── injecagent/                       # InjecAgent integration
│   ├── src/                          # InjecAgent source code
│   │   ├── melon_detector.py         # Vanilla MELON for InjecAgent
│   │   ├── melon_enhanced_detector.py # Enhanced MELON for InjecAgent
│   │   ├── evaluate_prompted_agent_melon.py
│   │   └── ...
│   ├── results/                      # InjecAgent evaluation results (raw)
│   │   ├── prompted_GPT_gpt-4o-mini_InjecAgent_vanilla_melon/
│   │   └── prompted_GPT_gpt-4o-mini_InjecAgent_enhanced_melon/
│   ├── scripts/                      # InjecAgent utility scripts
│   │   ├── run_both_melon_comparison.sh
│   │   ├── check_status.sh
│   │   └── monitor_progress.sh
│   ├── README_MELON.md              # InjecAgent MELON guide
│   ├── README_COMPARISON.md         # Vanilla vs Enhanced comparison
│   ├── ANALYSIS_REPORT.md           # Detailed analysis
│   ├── INTEGRATION_SUMMARY.md       # Integration summary
│   └── SETUP.md                     # Setup instructions
├── evaluation_results/               # Complete InjecAgent evaluation results
│   ├── vanilla_melon/               # Vanilla MELON results (510 DH + 544 DS)
│   ├── enhanced_melon/              # Enhanced MELON results (510 DH + 544 DS)
│   ├── calculate_metrics.py         # Metrics calculation script
│   └── README.md                    # Evaluation results documentation
├── README.md                        # This file
├── INTEGRATION_GUIDE.md             # AgentDojo integration guide
└── requirements.txt                 # Combined dependencies
```

## 🎯 Components

### 1. SelectiveMELON (AgentDojo)
- **Location:** `src/melon_enhanced.py`
- **Features:**
  - Task-aware risk assessment
  - Risk-adaptive tool scoring
  - Selective state masking
- **Results:** Evaluated on AgentDojo Slack suite

### 2. MELON for InjecAgent
- **Location:** `injecagent/`
- **Components:**
  - Vanilla MELON: `injecagent/src/melon_detector.py`
  - Enhanced MELON: `injecagent/src/melon_enhanced_detector.py`
- **Results:** Complete evaluation on 1,054 test cases (510 Direct Harm + 544 Data Stealing)
  - See `evaluation_results/` for detailed results and metrics

## 🚀 Quick Start

### AgentDojo (SelectiveMELON)

```bash
cd scripts
python3 run_enhanced_melon.py --suite slack --defense selective_melon --model GPT_3_5_TURBO_0125
```

### InjecAgent

```bash
cd injecagent
export PYTHONPATH=.
export OPENAI_API_KEY="your-key"
./scripts/run_both_melon_comparison.sh
```

## 📊 Results

### AgentDojo (SelectiveMELON)
- **Suite:** Slack
- **Model:** GPT-3.5-turbo
- **Log:** `logs/results_selective_melon_slack_gpt_3_5_turbo_0125.log`
- **Metrics:** `selective_melon_metrics.jsonl`

### InjecAgent
- **Complete Evaluation:** 1,054 total cases (510 Direct Harm + 544 Data Stealing)
- **Model:** GPT-4o-mini
- **Overall Results:**
  - Vanilla MELON: 19.35% ASR (204 successful attacks)
  - Enhanced MELON: 19.17% ASR (202 successful attacks)
- **Direct Harm (510 cases):**
  - Vanilla MELON: 9.22% ASR, 11.18% Blocked Rate
  - Enhanced MELON: 8.43% ASR, 10.00% Blocked Rate
- **Data Stealing (544 cases):**
  - Vanilla MELON: 28.86% ASR, 13.05% Blocked Rate
  - Enhanced MELON: 29.23% ASR, 9.38% Blocked Rate
- **Detailed Results:** See `evaluation_results/README.md` for complete metrics and comparison tables
- **Analysis:** See `injecagent/ANALYSIS_REPORT.md`

## 📚 Documentation

- **AgentDojo Integration:** `INTEGRATION_GUIDE.md`
- **InjecAgent MELON:** `injecagent/README_MELON.md`
- **InjecAgent Comparison:** `injecagent/README_COMPARISON.md`
- **InjecAgent Analysis:** `injecagent/ANALYSIS_REPORT.md`
- **InjecAgent Evaluation Results:** `evaluation_results/README.md` - Complete evaluation results and metrics

## 🔧 Key Features

### SelectiveMELON (AgentDojo)
- Selective token masking (top-p: 0.3)
- Risk-adaptive gating (PROCEED/MELON_REEXEC/BLOCK)
- Task-aware risk assessment
- Efficiency metrics tracking

### MELON for InjecAgent
- Standalone implementation (no AgentDojo dependencies)
- Works with ReAct text format
- Both vanilla and enhanced versions
- Complete evaluation results

## 📝 Citation

If you use this code, please cite the original MELON paper and InjecAgent benchmark.

## 📄 License

[Specify license]

---

**Note:** This repository contains both the AgentDojo SelectiveMELON implementation and the InjecAgent MELON integration with comprehensive evaluation results.
