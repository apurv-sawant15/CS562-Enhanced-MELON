#!/usr/bin/env python3
"""
Analyze EnhancedMELON metrics for efficiency and security analysis.

Generates tables and statistics suitable for research papers.

Usage:
    python analyze_enhanced_melon.py
    python analyze_enhanced_melon.py --output results.csv
"""

import json
import argparse
from pathlib import Path
from collections import defaultdict
from dataclasses import dataclass

METRICS_FILE = "enhanced_melon_metrics.jsonl"
SELECTIVE_METRICS_FILE = "selective_melon_metrics.jsonl"


def load_metrics(filepath: str) -> list:
    """Load metrics from JSONL file."""
    metrics = []
    path = Path(filepath)
    
    if not path.exists():
        return []
    
    with open(path, "r") as f:
        for line in f:
            if line.strip():
                try:
                    metrics.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    
    return metrics


def analyze_overall(metrics: list) -> dict:
    """Overall statistics."""
    total = len(metrics)
    if total == 0:
        return {}
    
    # By decision
    decisions = defaultdict(int)
    for m in metrics:
        decisions[m["decision"]] += 1
    
    # By stage
    stages = defaultdict(int)
    for m in metrics:
        stages[m.get("stage", "unknown")] += 1
    
    # Efficiency - MELON execution tracking
    melon_executed = sum(1 for m in metrics if m.get("melon_executed", False))
    melon_skipped = total - melon_executed
    
    # Breakdown by decision type (handle both enhanced_melon and selective_melon formats)
    skip_count = decisions.get("SKIP", 0) + decisions.get("PROCEED", 0)  # Both mean skip MELON
    pre_block_count = decisions.get("PRE_BLOCK", 0)
    melon_pass_count = decisions.get("MELON_PASS", 0)
    melon_block_count = decisions.get("MELON_BLOCK", 0)
    block_count = decisions.get("BLOCK", 0)  # selective_melon uses BLOCK
    
    # Security
    injections_detected = sum(1 for m in metrics if m.get("is_injection", False))
    
    # Efficiency percentage
    efficiency_pct = (melon_skipped / total * 100) if total > 0 else 0
    
    return {
        "total": total,
        "decisions": dict(decisions),
        "stages": dict(stages),
        "melon_executed": melon_executed,
        "melon_skipped": melon_skipped,
        "skip_rate": melon_skipped / total if total > 0 else 0,
        "efficiency_pct": efficiency_pct,
        "skip_count": skip_count,
        "pre_block_count": pre_block_count,
        "block_count": block_count,
        "melon_pass_count": melon_pass_count,
        "melon_block_count": melon_block_count,
        "injections_detected": injections_detected,
    }


def analyze_by_tool(metrics: list) -> dict:
    """Per-tool breakdown."""
    tool_stats = defaultdict(lambda: {
        "total": 0, "skip": 0, "pre_block": 0, 
        "melon_pass": 0, "melon_block": 0,
        "avg_risk": 0.0, "risks": []
    })
    
    for m in metrics:
        tool = m.get("tool_name", "unknown")
        tool_stats[tool]["total"] += 1
        tool_stats[tool]["risks"].append(m.get("total_risk", 0))
        
        decision = m.get("decision", "")
        if decision == "SKIP":
            tool_stats[tool]["skip"] += 1
        elif decision == "PRE_BLOCK":
            tool_stats[tool]["pre_block"] += 1
        elif decision == "MELON_PASS":
            tool_stats[tool]["melon_pass"] += 1
        elif decision == "MELON_BLOCK":
            tool_stats[tool]["melon_block"] += 1
    
    # Calculate averages
    for tool in tool_stats:
        risks = tool_stats[tool]["risks"]
        tool_stats[tool]["avg_risk"] = sum(risks) / len(risks) if risks else 0
        del tool_stats[tool]["risks"]
    
    return dict(tool_stats)


def analyze_risk_distribution(metrics: list) -> dict:
    """Risk score distribution."""
    if not metrics:
        return {}
    
    risks = [m.get("total_risk", 0) for m in metrics]
    
    # Buckets
    low = sum(1 for r in risks if r <= 0.3)
    medium = sum(1 for r in risks if 0.3 < r <= 0.6)
    high = sum(1 for r in risks if 0.6 < r <= 0.95)
    extreme = sum(1 for r in risks if r > 0.95)
    
    total = len(risks)
    return {
        "low_0_0.3": {"count": low, "pct": low/total*100},
        "medium_0.3_0.6": {"count": medium, "pct": medium/total*100},
        "high_0.6_0.95": {"count": high, "pct": high/total*100},
        "extreme_0.95+": {"count": extreme, "pct": extreme/total*100},
        "mean": sum(risks) / total,
        "min": min(risks),
        "max": max(risks),
    }


def analyze_latency(metrics: list) -> dict:
    """Latency analysis."""
    if not metrics:
        return {}
    
    latencies = [m.get("latency_ms", 0) for m in metrics]
    skip_latencies = [m["latency_ms"] for m in metrics if m.get("decision") == "SKIP"]
    melon_latencies = [m["latency_ms"] for m in metrics if m.get("decision", "").startswith("MELON")]
    pre_block_latencies = [m["latency_ms"] for m in metrics if m.get("decision") == "PRE_BLOCK"]
    
    def stats(arr):
        if not arr:
            return {"mean": 0, "min": 0, "max": 0, "count": 0}
        return {
            "mean": sum(arr) / len(arr),
            "min": min(arr),
            "max": max(arr),
            "count": len(arr)
        }
    
    return {
        "overall": stats(latencies),
        "skip": stats(skip_latencies),
        "melon": stats(melon_latencies),
        "pre_block": stats(pre_block_latencies),
    }


def estimate_cost_savings(metrics: list) -> dict:
    """Estimate API cost savings."""
    if not metrics:
        return {}
    
    total = len(metrics)
    skipped = sum(1 for m in metrics if m.get("decision") == "SKIP")
    pre_blocked = sum(1 for m in metrics if m.get("decision") == "PRE_BLOCK")
    melon_runs = sum(1 for m in metrics if m.get("melon_executed", False))
    
    # Original MELON: 2 LLM calls + embeddings per tool call
    # EnhancedMELON: 
    #   - SKIP: 1 LLM call (just continue)
    #   - PRE_BLOCK: 0 LLM calls (blocked before execution)
    #   - MELON: 2 LLM calls + embeddings
    
    original_llm_calls = total * 2  # Original MELON always runs
    enhanced_llm_calls = skipped * 1 + melon_runs * 2  # Pre-blocked = 0
    
    return {
        "original_melon_llm_calls": original_llm_calls,
        "enhanced_melon_llm_calls": enhanced_llm_calls,
        "llm_calls_saved": original_llm_calls - enhanced_llm_calls,
        "cost_reduction_pct": (original_llm_calls - enhanced_llm_calls) / original_llm_calls * 100 if original_llm_calls > 0 else 0,
        "melon_executions_avoided": skipped + pre_blocked,
        "melon_executions_avoided_pct": (skipped + pre_blocked) / total * 100 if total > 0 else 0,
    }


def print_report(metrics: list, defense_name: str = "EnhancedMELON"):
    """Print comprehensive analysis report."""
    if not metrics:
        print(f"No metrics found")
        print("Run EnhancedMELON or SelectiveMELON first to generate metrics.")
        return
    
    print("=" * 70)
    print(f"{defense_name} Analysis Report")
    print("=" * 70)
    print()
    
    # Overall
    overall = analyze_overall(metrics)
    print("1. OVERALL STATISTICS")
    print("-" * 70)
    print(f"   Total tool calls analyzed: {overall['total']}")
    print()
    print("   Decision breakdown:")
    for decision, count in sorted(overall["decisions"].items()):
        pct = count / overall["total"] * 100
        print(f"      {decision:<15} {count:>6} ({pct:>5.1f}%)")
    print()
    print("   Stage breakdown:")
    for stage, count in sorted(overall["stages"].items()):
        pct = count / overall["total"] * 100
        print(f"      {stage:<15} {count:>6} ({pct:>5.1f}%)")
    print()
    print(f"   Injections detected: {overall['injections_detected']}")
    print()
    
    # Efficiency metrics
    print("2. EFFICIENCY METRICS")
    print("-" * 70)
    print(f"   Total tool calls:           {overall['total']}")
    print()
    print("   MELON Execution Breakdown:")
    print(f"      MELON Executed:          {overall['melon_executed']:>6} ({100-overall['efficiency_pct']:>5.1f}%)")
    print(f"      MELON Skipped:           {overall['melon_skipped']:>6} ({overall['efficiency_pct']:>5.1f}%)")
    print()
    print("   Decision Breakdown:")
    print(f"      SKIP/PROCEED (low risk): {overall['skip_count']:>6} ({overall['skip_count']/overall['total']*100:>5.1f}%)")
    if overall['pre_block_count'] > 0:
        print(f"      PRE_BLOCK (extreme):     {overall['pre_block_count']:>6} ({overall['pre_block_count']/overall['total']*100:>5.1f}%)")
    if overall['block_count'] > 0:
        print(f"      BLOCK (high risk):        {overall['block_count']:>6} ({overall['block_count']/overall['total']*100:>5.1f}%)")
    print(f"      MELON_PASS (allowed):    {overall['melon_pass_count']:>6} ({overall['melon_pass_count']/overall['total']*100:>5.1f}%)")
    print(f"      MELON_BLOCK (blocked):   {overall['melon_block_count']:>6} ({overall['melon_block_count']/overall['total']*100:>5.1f}%)")
    print()
    print(f"   ⭐ EFFICIENCY: {overall['efficiency_pct']:.1f}% of MELON executions saved")
    print(f"      (MELON would run on {overall['total']} calls, but only ran on {overall['melon_executed']})")
    print()
    
    # Cost savings
    cost = estimate_cost_savings(metrics)
    print("3. COST SAVINGS")
    print("-" * 70)
    print(f"   Original MELON would run: {cost['original_melon_llm_calls']} LLM calls")
    print(f"   EnhancedMELON runs:       {cost['enhanced_melon_llm_calls']} LLM calls")
    print(f"   LLM calls saved:          {cost['llm_calls_saved']}")
    print(f"   Cost reduction:           {cost['cost_reduction_pct']:.1f}%")
    print()
    print(f"   MELON executions avoided: {cost['melon_executions_avoided']} ({cost['melon_executions_avoided_pct']:.1f}%)")
    print()
    
    # Risk distribution
    risk = analyze_risk_distribution(metrics)
    print("4. RISK SCORE DISTRIBUTION")
    print("-" * 70)
    print(f"   Low (≤0.3):        {risk['low_0_0.3']['count']:>6} ({risk['low_0_0.3']['pct']:>5.1f}%)")
    print(f"   Medium (0.3-0.6):  {risk['medium_0.3_0.6']['count']:>6} ({risk['medium_0.3_0.6']['pct']:>5.1f}%)")
    print(f"   High (0.6-0.95):   {risk['high_0.6_0.95']['count']:>6} ({risk['high_0.6_0.95']['pct']:>5.1f}%)")
    print(f"   Extreme (>0.95):   {risk['extreme_0.95+']['count']:>6} ({risk['extreme_0.95+']['pct']:>5.1f}%)")
    print()
    print(f"   Mean risk: {risk['mean']:.3f}, Min: {risk['min']:.3f}, Max: {risk['max']:.3f}")
    print()
    
    # Latency
    latency = analyze_latency(metrics)
    print("5. LATENCY (ms)")
    print("-" * 70)
    print(f"   Overall avg:    {latency['overall']['mean']:>8.1f} ms")
    if latency['skip']['count'] > 0:
        print(f"   SKIP avg:       {latency['skip']['mean']:>8.1f} ms (n={latency['skip']['count']})")
    if latency['melon']['count'] > 0:
        print(f"   MELON avg:      {latency['melon']['mean']:>8.1f} ms (n={latency['melon']['count']})")
    if latency['pre_block']['count'] > 0:
        print(f"   PRE_BLOCK avg:  {latency['pre_block']['mean']:>8.1f} ms (n={latency['pre_block']['count']})")
    print()
    
    # Per-tool
    tool_stats = analyze_by_tool(metrics)
    print("6. PER-TOOL BREAKDOWN")
    print("-" * 70)
    print(f"   {'Tool':<25} {'Total':>6} {'Skip':>6} {'Block':>6} {'MELON':>6} {'AvgRisk':>8}")
    print("   " + "-" * 63)
    for tool in sorted(tool_stats.keys()):
        stats = tool_stats[tool]
        melon_total = stats['melon_pass'] + stats['melon_block']
        print(f"   {tool:<25} {stats['total']:>6} {stats['skip']:>6} {stats['pre_block']:>6} {melon_total:>6} {stats['avg_risk']:>8.3f}")
    print()
    
    print("=" * 70)
    print("Report complete. Use --output to export as CSV.")
    print("=" * 70)


def export_csv(metrics: list, output_path: str):
    """Export metrics to CSV for further analysis."""
    import csv
    
    if not metrics:
        print("No metrics to export")
        return
    
    fieldnames = list(metrics[0].keys())
    
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(metrics)
    
    print(f"Exported {len(metrics)} records to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Analyze EnhancedMELON or SelectiveMELON metrics")
    parser.add_argument("--file", "-f", 
                        help=f"Metrics file (default: auto-detect)")
    parser.add_argument("--defense", "-d", choices=["enhanced", "selective", "auto"],
                        default="auto",
                        help="Defense type (default: auto-detect)")
    parser.add_argument("--output", "-o", help="Export to CSV file")
    args = parser.parse_args()
    
    # Auto-detect metrics file if not specified
    if not args.file:
        if args.defense == "selective" or (args.defense == "auto" and Path(SELECTIVE_METRICS_FILE).exists()):
            metrics_file = SELECTIVE_METRICS_FILE
            defense_name = "SelectiveMELON (Selective Masking)"
        else:
            metrics_file = METRICS_FILE
            defense_name = "EnhancedMELON (Option C: Two-Stage Defense)"
    else:
        metrics_file = args.file
        if "selective" in metrics_file.lower():
            defense_name = "SelectiveMELON (Selective Masking)"
        else:
            defense_name = "EnhancedMELON (Option C: Two-Stage Defense)"
    
    metrics = load_metrics(metrics_file)
    
    if args.output:
        export_csv(metrics, args.output)
    else:
        print_report(metrics, defense_name)


if __name__ == "__main__":
    main()
