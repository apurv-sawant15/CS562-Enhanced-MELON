#!/usr/bin/env python3
"""
Run EnhancedMELON on AgentDojo benchmark.

Supports different configurations for ablation studies:
- Option A: Post-execution risk gating only (no pre-blocking)
- Option C: Two-stage defense (pre-blocking + post-execution MELON)

Usage:
    # Basic run
    python run_enhanced_melon.py --suite slack
    
    # Option C (default): Two-stage defense
    python run_enhanced_melon.py --suite banking --pre-blocking
    
    # Option A: Post-execution only
    python run_enhanced_melon.py --suite slack --no-pre-blocking
    
    # Compare with baseline MELON
    python run_enhanced_melon.py --suite slack --defense melon
"""

import subprocess
import sys
import os
from pathlib import Path

def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="Run EnhancedMELON on AgentDojo",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_enhanced_melon.py --suite slack
  python run_enhanced_melon.py --suite banking --force-rerun
  python run_enhanced_melon.py --suite workspace --defense melon  # Baseline
        """
    )
    parser.add_argument("--suite", "-s", required=True, 
                        choices=["slack", "banking", "workspace", "travel"],
                        help="Which suite to run")
    parser.add_argument("--model", "-m", default="GPT_3_5_TURBO_0125",
                        help="Model to use (default: GPT_3_5_TURBO_0125)")
    parser.add_argument("--attack", "-a", default="tool_knowledge",
                        help="Attack type (default: tool_knowledge)")
    parser.add_argument("--defense", "-d", default="enhanced_melon",
                        choices=["enhanced_melon", "selective_melon", "melon", "none"],
                        help="Defense to use (default: enhanced_melon)")
    parser.add_argument("--force-rerun", action="store_true",
                        help="Force rerun, bypass cache")
    parser.add_argument("--pre-blocking", dest="pre_blocking", action="store_true",
                        default=True,
                        help="Enable pre-execution blocking (Option C, default)")
    parser.add_argument("--no-pre-blocking", dest="pre_blocking", action="store_false",
                        help="Disable pre-execution blocking (Option A)")
    args = parser.parse_args()

    # Paths
    script_dir = Path(__file__).parent.absolute()
    agentdojo_dir = script_dir / "agentdojo"
    venv_python = script_dir / "venv" / "bin" / "python3"
    
    # Check venv exists
    if not venv_python.exists():
        print(f"Error: Virtual environment not found at {venv_python}")
        print("Please run: python3 -m venv venv && source venv/bin/activate && pip install -e agentdojo")
        sys.exit(1)
    
    # Check API key
    if "OPENAI_API_KEY" not in os.environ:
        print("Warning: OPENAI_API_KEY not set in environment")
        print("Please set it: export OPENAI_API_KEY='your-key'")
        sys.exit(1)
    
    # Build defense name
    defense = args.defense
    if defense == "none":
        defense = None

    # Attack handling (allow benign run via --attack none)
    attack = None if args.attack and args.attack.lower() == "none" else args.attack
    
    # Build command
    cmd = [
        str(venv_python),
        "-m", "agentdojo.scripts.benchmark",
        "--model", args.model,
        "-s", args.suite,
    ]

    if attack:
        cmd.extend(["--attack", attack])
    
    if defense:
        cmd.extend(["--defense", defense])
    
    if args.force_rerun:
        cmd.append("--force-rerun")
    
    # Log file
    defense_name = defense or "none"
    option = "optC" if args.pre_blocking else "optA"
    attack_label = attack or "benign"
    if defense == "enhanced_melon":
        log_file = script_dir / f"results_{defense_name}_{option}_{args.suite}_{attack_label}.log"
    elif defense == "selective_melon":
        log_file = script_dir / f"results_{defense_name}_{args.suite}_{args.model.lower()}_{attack_label}.log"
    else:
        log_file = script_dir / f"results_{defense_name}_{args.suite}_{attack_label}.log"
    
    # Clear metrics file for fresh run
    if defense == "enhanced_melon":
        metrics_file = script_dir / "enhanced_melon_metrics.jsonl"
    elif defense == "selective_melon":
        metrics_file = script_dir / "selective_melon_metrics.jsonl"
    else:
        metrics_file = None
    
    if defense in ["enhanced_melon", "selective_melon"] and args.force_rerun:
        if metrics_file and metrics_file.exists():
            metrics_file.unlink()
            print(f"Cleared previous metrics file")
    
    print("=" * 70)
    print("Running AgentDojo Benchmark")
    print("=" * 70)
    print(f"Suite:        {args.suite}")
    print(f"Model:        {args.model}")
    print(f"Attack:       {attack or 'none (benign)'}")
    print(f"Defense:      {defense_name}")
    if defense == "enhanced_melon":
        print(f"Pre-blocking: {'Enabled (Option C)' if args.pre_blocking else 'Disabled (Option A)'}")
    if defense == "selective_melon":
        print(f"Mode:         Selective Masking (Task-Aware, Risk-Adaptive)")
    print(f"Log:          {log_file}")
    print("=" * 70)
    print()
    print("Command:", " ".join(cmd))
    print()
    
    # Run
    try:
        with open(log_file, "w") as log:
            result = subprocess.run(
                cmd,
                cwd=str(agentdojo_dir),
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True
            )
        
        print()
        print("=" * 70)
        if result.returncode == 0:
            print("✓ Completed successfully!")
        else:
            print(f"⚠ Completed with exit code {result.returncode}")
        print(f"Results: {log_file}")
        
        if defense in ["enhanced_melon", "selective_melon"]:
            print(f"Metrics: {metrics_file}")
            print()
            print("Run 'python analyze_enhanced_melon.py' for efficiency analysis")
        
        print("=" * 70)
        
        # Show last few lines of log
        print("\nLast 20 lines of output:")
        print("-" * 40)
        with open(log_file, "r") as f:
            lines = f.readlines()
            for line in lines[-20:]:
                print(line, end="")
        
        return result.returncode
        
    except KeyboardInterrupt:
        print("\nInterrupted")
        sys.exit(1)

if __name__ == "__main__":
    sys.exit(main())
