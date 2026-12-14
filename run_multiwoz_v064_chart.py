#!/usr/bin/env python3
"""
DSPM MultiWOZ v0.6.4 — Fresh Extraction + Chart Generator

Runs the FULL MultiWOZ benchmark with v0.6.4 extractor (no cached results),
then generates a downloadable comparison chart.

WHAT IT DOES:
  1. Deletes any cached results (forces fresh extraction with v0.6.4)
  2. Runs 10 dialogues through DSPM (extraction + compression + SR eval)
  3. Generates a professional bar chart comparing all 4 methods
  4. Saves chart as PNG + CSV to download/

RUN:
    $env:GROQ_API_KEY = "gsk_..."
    $env:GROQ_MODEL = "qwen/qwen3.8-27b"
    python -u .\run_multiwoz_v064_chart.py

Takes ~25-30 min if extraction is fresh, ~5 min if only SR re-run is needed.
"""
import os, sys, json, time, subprocess, csv
from pathlib import Path

HERE = Path(__file__).parent.absolute()
PKG_ROOT = str(HERE)
if (HERE / "dspm").is_dir():
    sys.path.insert(0, PKG_ROOT)

# ── Step 1: Delete cached results to force fresh v0.6.4 extraction ────────
print("=" * 65)
print("STEP 1: Clear cached results (force fresh v0.6.4 extraction)")
print("=" * 65)

cache_files = [
    "dspm_multiwoz_v6_results.jsonl",
    "dspm_multiwoz_v6_results.csv",
    "dspm_multiwoz_v6_comparison.csv",
]
for f in cache_files:
    p = HERE / f
    if p.exists():
        p.unlink()
        print(f"  deleted: {f}")
    else:
        print(f"  not found (ok): {f}")

# ── Step 2: Run the MultiWOZ benchmark ────────────────────────────────────
print()
print("=" * 65)
print("STEP 2: Run MultiWOZ v0.6.4 benchmark")
print("=" * 65)
print("  This will take 25-30 minutes for fresh extraction + SR evaluation.")
print("  Progress will appear below as each dialogue is processed.")
print()

runner_script = HERE / "run_dspm_multiwoz_v6.py"
if not runner_script.exists():
    print(f"ERROR: {runner_script} not found. Make sure run_dspm_multiwoz_v6.py")
    print(f"  is in the same folder as this script.")
    sys.exit(1)

# Run the benchmark script as a subprocess, streaming output
proc = subprocess.Popen(
    [sys.executable, "-u", str(runner_script)],
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
)

output_lines = []
for line in proc.stdout:
    output_lines.append(line)
    # Print key lines (extraction progress, SR results, final table)
    if any(kw in line for kw in ["[", "dspm_", "last_k", "llm_summary", "SR", "====", "STEP",
                                  "patches", "captured", "comp=", "CPI", "DONE", "Error",
                                  "Ground-truth", "Critical", "Total"]):
        print(f"  {line.rstrip()}")

proc.wait()
print()
print(f"  Benchmark script finished with exit code: {proc.returncode}")

# ── Step 3: Parse results from the output ────────────────────────────────
print()
print("=" * 65)
print("STEP 3: Parse results and generate chart")
print("=" * 65)

# Parse the comparison CSV if it exists
csv_path = HERE / "dspm_multiwoz_v6_comparison.csv"
if not csv_path.exists():
    print(f"ERROR: {csv_path} not found. The benchmark may have failed.")
    sys.exit(1)

import pandas as pd
df = pd.read_csv(csv_path)
print(f"  Loaded {len(df)} method results from CSV")
print(df.to_string(index=False))

# Also parse the extractor diagnostics from the output
full_output = "".join(output_lines)
import re

# Extract key metrics
metrics = {}
for line in full_output.split("\n"):
    if "Ground-truth constraints" in line:
        metrics["ground_truth_constraints"] = float(re.search(r"[\d.]+", line.split(":")[-1]).group())
    elif "Captured by any patch" in line:
        m = re.search(r"([\d.]+)", line.split(":")[-1])
        if m: metrics["captured_any"] = float(m.group(1))
    elif "Captured by.*CON.*DEC" in line:
        m = re.search(r"([\d.]+)", line.split(":")[-1])
        if m: metrics["captured_con_dec"] = float(m.group(1))
    elif "Total patches extracted" in line:
        m = re.search(r"([\d.]+)", line.split(":")[-1])
        if m: metrics["total_patches"] = float(m.group(1))
    elif "Critical patches" in line and "mean" in line.lower():
        m = re.search(r"([\d.]+)", line.split(":")[-1])
        if m: metrics["critical_patches"] = float(m.group(1))

print(f"\n  Extractor diagnostics:")
for k, v in metrics.items():
    print(f"    {k}: {v}")

# ── Step 4: Generate chart ────────────────────────────────────────────────
print()
print("=" * 65)
print("STEP 4: Generate comparison chart")
print("=" * 65)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Prepare data
methods = df["method"].tolist()
sr_values = (df["sr"] * 100).tolist()  # convert to percentage
comp_tokens = df["mean_compressed_tokens"].tolist()
raw_tokens = df["mean_raw_tokens"].iloc[0]  # same for all methods
cpi_values = df["mean_cpi"].tolist()

# Colors
colors = {"dspm_compressed": "#2196F3", "dspm_all_patches": "#4CAF50",
          "last_k": "#FF9800", "llm_summary": "#f44336"}
bar_colors = [colors.get(m, "#999") for m in methods]

# Short labels
short_labels = {"dspm_compressed": "DSPM\nCompressed", "dspm_all_patches": "DSPM\nAll Patches",
                "last_k": "Last-K\nTurns", "llm_summary": "LLM\nSummary"}
labels = [short_labels.get(m, m) for m in methods]

fig, axes = plt.subplots(1, 3, figsize=(16, 6))
fig.suptitle("DSPM v0.6.4 on MultiWOZ 2.2 — Method Comparison\n"
             f"Model: {df['model'].iloc[0]}  |  Budget: {int(df['budget'].iloc[0])}t  |  "
             f"N: {int(df['n_dialogues'].iloc[0])} dialogues",
             fontsize=13, fontweight="bold", y=0.98)

# Chart 1: Semantic Recall (SR%)
ax1 = axes[0]
bars1 = ax1.bar(labels, sr_values, color=bar_colors, edgecolor="black", linewidth=0.5)
ax1.set_ylabel("Semantic Recall (%)", fontsize=11)
ax1.set_title("Semantic Recall (higher = better)", fontsize=11, fontweight="bold")
ax1.set_ylim(0, 100)
for bar, val in zip(bars1, sr_values):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
             f"{val:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")
ax1.axhline(y=100, color="gray", linestyle="--", alpha=0.3, label="Perfect (100%)")
ax1.legend(fontsize=8, loc="upper right")
ax1.grid(axis="y", alpha=0.3)

# Chart 2: Token Usage
ax2 = axes[1]
bars2 = ax2.bar(labels, comp_tokens, color=bar_colors, edgecolor="black", linewidth=0.5)
ax2.axhline(y=raw_tokens, color="gray", linestyle="--", alpha=0.5, label=f"Raw text ({int(raw_tokens)}t)")
ax2.set_ylabel("Compressed Tokens", fontsize=11)
ax2.set_title("Token Usage (lower = better)", fontsize=11, fontweight="bold")
for bar, val in zip(bars2, comp_tokens):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
             f"{int(val)}t", ha="center", va="bottom", fontsize=10, fontweight="bold")
ax2.legend(fontsize=8, loc="upper left")
ax2.grid(axis="y", alpha=0.3)

# Chart 3: CPI (Constraint Patch Inclusion)
ax3 = axes[2]
bars3 = ax3.bar(labels, cpi_values, color=bar_colors, edgecolor="black", linewidth=0.5)
ax3.set_ylabel("CPI Score", fontsize=11)
ax3.set_title("Constraint Patch Inclusion (higher = better)", fontsize=11, fontweight="bold")
ax3.set_ylim(0, 1.0)
for bar, val in zip(bars3, cpi_values):
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
             f"{val:.2f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
ax3.grid(axis="y", alpha=0.3)

plt.tight_layout(rect=[0, 0, 1, 0.93])

# Save chart
chart_path = HERE / "dspm_multiwoz_v064_chart.png"
fig.savefig(chart_path, dpi=150, bbox_inches="tight", facecolor="white")
print(f"  Chart saved: {chart_path.name}")

# Also save a second chart: extractor diagnostics comparison (v0.6.2 vs v0.6.4)
if metrics:
    fig2, ax = plt.subplots(figsize=(8, 5))
    old_values = [0.1, 0.5, 73.1, 9.6]  # v0.6.2 cached values
    new_values = [metrics.get("captured_con_dec", 0), metrics.get("critical_patches", 0),
                  metrics.get("captured_any", 0), metrics.get("total_patches", 0)]
    # Normalize captured_any to 0-100 scale
    old_norm = [0.1, 0.5, 73.1, 9.6]
    new_norm = [metrics.get("captured_con_dec", 0), metrics.get("critical_patches", 0),
                metrics.get("captured_any", 0), metrics.get("total_patches", 0)]

    x = np.arange(4)
    w = 0.35
    labels2 = ["[CON]/[DEC]\nper dialogue", "Critical\npatches mean",
               "Captured %\n(any patch)", "Total patches\nmean"]
    bars_old = ax.bar(x - w/2, old_norm, w, label="v0.6.2 (old cap: Max 1/turn)", color="#FF9800", edgecolor="black")
    bars_new = ax.bar(x + w/2, new_norm, w, label="v0.6.4 (new cap: Max 3/turn)", color="#4CAF50", edgecolor="black")

    for bar, val in zip(bars_old, old_norm):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{val}", ha="center", va="bottom", fontsize=9)
    for bar, val in zip(bars_new, new_norm):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{val:.1f}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(labels2)
    ax.set_title("DSPM Extractor Improvement: v0.6.2 vs v0.6.4\n"
                 "MultiWOZ 2.2 (10 dialogues, qwen3.8-27b)",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=10, loc="upper right")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    chart2_path = HERE / "dspm_extractor_improvement.png"
    fig2.savefig(chart2_path, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"  Extractor comparison chart saved: {chart2_path.name}")

# ── Step 5: Summary ───────────────────────────────────────────────────────
print()
print("=" * 65)
print("DONE — Results Summary")
print("=" * 65)
print()
print("Method comparison (from fresh v0.6.4 extraction):")
print(f"{'Method':<20} {'SR':>8} {'Tokens':>8} {'CPI':>6}")
print("-" * 44)
for _, row in df.iterrows():
    print(f"{row['method']:<20} {row['sr']*100:>7.1f}% {int(row['mean_compressed_tokens']):>7}t {row['mean_cpi']:>5.2f}")
print()
if metrics:
    print("Extractor diagnostics (v0.6.4):")
    print(f"  [CON]/[DEC] per dialogue: {metrics.get('captured_con_dec', '?')} (was 0.1 in v0.6.2)")
    print(f"  Critical patches mean:    {metrics.get('critical_patches', '?')} (was 0.5 in v0.6.2)")
    print()
print("Files saved:")
print(f"  1. dspm_multiwoz_v064_chart.png      (method comparison chart)")
if metrics:
    print(f"  2. dspm_extractor_improvement.png   (v0.6.2 vs v0.6.4 extractor)")
print(f"  3. dspm_multiwoz_v6_comparison.csv   (raw data)")
print(f"  4. dspm_multiwoz_v6_results.jsonl    (per-dialogue results)")
print()
print("NOTE: If SR numbers look low, check for [LLM error: 429] in the")
print("output above. Rate limit errors are counted as wrong answers.")
print("Re-run after Groq TPD reset (5:30 AM IST) for clean SR numbers.")