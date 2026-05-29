# ============================================================
#   evaluator.py — Scores Responses & Generates Charts
#   AI Prompt Optimization Assistant
#   By: Jagriti Kumari | github.com/krijagriti30
# ============================================================

import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend (works on all systems)
import seaborn as sns
from utils import (
    keyword_match_score,
    coherence_score,
    hallucination_score,
    length_score,
    save_to_csv,
    save_to_json_log
)

# Chart output folder
CHARTS_DIR = "results/charts"
os.makedirs(CHARTS_DIR, exist_ok=True)

# Seaborn theme
sns.set_theme(style="whitegrid", palette="Blues_d")


# ── EVALUATE ONE RESULT ─────────────────────────────────────
def evaluate_result(result: dict) -> dict:
    """
    Score a single prompt result across all metrics.
    
    Returns the result dict with added metric fields.
    """
    response = result.get("response", "")
    expected = result.get("expected_answer", "")
    
    # Skip errored responses
    if response.startswith("ERROR"):
        result.update({
            "keyword_match":    0.0,
            "coherence":        0.0,
            "hallucination":    0.0,
            "response_length":  0,
            "overall_score":    0.0
        })
        return result
    
    # Calculate all metrics
    kw    = keyword_match_score(response, expected)
    coh   = coherence_score(response)
    hall  = hallucination_score(response, expected)
    rlen  = length_score(response)
    
    # Weighted overall score (out of 100)
    overall = round(
        (kw * 35) +      # Keyword match — 35%
        (coh * 35) +     # Coherence     — 35%
        (hall * 30),     # Hallucination — 30%
        1
    )
    
    result.update({
        "keyword_match":   kw,
        "coherence":       coh,
        "hallucination":   hall,
        "response_length": rlen,
        "overall_score":   overall
    })
    return result


# ── EVALUATE ALL RESULTS ────────────────────────────────────
def evaluate_all(results: list) -> list:
    """Evaluate and score all results. Also saves to CSV and JSON."""
    evaluated = [evaluate_result(r) for r in results]
    
    # Save outputs
    save_to_csv(evaluated, "results/outputs.csv")
    for r in evaluated:
        save_to_json_log(r)
    
    # Save metrics summary
    metrics = [{
        "technique":       r["technique_label"],
        "overall_score":   r["overall_score"],
        "keyword_match":   r["keyword_match"],
        "coherence":       r["coherence"],
        "hallucination":   r["hallucination"],
        "response_length": r["response_length"],
        "latency_sec":     r["latency_sec"],
        "tokens_used":     r["tokens_used"],
    } for r in evaluated]
    
    save_to_csv(metrics, "results/metrics.csv")
    return evaluated


# ── CHART 1: OVERALL SCORE BAR ──────────────────────────────
def chart_overall_scores(evaluated: list) -> str:
    """Bar chart comparing overall scores per technique."""
    df = pd.DataFrame(evaluated)
    avg = df.groupby("technique_label")["overall_score"].mean().reset_index()
    avg = avg.sort_values("overall_score", ascending=False)
    
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(
        avg["technique_label"],
        avg["overall_score"],
        color=sns.color_palette("Blues_d", len(avg)),
        edgecolor="white",
        linewidth=1.2
    )
    
    # Add value labels on bars
    for bar in bars:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            f"{bar.get_height():.1f}",
            ha="center", va="bottom", fontsize=10, fontweight="bold"
        )
    
    ax.set_title("Overall Score by Prompt Technique", fontsize=14, fontweight="bold", pad=15)
    ax.set_ylabel("Overall Score (0–100)", fontsize=11)
    ax.set_xlabel("Technique", fontsize=11)
    ax.set_ylim(0, 105)
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    
    path = f"{CHARTS_DIR}/overall_scores.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path


# ── CHART 2: METRICS HEATMAP ────────────────────────────────
def chart_metrics_heatmap(evaluated: list) -> str:
    """Heatmap showing all metrics per technique."""
    df = pd.DataFrame(evaluated)
    metrics_cols = ["keyword_match", "coherence", "hallucination"]
    
    avg = df.groupby("technique_label")[metrics_cols].mean()
    
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.heatmap(
        avg,
        annot=True,
        fmt=".2f",
        cmap="YlOrRd",
        linewidths=0.5,
        ax=ax,
        vmin=0, vmax=1
    )
    ax.set_title("Metric Comparison Heatmap", fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("Metric", fontsize=11)
    ax.set_ylabel("Technique", fontsize=11)
    plt.tight_layout()
    
    path = f"{CHARTS_DIR}/metrics_heatmap.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path


# ── CHART 3: LATENCY COMPARISON ─────────────────────────────
def chart_latency(evaluated: list) -> str:
    """Bar chart showing average response latency per technique."""
    df = pd.DataFrame(evaluated)
    avg = df.groupby("technique_label")["latency_sec"].mean().reset_index()
    avg = avg.sort_values("latency_sec")
    
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(
        data=avg,
        x="technique_label",
        y="latency_sec",
        palette="rocket_r",
        ax=ax
    )
    ax.set_title("Average Response Latency by Technique", fontsize=14, fontweight="bold", pad=15)
    ax.set_ylabel("Latency (seconds)", fontsize=11)
    ax.set_xlabel("Technique", fontsize=11)
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    
    path = f"{CHARTS_DIR}/latency.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path


# ── CHART 4: HALLUCINATION RISK ─────────────────────────────
def chart_hallucination(evaluated: list) -> str:
    """Bar chart showing hallucination risk (lower = worse)."""
    df = pd.DataFrame(evaluated)
    avg = df.groupby("technique_label")["hallucination"].mean().reset_index()
    avg["risk"] = 1 - avg["hallucination"]  # Invert: higher = more risky
    avg = avg.sort_values("risk", ascending=False)
    
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ["#d62728" if r > 0.5 else "#2ca02c" for r in avg["risk"]]
    ax.bar(avg["technique_label"], avg["risk"], color=colors, edgecolor="white")
    ax.set_title("Hallucination Risk by Technique\n(Lower is Better)", fontsize=14, fontweight="bold", pad=15)
    ax.set_ylabel("Hallucination Risk Score", fontsize=11)
    ax.set_xlabel("Technique", fontsize=11)
    ax.set_ylim(0, 1)
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    
    path = f"{CHARTS_DIR}/hallucination_risk.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path


# ── GENERATE ALL CHARTS ─────────────────────────────────────
def generate_all_charts(evaluated: list) -> list:
    """Generate all 4 charts and return their file paths."""
    paths = []
    try: paths.append(chart_overall_scores(evaluated))
    except Exception as e: print(f"Chart 1 error: {e}")
    try: paths.append(chart_metrics_heatmap(evaluated))
    except Exception as e: print(f"Chart 2 error: {e}")
    try: paths.append(chart_latency(evaluated))
    except Exception as e: print(f"Chart 3 error: {e}")
    try: paths.append(chart_hallucination(evaluated))
    except Exception as e: print(f"Chart 4 error: {e}")
    return paths


# ── RANKING TABLE ───────────────────────────────────────────
def get_ranking_table(evaluated: list) -> pd.DataFrame:
    """Return a ranked summary DataFrame."""
    df = pd.DataFrame(evaluated)
    
    summary = df.groupby("technique_label").agg(
        Avg_Score      =("overall_score",   "mean"),
        Keyword_Match  =("keyword_match",   "mean"),
        Coherence      =("coherence",       "mean"),
        Hallucination  =("hallucination",   "mean"),
        Avg_Latency_sec=("latency_sec",     "mean"),
        Avg_Tokens     =("tokens_used",     "mean"),
    ).round(2).reset_index()
    
    summary = summary.sort_values("Avg_Score", ascending=False)
    summary.insert(0, "Rank", range(1, len(summary) + 1))
    
    return summary
