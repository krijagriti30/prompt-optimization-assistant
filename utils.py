# ============================================================
#   utils.py — Helper Functions
#   AI Prompt Optimization Assistant
#   By: Jagriti Kumari | github.com/krijagriti30
# ============================================================

import os
import json
import csv
import time
import re
from datetime import datetime


# ── LOAD PROMPT TEMPLATE ────────────────────────────────────
def load_prompt_template(category: str, technique: str) -> str:
    """
    Load a prompt template from the prompts/ folder.
    
    Args:
        category: 'summarization', 'coding', or 'reasoning'
        technique: 'zero_shot', 'few_shot', etc.
    
    Returns:
        The prompt template string
    """
    filepath = f"prompts/{category}.txt"
    
    if not os.path.exists(filepath):
        return "{input}"  # fallback
    
    with open(filepath, "r") as f:
        content = f.read()
    
    # Parse sections like [zero_shot] ... [few_shot]
    pattern = rf"\[{technique}\](.*?)(?=\[|\Z)"
    match = re.search(pattern, content, re.DOTALL)
    
    if match:
        return match.group(1).strip()
    return "{input}"


# ── INJECT INPUT INTO TEMPLATE ──────────────────────────────
def build_prompt(template: str, user_input: str) -> str:
    """Replace {input} placeholder with actual user input."""
    return template.replace("{input}", user_input)


# ── SCORE: KEYWORD MATCH ────────────────────────────────────
def keyword_match_score(response: str, expected: str) -> float:
    """
    Check how many keywords from expected answer appear in response.
    Returns a score from 0.0 to 1.0
    """
    if not expected or not response:
        return 0.0
    
    # Clean and split into keywords (ignore short words)
    expected_words = set(
        w.lower().strip(".,!?") 
        for w in expected.split() 
        if len(w) > 3
    )
    response_lower = response.lower()
    
    if not expected_words:
        return 0.5
    
    matches = sum(1 for w in expected_words if w in response_lower)
    return round(matches / len(expected_words), 2)


# ── SCORE: COHERENCE ────────────────────────────────────────
def coherence_score(response: str) -> float:
    """
    Simple coherence check based on:
    - Has complete sentences
    - Reasonable length
    - Not repetitive
    Returns 0.0 to 1.0
    """
    if not response or len(response) < 10:
        return 0.1
    
    score = 0.0
    words = response.split()
    sentences = response.split(".")
    
    # Length check (ideal: 20-200 words)
    if 20 <= len(words) <= 200:
        score += 0.4
    elif 10 <= len(words) < 20:
        score += 0.2
    elif len(words) > 200:
        score += 0.3
    
    # Has multiple sentences
    if len(sentences) >= 2:
        score += 0.3
    else:
        score += 0.1
    
    # Not too repetitive (unique word ratio)
    unique_ratio = len(set(words)) / len(words) if words else 0
    score += unique_ratio * 0.3
    
    return round(min(score, 1.0), 2)


# ── SCORE: HALLUCINATION DETECTION ─────────────────────────
def hallucination_score(response: str, expected: str) -> float:
    """
    Estimate hallucination risk.
    Lower score = higher hallucination risk.
    Returns 0.0 to 1.0 (1.0 = likely accurate)
    """
    if not response:
        return 0.0
    
    # Red flags that suggest hallucination
    red_flags = [
        "i'm not sure but",
        "i think maybe",
        "it might be",
        "possibly",
        "i cannot verify",
        "i don't have information",
    ]
    
    response_lower = response.lower()
    flag_count = sum(1 for flag in red_flags if flag in response_lower)
    
    # Keyword overlap with expected
    overlap = keyword_match_score(response, expected)
    
    # Base score from overlap, penalize red flags
    score = 0.5 + (overlap * 0.5) - (flag_count * 0.1)
    return round(max(0.0, min(score, 1.0)), 2)


# ── SCORE: RESPONSE LENGTH ──────────────────────────────────
def length_score(response: str) -> int:
    """Return word count of response."""
    return len(response.split()) if response else 0


# ── SAVE TO CSV ─────────────────────────────────────────────
def save_to_csv(data: list, filepath: str):
    """
    Save a list of dicts to a CSV file.
    Creates the file if it doesn't exist.
    """
    if not data:
        return
    
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    fieldnames = data[0].keys()
    file_exists = os.path.exists(filepath)
    
    with open(filepath, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerows(data)


# ── SAVE TO JSON LOG ────────────────────────────────────────
def save_to_json_log(data: dict, filepath: str = "results/log.json"):
    """Append a result entry to a JSON log file."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    logs = []
    if os.path.exists(filepath):
        with open(filepath, "r") as f:
            try:
                logs = json.load(f)
            except json.JSONDecodeError:
                logs = []
    
    logs.append(data)
    
    with open(filepath, "w") as f:
        json.dump(logs, f, indent=4)


# ── TIMESTAMP ───────────────────────────────────────────────
def get_timestamp() -> str:
    """Return current timestamp as string."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# ── LOAD CSV DATASET ────────────────────────────────────────
def load_dataset(filepath: str = "datasets/test_questions.csv") -> list:
    """Load test questions from CSV and return as list of dicts."""
    if not os.path.exists(filepath):
        return []
    
    rows = []
    with open(filepath, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


# ── CLEAR RESULTS ───────────────────────────────────────────
def clear_results():
    """Clear previous result files."""
    for filepath in ["results/outputs.csv", "results/metrics.csv", "results/log.json"]:
        if os.path.exists(filepath):
            os.remove(filepath)
