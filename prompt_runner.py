# ============================================================
#   prompt_runner.py — Runs Prompts Against Groq API (FREE)
#   AI Prompt Optimization Assistant
# ============================================================

import time
import os
from groq import Groq
from dotenv import load_dotenv
from utils import load_prompt_template, build_prompt, get_timestamp

# Load environment variables
load_dotenv()

# ============================================================
# PROMPT TECHNIQUES
# ============================================================

TECHNIQUES = [
    "zero_shot",
    "few_shot",
    "chain_of_thought",
    "role_prompting",
    "structured_prompting"
]

TECHNIQUE_LABELS = {
    "zero_shot": "Zero-Shot",
    "few_shot": "Few-Shot",
    "chain_of_thought": "Chain-of-Thought",
    "role_prompting": "Role Prompting",
    "structured_prompting": "Structured Prompting"
}

# ============================================================
# UPDATED WORKING GROQ MODELS
# ============================================================

GROQ_MODELS = {
    "llama-3.1-8b-instant": "Llama 3.1 8B Instant",
    "llama-3.3-70b-versatile": "Llama 3.3 70B Versatile",
    "mixtral-8x7b-32768": "Mixtral 8x7B",
    "gemma2-9b-it": "Gemma 2 9B"
}

# ============================================================
# INITIALIZE GROQ CLIENT
# ============================================================

def get_client() -> Groq:

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError(
            "❌ GROQ_API_KEY not found.\n\n"
            "Create a .env file and add:\n"
            "GROQ_API_KEY=your_api_key"
        )

    return Groq(api_key=api_key)

# ============================================================
# RUN SINGLE PROMPT
# ============================================================

def run_single_prompt(
    user_input: str,
    technique: str,
    category: str = "summarization",
    model: str = "llama-3.1-8b-instant"
) -> dict:

    client = get_client()

    # Load prompt template
    template = load_prompt_template(category, technique)

    # Build final prompt
    full_prompt = build_prompt(template, user_input)

    start_time = time.time()

    try:

        completion = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful AI assistant."
                },
                {
                    "role": "user",
                    "content": full_prompt
                }
            ],
            temperature=0.7,
            max_tokens=500
        )

        latency = round(time.time() - start_time, 2)

        answer = completion.choices[0].message.content.strip()

        tokens = (
            completion.usage.total_tokens
            if completion.usage
            else 0
        )

        return {
            "technique": technique,
            "technique_label": TECHNIQUE_LABELS.get(technique, technique),
            "prompt_used": full_prompt,
            "response": answer,
            "latency_sec": latency,
            "tokens_used": tokens,
            "model": model,
            "timestamp": get_timestamp(),
            "error": None
        }

    except Exception as e:

        latency = round(time.time() - start_time, 2)

        return {
            "technique": technique,
            "technique_label": TECHNIQUE_LABELS.get(technique, technique),
            "prompt_used": full_prompt,
            "response": f"ERROR: {str(e)}",
            "latency_sec": latency,
            "tokens_used": 0,
            "model": model,
            "timestamp": get_timestamp(),
            "error": str(e)
        }

# ============================================================
# RUN ALL TECHNIQUES
# ============================================================

def run_all_techniques(
    user_input: str,
    category: str = "summarization",
    model: str = "llama-3.1-8b-instant",
    selected_techniques: list = None
) -> list:

    techniques_to_run = selected_techniques or TECHNIQUES

    results = []

    for technique in techniques_to_run:

        result = run_single_prompt(
            user_input=user_input,
            technique=technique,
            category=category,
            model=model
        )

        results.append(result)

        time.sleep(0.3)

    return results

# ============================================================
# RUN BATCH TESTING
# ============================================================

def run_batch_test(
    questions: list,
    category: str = "summarization",
    model: str = "llama-3.1-8b-instant",
    max_questions: int = 5
) -> list:

    all_results = []

    questions = questions[:max_questions]

    for i, q in enumerate(questions):

        print(
            f"Testing question {i+1}/{len(questions)}"
        )

        results = run_all_techniques(
            user_input=q["question"],
            category=category,
            model=model
        )

        for r in results:

            r["question"] = q["question"]

            r["expected_answer"] = q.get(
                "expected_answer",
                ""
            )

            r["question_category"] = q.get(
                "category",
                category
            )

        all_results.extend(results)

        time.sleep(0.5)

    return all_results