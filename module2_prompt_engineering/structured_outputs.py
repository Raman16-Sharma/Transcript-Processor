"""
Module 2: Prompt Engineering & Structured Outputs
- Few-shot prompting
- Chain-of-thought prompting
- Structured JSON outputs using Pydantic
"""

import os
import json
from openai import OpenAI
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", "meta-llama/llama-3.1-8b-instruct:free")


# ── Pydantic schemas for structured outputs ───────────────────────────────────

class MeetingActionItem(BaseModel):
    owner: str
    task: str
    deadline: str

class MeetingSummary(BaseModel):
    title: str
    date: str
    key_decisions: list[str]
    action_items: list[MeetingActionItem]
    risks: list[str]


# ── 1. Few-shot prompting ─────────────────────────────────────────────────────

def few_shot_sentiment(text: str) -> dict:
    """
    Uses few-shot examples to teach the model the exact output format we want.
    No schema needed — the examples do the teaching.
    """
    system = """You classify text sentiment. Always reply with one word: Positive, Negative, or Neutral."""

    examples = [
        {"role": "user", "content": "The deployment went smoothly and the team is happy."},
        {"role": "assistant", "content": "Positive"},
        {"role": "user", "content": "We missed the deadline and customers are complaining."},
        {"role": "assistant", "content": "Negative"},
        {"role": "user", "content": "The meeting was rescheduled to next Thursday."},
        {"role": "assistant", "content": "Neutral"},
        {"role": "user", "content": text},
    ]

    response = client.chat.completions.create(
        model=DEFAULT_MODEL,
        messages=[{"role": "system", "content": system}] + examples,
        temperature=0.0,
        max_tokens=10,
    )
    return {"input": text, "sentiment": response.choices[0].message.content.strip()}


# ── 2. Chain-of-thought prompting ────────────────────────────────────────────

def chain_of_thought_analysis(text: str) -> dict:
    """
    Asks the model to think step-by-step before giving a final answer.
    Produces more accurate results for complex reasoning tasks.
    """
    prompt = f"""Analyze the following meeting excerpt and identify risks.
Think step by step:
1. What commitments were made?
2. What dependencies exist between teams?
3. What could go wrong?
4. What is the final risk summary?

Meeting excerpt:
{text}

Think through each step, then give your final risk summary."""

    response = client.chat.completions.create(
        model=DEFAULT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=600,
    )
    return {"analysis": response.choices[0].message.content}


# ── 3. Structured JSON output ─────────────────────────────────────────────────

def extract_structured_summary(transcript_text: str) -> MeetingSummary:
    """
    Instructs the model to return a strict JSON object.
    We parse it into a Pydantic model for type safety.
    """
    schema = MeetingSummary.model_json_schema()

    system = f"""You are a meeting analyst. Extract structured information from meeting transcripts.
Always respond with ONLY valid JSON that matches this schema exactly:
{json.dumps(schema, indent=2)}
Do not include any explanation or markdown. Return raw JSON only."""

    response = client.chat.completions.create(
        model=DEFAULT_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": f"Extract structured info from this transcript:\n\n{transcript_text[:3000]}"},
        ],
        temperature=0.1,
        max_tokens=1000,
    )

    raw = response.choices[0].message.content.strip()

    # Strip markdown code fences if the model added them
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]

    parsed = json.loads(raw)
    return MeetingSummary(**parsed)


# ── Quick test when run directly ──────────────────────────────────────────────
if __name__ == "__main__":
    print("=== Few-Shot Sentiment ===")
    print(few_shot_sentiment("The new feature launch exceeded expectations."))
    print(few_shot_sentiment("Three pipeline failures blocked us this quarter."))

    print("\n=== Chain-of-Thought ===")
    excerpt = """James said the inference pipeline needs until April 5th but the board
    demo is April 3rd. Ryan's Qdrant cluster isn't prod-ready until March 22nd.
    Kevin is the only mobile engineer and the team is understaffed."""
    result = chain_of_thought_analysis(excerpt)
    print(result["analysis"])

    print("\n=== Structured JSON Output ===")
    sample = """Meeting: Q2 Planning, March 15 2024.
    Decision: Reranking module moved to Q3.
    Action: Priya updates roadmap by EOD. Tom coordinates customer comms.
    Risk: Engineering bandwidth is constrained."""
    summary = extract_structured_summary(sample)
    print(summary.model_dump_json(indent=2))
