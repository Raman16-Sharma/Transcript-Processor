"""
Module 1: LLM Basics & Enterprise API Setup
- Tests OpenRouter connection
- Demonstrates basic chat completions
- Shows key parameters: temperature, max_tokens, model selection
"""

import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

# OpenRouter uses the OpenAI SDK — just swap the base_url and api_key
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", "meta-llama/llama-3.1-8b-instruct:free")


def test_connection() -> dict:
    """Sends a minimal request to verify the API key and connection work."""
    try:
        response = client.chat.completions.create(
            model=DEFAULT_MODEL,
            messages=[{"role": "user", "content": "Reply with: Connection successful"}],
            max_tokens=20,
        )
        return {
            "status": "success",
            "model": response.model,
            "reply": response.choices[0].message.content,
        }
    except Exception as e:
        return {"status": "error", "detail": str(e)}


def basic_completion(prompt: str, temperature: float = 0.7, max_tokens: int = 512) -> dict:
    """
    Basic chat completion — the core API call pattern.
    temperature : 0.0 = deterministic, 1.0 = creative
    max_tokens  : cap on response length
    """
    response = client.chat.completions.create(
        model=DEFAULT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return {
        "model": response.model,
        "reply": response.choices[0].message.content,
        "usage": {
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
            "total_tokens": response.usage.total_tokens,
        },
    }


def system_user_completion(system_prompt: str, user_message: str) -> dict:
    """
    Demonstrates the system + user role pattern.
    System prompt sets the assistant's persona/rules.
    User message is the actual query.
    """
    response = client.chat.completions.create(
        model=DEFAULT_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        temperature=0.3,
        max_tokens=512,
    )
    return {
        "model": response.model,
        "reply": response.choices[0].message.content,
    }


# ── Quick test when run directly ──────────────────────────────────────────────
if __name__ == "__main__":
    print("=== Connection Test ===")
    print(test_connection())

    print("\n=== Basic Completion ===")
    result = basic_completion("What is a large language model? Answer in 2 sentences.")
    print(result["reply"])
    print("Tokens used:", result["usage"])

    print("\n=== System + User Pattern ===")
    result = system_user_completion(
        system_prompt="You are a concise technical assistant. Always answer in bullet points.",
        user_message="What are the key differences between GPT-4 and open-source LLMs?",
    )
    print(result["reply"])
