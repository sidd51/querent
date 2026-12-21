"""One function to call either free model, plus token and time counts.

Gemini and Groq both offer an OpenAI-compatible endpoint, so one client library (openai) talks to both.
Changing model = changing one string. Keys come from .env and are never printed.
"""
from __future__ import annotations

import os
import time

from dotenv import load_dotenv
from openai import OpenAI

from .bird import ROOT

load_dotenv(ROOT / ".env")

MODELS = {
    # short name: (provider base URL, env var with the key, model id)
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY", "gemini-3.5-flash-lite"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "openai/gpt-oss-120b"),
}


def call_llm(model: str, prompt: str, max_tokens: int = 4096) -> dict:
    """Send one prompt, return {"text", "prompt_tokens", "output_tokens", "seconds"}.

    max_retries: on a rate-limit error (HTTP 429) the openai library waits and retries by itself,
    using the wait time the provider sends back. Free tiers hit this often.
    Temperature is left at each provider's default (Gemini 3.x models are tuned for their default).
    """
    base_url, key_env, model_id = MODELS[model]
    client = OpenAI(base_url=base_url, api_key=os.environ[key_env], max_retries=8, timeout=180)
    start = time.monotonic()
    resp = client.chat.completions.create(
        model=model_id,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
    )
    usage = resp.usage
    return {
        "text": resp.choices[0].message.content or "",
        "prompt_tokens": usage.prompt_tokens if usage else None,
        "output_tokens": usage.completion_tokens if usage else None,
        "seconds": round(time.monotonic() - start, 2),
    }
