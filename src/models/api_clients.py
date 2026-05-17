"""
Unified API Client
==================
Single interface for all five models evaluated in the paper.
All calls enforce temperature=0.0 for reproducibility.

Supported providers:
  - OpenAI       (GPT-4o)
  - Anthropic    (Claude 3.5 Sonnet)
  - Google       (Gemini 1.5 Pro)
  - Together AI  (Llama-3-70B, Mixtral-8x22B)
"""

from __future__ import annotations
import os
import time
import logging
from typing import Optional
from dotenv import load_dotenv

load_dotenv("configs/.env")
logger = logging.getLogger(__name__)

# ── Model registry ────────────────────────────────────────────────────────────

MODEL_REGISTRY: dict[str, dict] = {
    "gpt-4o": {
        "provider":   "openai",
        "model_id":   "gpt-4o-2024-11-20",
        "max_tokens": 1024,
    },
    "claude": {
        "provider":   "anthropic",
        "model_id":   "claude-3-5-sonnet-20241022",
        "max_tokens": 1024,
    },
    "gemini": {
        "provider":   "google",
        "model_id":   "gemini-1.5-pro-002",
        "max_tokens": 1024,
    },
    "llama3": {
        "provider":   "together",
        "model_id":   "Meta-Llama-3-70B-Instruct",
        "max_tokens": 1024,
    },
    "mixtral": {
        "provider":   "together",
        "model_id":   "Mixtral-8x22B-Instruct-v0.1",
        "max_tokens": 1024,
    },
}


# ── Provider-specific callers ─────────────────────────────────────────────────

def _call_openai(model_id: str, system: Optional[str],
                 user: str, max_tokens: int) -> str:
    import openai
    client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user})
    resp = client.chat.completions.create(
        model=model_id,
        messages=messages,
        temperature=0.0,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content


def _call_anthropic(model_id: str, system: Optional[str],
                    user: str, max_tokens: int) -> str:
    import anthropic
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    kwargs = dict(
        model=model_id,
        max_tokens=max_tokens,
        temperature=0.0,
        messages=[{"role": "user", "content": user}],
    )
    if system:
        kwargs["system"] = system
    resp = client.messages.create(**kwargs)
    return resp.content[0].text


def _call_google(model_id: str, system: Optional[str],
                 user: str, max_tokens: int) -> str:
    import google.generativeai as genai
    genai.configure(api_key=os.environ["GOOGLE_API_KEY"])
    model = genai.GenerativeModel(
        model_name=model_id,
        system_instruction=system or "",
        generation_config=genai.GenerationConfig(
            temperature=0.0,
            max_output_tokens=max_tokens,
        ),
    )
    resp = model.generate_content(user)
    return resp.text


def _call_together(model_id: str, system: Optional[str],
                   user: str, max_tokens: int) -> str:
    from together import Together
    client = Together(api_key=os.environ["TOGETHER_API_KEY"])
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user})
    resp = client.chat.completions.create(
        model=model_id,
        messages=messages,
        temperature=0.0,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content


_CALLERS = {
    "openai":    _call_openai,
    "anthropic": _call_anthropic,
    "google":    _call_google,
    "together":  _call_together,
}


# ── Public interface ──────────────────────────────────────────────────────────

def query_model(
    model_key:  str,
    system:     Optional[str],
    user:       str,
    retries:    int   = 3,
    backoff:    float = 2.0,
) -> str:
    """
    Query a model by its registry key.

    Parameters
    ----------
    model_key : one of the keys in MODEL_REGISTRY
                ("gpt-4o", "claude", "gemini", "llama3", "mixtral")
    system    : system-turn content, or None
    user      : user-turn content (the physics question + prompt prefix)
    retries   : number of retry attempts on transient errors
    backoff   : seconds to wait between retries (doubles each attempt)

    Returns
    -------
    Model response string.

    Example
    -------
    >>> from src.prompts.templates import get_prompt
    >>> prompt = get_prompt(7, "A 5 kg ball falls 10 m. Speed at impact?")
    >>> response = query_model("gpt-4o", prompt["system"], prompt["user"])
    """
    if model_key not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{model_key}'. "
            f"Choose from: {list(MODEL_REGISTRY.keys())}"
        )
    cfg    = MODEL_REGISTRY[model_key]
    caller = _CALLERS[cfg["provider"]]

    for attempt in range(1, retries + 1):
        try:
            return caller(cfg["model_id"], system, user, cfg["max_tokens"])
        except Exception as exc:
            logger.warning(
                f"[{model_key}] attempt {attempt}/{retries} failed: {exc}"
            )
            if attempt < retries:
                time.sleep(backoff * attempt)
    raise RuntimeError(
        f"All {retries} attempts failed for model '{model_key}'."
    )
