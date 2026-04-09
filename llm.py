"""Minimal OpenAI-compatible chat client using only requests."""

from __future__ import annotations
from typing import List, Dict
import requests
from config import LLM_BASE_URL, LLM_API_KEY, LLM_MODEL


def chat(messages: List[Dict], max_tokens: int = 512, temperature: float = 0.7) -> str:
    """Send a chat request and return the assistant's text reply."""
    url = f"{LLM_BASE_URL.rstrip('/')}/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {LLM_API_KEY}",
    }
    body = {
        "model": LLM_MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    response = requests.post(url, headers=headers, json=body, timeout=200)
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"].strip()


def complete(system: str, user: str, max_tokens: int = 512, temperature: float = 0.7) -> str:
    """Convenience wrapper for a single system+user exchange."""
    return chat(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        max_tokens=max_tokens,
        temperature=temperature,
    )
