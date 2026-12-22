"""HTTP client for the paper-aligned local LLM servers."""

from __future__ import annotations

from typing import Any

import requests

from open_source_LLM.model_registry import PORT_MAP


def _request(model: str, payload: dict[str, Any], timeout: int = 120) -> str:
    try:
        port = PORT_MAP[model]
    except KeyError as error:
        choices = ", ".join(PORT_MAP)
        raise ValueError(f"Unknown model '{model}'. Choose one of: {choices}") from error

    response = requests.post(
        f"http://localhost:{port}/generate",
        json=payload,
        timeout=timeout,
    )
    response.raise_for_status()
    value = response.json()
    if not isinstance(value, dict) or "response" not in value:
        raise ValueError("Local LLM server response must contain a 'response' field")
    return value["response"]


def get_llm_response(
    model: str,
    prompt: str,
    max_new_tokens: int = 8192,
    temperature: float = 0.0,
) -> str:
    return _request(model, {
        "prompt": prompt,
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
    })


def get_llm_json_response(
    model: str,
    prompt: str,
    schema: dict[str, Any],
    max_new_tokens: int = 1024,
    temperature: float = 0.0,
) -> str:
    return _request(model, {
        "prompt": prompt,
        "schema": schema,
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
    })

