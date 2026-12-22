"""Chat, structured generation, and embedding requests for AixelHIRE."""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, TypeVar

LOG_FILE = "logs/write_prompt.jsonl"
_LOG = logging.getLogger(__name__)
T = TypeVar("T")


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    llm_calls: int = 0
    embedding_calls: int = 0


_USAGE = Usage()


def reset_usage() -> None:
    global _USAGE
    _USAGE = Usage()


def get_usage() -> dict[str, int]:
    return asdict(_USAGE)


def count_tokens(text: str, model: str = "gpt-4o-mini") -> int:
    import tiktoken

    try:
        enc = tiktoken.encoding_for_model(model)
    except KeyError:
        enc = tiktoken.get_encoding("cl100k_base")
    return len(enc.encode_ordinary(text))


class RequestError(RuntimeError):
    """The model request failed or returned unusable output."""


class _InvalidResponse(ValueError):
    pass


def _retry(call: Callable[[], T], attempts: int, api_error: type[Exception],
           network_errors: tuple[type[Exception], ...]) -> T:
    """The public retries argument counts the initial attempt."""
    if attempts < 1:
        raise ValueError("retries must be at least 1")
    for attempt in range(1, attempts + 1):
        try:
            return call()
        except (api_error, _InvalidResponse) as exc:
            status = getattr(exc, "status_code", None)
            if status is None:
                status = getattr(getattr(exc, "response", None), "status_code", None)
            transient = (isinstance(exc, network_errors + (_InvalidResponse,))
                         or status in (408, 409, 429) or (status is not None and 500 <= status < 600))
            reason = f"HTTP {status}" if status else type(exc).__name__
            if not transient or attempt == attempts:
                raise RequestError(f"Request failed after {attempt} attempt(s) ({reason})") from exc
            delay = min(2 ** (attempt - 1), 8)
            _LOG.warning("%s on attempt %d/%d, retrying in %ds", reason, attempt, attempts, delay)
            time.sleep(delay)


def _openai(call: Callable[..., T], retries: int) -> T:
    from openai import APIConnectionError, OpenAI, OpenAIError

    key = os.getenv("OPENAI_API_KEY") or os.getenv("DASHSCOPE_API_KEY")
    if not key:
        raise RequestError("Set OPENAI_API_KEY or DASHSCOPE_API_KEY before using API-backed models")
    url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    # Keep a single retry budget across transport errors and malformed output.
    with OpenAI(api_key=key, base_url=url, max_retries=0, timeout=120.0) as client:
        return _retry(lambda: call(client), retries, OpenAIError, (APIConnectionError,))


def _text(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _InvalidResponse("Expected a nonempty text response")
    return value


def _chat(prompt: str, model: str, temperature: float, retries: int,
          log_file: str | None, system: str | None = None) -> dict:
    messages = [{"role": "user", "content": prompt}]
    options = {}
    if system is not None:
        messages.insert(0, {"role": "system", "content": system})
        options["response_format"] = {"type": "json_object"}

    def generate(client):
        result = client.chat.completions.create(
            model=model, messages=messages, temperature=temperature, **options
        )
        if not result.choices:
            raise _InvalidResponse("No completion choices")
        text = _text(result.choices[0].message.content)
        if system is None:
            return {"answer": text}

        text = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise _InvalidResponse("Malformed JSON completion") from exc
        if not isinstance(parsed, dict):
            raise _InvalidResponse("Expected a JSON object")
        return {"system": system, "raw": text, "parsed": parsed}

    record = _openai(generate, retries)
    # Preserve the experiment's prompt/output counting convention.
    inputs = count_tokens(prompt, model)
    outputs = count_tokens(record["answer"] if system is None else record["raw"], model)
    _USAGE.input_tokens += inputs
    _USAGE.output_tokens += outputs
    _USAGE.llm_calls += 1
    if log_file:
        record.update(prompt=prompt, input_tokens=inputs, output_tokens=outputs)
        path = Path(log_file)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError:
            _LOG.warning("Could not write request log to %s", path, exc_info=True)
    return record


def request_gpt_chat_openai(prompt: str, model: str = "gpt-4o-mini", temperature: float = 0.7,
                            retries: int = 30, log_file: str | None = LOG_FILE) -> str:
    return _chat(prompt, model, temperature, retries, log_file)["answer"]


def request_gpt_json_openai(
    prompt: str, model: str = "gpt-4o-mini", temperature: float = 0.0,
    retries: int = 5, log_file: str | None = LOG_FILE,
    system_message: str = "You are a helpful JSON responder. Respond with a single JSON object.",
) -> dict:
    return _chat(prompt, model, temperature, retries, log_file, system_message)["parsed"]


def _local(call: Callable[[], str], retries: int) -> str:
    from requests import ConnectionError, RequestException, Timeout

    def generate():
        try:
            text = call()
        except ValueError as exc:
            raise RequestError(f"Invalid local model request or response: {exc}") from exc
        return _text(text)

    return _retry(generate, retries, RequestException, (ConnectionError, Timeout))


def request_local_llm(prompt: str, model: str = "qwen-plus", max_length: int = 40000,
                      temperature: float = 0.0, retries: int = 30) -> str:
    from open_source_LLM.inference import get_llm_response

    return _local(lambda: get_llm_response(model, prompt, max_length, temperature), retries)


def get_llm_json_response(model, prompt, schema=None, max_tokens=None, temperature=0.0):
    from open_source_LLM.inference import get_llm_json_response as generate

    return _local(lambda: generate(model, prompt, schema, max_tokens or 1024, temperature), 1)


def request_gpt_embedding_batch(
    inputs: list[str], model: str = "text-embedding-3-small",
    dimensions: int | None = None, retries: int = 5,
) -> list[list[float]]:
    if not inputs:
        return []
    options = {} if dimensions is None else {"dimensions": dimensions}

    def embed(client):
        result = client.embeddings.create(input=inputs, model=model, **options)
        if not result.data or len(result.data) != len(inputs):
            raise _InvalidResponse("Incomplete embedding batch")
        rows = sorted(result.data, key=lambda row: row.index)
        if any(row.index != i or not row.embedding for i, row in enumerate(rows)):
            raise _InvalidResponse("Missing or invalid embedding")
        return [row.embedding for row in rows]

    vectors = _openai(embed, retries)
    _USAGE.embedding_calls += 1
    return vectors


def request_gpt_embedding(
    input: str | list[str], model: str = "text-embedding-3-small",
    dimensions: int | None = None, retries: int = 5,
) -> list[float]:
    """Return the first vector, including for legacy list inputs."""
    inputs = [input] if isinstance(input, str) else input
    if not inputs:
        raise ValueError("Expected at least one input")
    return request_gpt_embedding_batch(inputs, model, dimensions, retries)[0]
