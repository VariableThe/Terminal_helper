#!/usr/bin/env python3
import json

import requests

from chat_api import (
    ChatError,
    check_http,
    content,
    error_message,
    read_json,
    run_cli,
    settings,
)

try:
    from rich.console import Console
    from rich.live import Live
    from rich.markdown import Markdown
except ImportError:
    raise SystemExit("Error: Install Rich with 'python -m pip install rich'.")

API_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "nvidia/nemotron-3.5-lightning:free"


def stream_text(response):
    for line in response.iter_lines():
        if not line.startswith(b"data:"):
            continue  # Blank line, comment or other SSE field.
        data = line[5:].strip()
        if data == b"[DONE]":
            return
        try:
            chunk = json.loads(data)
        except ValueError as exc:
            raise ChatError("Invalid JSON in stream") from exc
        yield content(chunk, streaming=True)
    raise ChatError("Stream ended before [DONE]")


def ask_ai(prompt):
    key, model = settings("OPENROUTER_API_KEY", "OPENROUTER_MODEL", DEFAULT_MODEL)
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/VariableThe",
        "X-Title": "Terminal AI Assistant",
    }
    data = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 1024,
        "stream": True,
    }

    with requests.post(
        API_URL, headers=headers, json=data, timeout=30, stream=True, allow_redirects=False
    ) as response:
        check_http(response)
        if "application/json" in response.headers.get("Content-Type", "").lower():
            raise ChatError(error_message(read_json(response)))

        full_response = ""
        with Live(
            Markdown(""),
            console=Console(),
            refresh_per_second=15,
            vertical_overflow="visible",
        ) as live:
            for text in stream_text(response):
                if text:
                    full_response += text
                    live.update(Markdown(full_response))
        if not full_response.strip():
            raise ChatError("Stream returned no text")


if __name__ == "__main__":
    raise SystemExit(run_cli(ask_ai, "OPENROUTER_MODEL"))
