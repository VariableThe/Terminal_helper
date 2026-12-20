#!/usr/bin/env python3
import requests

from chat_api import check_http, content, read_json, run_cli, settings

API_URL = "https://router.huggingface.co/v1/chat/completions"


def ask_ai(prompt):
    token, model = settings("HUGGINGFACE_API_TOKEN", "HUGGINGFACE_MODEL")
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }
    data = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 1024,
    }

    with requests.post(
        API_URL, headers=headers, json=data, timeout=30, allow_redirects=False
    ) as response:
        check_http(response)
        return content(read_json(response))


if __name__ == "__main__":
    raise SystemExit(run_cli(ask_ai, "HUGGINGFACE_MODEL"))
