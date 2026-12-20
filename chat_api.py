"""CLI and response handling shared by the two chat clients."""

import os
import sys

import requests


class ConfigurationError(Exception):
    """A missing or invalid environment setting."""


class ChatError(Exception):
    """A provider error or an unusable chat response."""


def settings(key_var, model_var, default_model=""):
    key = os.getenv(key_var, "").strip()
    model = os.getenv(model_var, default_model).strip()
    if not key:
        raise ConfigurationError(f"Set {key_var} before using this command.")
    if not model:
        raise ConfigurationError(f"Set {model_var} to a chat model ID after checking its price.")
    return key, model


def run_cli(ask_ai, model_var):
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} 'Your question here'", file=sys.stderr)
        return 1

    try:
        answer = ask_ai(" ".join(sys.argv[1:]))
        if answer is not None:  # The streaming client renders its own output.
            print(answer)
    except ConfigurationError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except (ChatError, requests.RequestException) as exc:
        print(f"Error ({model_var}): {exc}", file=sys.stderr)
        return 1
    return 0


def error_message(payload):
    if isinstance(payload, dict):
        error = payload.get("error", payload)
        if isinstance(error, dict):
            error = error.get("message")
        if isinstance(error, str) and error.strip():
            return error.strip()
    return "Provider returned an error"


def read_json(response):
    try:
        return response.json()
    except ValueError as exc:
        raise ChatError("Invalid JSON response") from exc


def check_http(response):
    if response.status_code != 200:
        try:
            detail = error_message(response.json())
        except ValueError:
            detail = response.reason
        raise ChatError(f"HTTP {response.status_code}: {detail}")


def content(payload, *, streaming=False):
    if not isinstance(payload, dict):
        raise ChatError("Invalid chat response")
    if payload.get("error"):
        raise ChatError(error_message(payload))

    choices = payload.get("choices")
    if streaming and choices == [] and "usage" in payload:
        return ""
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ChatError("Invalid chat response: missing choices")

    choice = choices[0]
    if choice.get("error") or choice.get("finish_reason") == "error":
        raise ChatError(error_message(choice))
    message = choice.get("delta" if streaming else "message")
    if streaming and message is None and choice.get("finish_reason"):
        return ""
    if not isinstance(message, dict):
        raise ChatError("Invalid chat response: missing message")
    text = message.get("content")
    if streaming and text is None:
        return ""  # Role, reasoning or finish event.
    if not isinstance(text, str) or (not streaming and not text.strip()):
        raise ChatError("Invalid chat response: expected text")
    return text
