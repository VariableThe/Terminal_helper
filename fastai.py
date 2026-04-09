#!/usr/bin/env python3
import json
import os
import sys

import requests

# Try to load the formatting library
try:
    from rich.console import Console
    from rich.live import Live
    from rich.markdown import Markdown
except ImportError:
    print("Error: The 'rich' library is required for markdown and streaming.")
    print("Please install it by running: pip install rich")
    sys.exit(1)

API_KEY = os.getenv("OPENROUTER_API_KEY")
if not API_KEY:
    print("Error: OPENROUTER_API_KEY environment variable is not set.")
    sys.exit(1)

API_URL = "https://openrouter.ai/api/v1/chat/completions"

# Using Nemotron since it worked well for you
MODEL = "nvidia/nemotron-3-super-120b-a12b:free"


def ask_ai(prompt):
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/VariableThe",
        "X-Title": "Terminal AI Assistant",
    }

    data = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 1024,
        "stream": True,  # Tells the API to stream the response
    }

    console = Console()
    full_response = ""

    try:
        # Request with stream=True enabled
        response = requests.post(
            API_URL, headers=headers, json=data, timeout=15, stream=True
        )
        response.raise_for_status()

        # Render the text block in real-time
        with Live(
            Markdown(""),
            console=console,
            refresh_per_second=15,
            vertical_overflow="visible",
        ) as live:
            for line in response.iter_lines():
                if line:
                    decoded_line = line.decode("utf-8")
                    # Parse the Server-Sent Events (SSE)
                    if decoded_line.startswith("data: "):
                        content = decoded_line[6:]

                        # Stop when the stream is finished
                        if content.strip() == "[DONE]":
                            break

                        try:
                            chunk = json.loads(content)
                            delta = chunk["choices"][0].get("delta", {})
                            text = delta.get("content", "")

                            # Append new text and update the terminal display
                            if text:
                                full_response += text
                                live.update(Markdown(full_response))
                        except json.JSONDecodeError:
                            continue

    except Exception as e:
        console.print(f"[red]API Error: {str(e)}[/red]")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: fa 'Your question here'")
        sys.exit(1)

    user_input = " ".join(sys.argv[1:])
    ask_ai(user_input)
    print()  # Prints a final newline so your terminal prompt looks clean
