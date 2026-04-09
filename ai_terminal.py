import os
import sys

import requests

# Read the API token from the environment variable
API_TOKEN = os.getenv("HUGGINGFACE_API_TOKEN")
if not API_TOKEN:
    print("Error: HUGGINGFACE_API_TOKEN environment variable is not set.")
    sys.exit(1)

# The new OpenAI-compatible endpoint
API_URL = "https://router.huggingface.co/v1/chat/completions"


def ask_ai(prompt):
    headers = {
        "Authorization": f"Bearer {API_TOKEN}",
        "Content-Type": "application/json",
    }

    # ⚠️ THIS IS THE PART THAT WAS CAUSING THE 400 ERROR ⚠️
    # The payload MUST include the "model" key and "messages" array
    data = {
        "model": "Qwen/Qwen2.5-7B-Instruct",  # Swapped to a modern coding model
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 1024,
    }

    response = requests.post(API_URL, headers=headers, json=data)

    if response.status_code == 200:
        return response.json()["choices"][0]["message"]["content"]
    else:
        return f"Error: {response.status_code}, {response.text}"


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: ai 'Your question here'")
        sys.exit(1)

    user_input = " ".join(sys.argv[1:])
    response = ask_ai(user_input)
    print(response)
