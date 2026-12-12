import requests


def generate(messages, model="qwen2.5:1.5b"):
    payload = {
        "model": model,
        "messages": messages,
        "stream": False
    }

    r = requests.post(
        "http://localhost:11434/api/chat",
        json=payload
    )
    r.raise_for_status()
    return r.json()["message"]["content"]
