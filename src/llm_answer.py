import os
import json
import requests
from typing import Generator
from dotenv import load_dotenv

load_dotenv()

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
MODEL = os.getenv("OLLAMA_MODEL", "mistral:7b")

SYSTEM = """You are GeoInsight, a climate and risk intelligence assistant.
Rules:
- Answer ONLY using the provided context.
- If the context is insufficient, say what is missing and suggest what doc to add.
- Use citations like [1], [2] that refer to the numbered context blocks.
- Keep answers concise and factual.
"""


def build_prompt(question: str, contexts: list) -> str:
    blocks = []
    for i, c in enumerate(contexts, start=1):
        blocks.append(
            f"[{i}] SOURCE: {c['source_name']} | URL: {c['source_url']} | TAGS: {c.get('tags', {})}\n"
            f"{c['text']}"
        )
    return (
        f"{SYSTEM}\n\nQUESTION:\n{question}\n\n"
        f"CONTEXT:\n{chr(10).join(blocks)}\n\n"
        f"Write the answer with citations [1]..[{len(contexts)}]."
    )


def answer(question: str, contexts: list) -> str:
    """Blocking call — returns full answer string. Used by eval and API."""
    prompt = build_prompt(question, contexts)
    resp = requests.post(
        f"{OLLAMA_URL}/api/generate",
        json={
            "model": MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.2, "num_predict": 450},
        },
        timeout=180,
    )
    resp.raise_for_status()
    return resp.json().get("response", "").strip()


def answer_stream(question: str, contexts: list) -> Generator[str, None, None]:
    """
    Streaming generator — yields tokens as they arrive from Ollama.
    Used by the Streamlit UI via st.write_stream().
    """
    prompt = build_prompt(question, contexts)
    with requests.post(
        f"{OLLAMA_URL}/api/generate",
        json={
            "model": MODEL,
            "prompt": prompt,
            "stream": True,
            "options": {"temperature": 0.2, "num_predict": 450},
        },
        stream=True,
        timeout=180,
    ) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if line:
                chunk = json.loads(line)
                token = chunk.get("response", "")
                if token:
                    yield token
                if chunk.get("done", False):
                    break