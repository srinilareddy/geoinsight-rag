import os
import re
import requests
from dotenv import load_dotenv

load_dotenv()

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "mistral:7b")

JUDGE_PROMPT = """You are a strict RAG evaluation judge. Score the answer below on two criteria.

QUESTION: {question}

CONTEXT (what the system retrieved):
{context}

ANSWER (what the system responded):
{answer}

Score each criterion from 1 to 5:
- FAITHFULNESS: Is every claim in the answer supported by the context? (1=hallucinated, 5=fully grounded)
- RELEVANCE: Does the answer actually address the question? (1=off-topic, 5=directly answers it)

Reply in this exact format and nothing else:
FAITHFULNESS: <number>
RELEVANCE: <number>
REASON: <one sentence>"""


def judge(question: str, answer: str, contexts: list) -> dict:
    context_text = "\n\n".join(
        f"[{i+1}] {c['source_name']}: {c['text'][:400]}"
        for i, c in enumerate(contexts)
    )

    prompt = JUDGE_PROMPT.format(
        question=question,
        context=context_text,
        answer=answer,
    )

    resp = requests.post(
        f"{OLLAMA_URL}/api/generate",
        json={
            "model": JUDGE_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.0, "num_predict": 100},
        },
        timeout=180,
    )
    resp.raise_for_status()
    raw = resp.json().get("response", "").strip()

    # parse scores
    faith = re.search(r"FAITHFULNESS:\s*([1-5])", raw)
    relev = re.search(r"RELEVANCE:\s*([1-5])", raw)
    reason = re.search(r"REASON:\s*(.+)", raw)

    return {
        "faithfulness": int(faith.group(1)) if faith else None,
        "relevance": int(relev.group(1)) if relev else None,
        "reason": reason.group(1).strip() if reason else raw,
    }