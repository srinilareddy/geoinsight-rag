import json
import re
import requests
from pathlib import Path

INPUT_FILE = Path("eval/dense_vs_hybrid.json")
OUTPUT_FILE = Path("eval/citation_accuracy.json")

OLLAMA_URL = "http://localhost:11434"
MODEL = "mistral:7b"


JUDGE_PROMPT = """
You are evaluating citation correctness in a RAG system.

Question:
{question}

Generated answer sentence or claim:
{claim}

Cited source chunk:
{context}

Determine whether the cited source chunk directly supports the claim.

Rules:
- SUPPORTED means the source clearly provides evidence for the claim.
- UNSUPPORTED means the source does not support it, contradicts it,
  or only discusses a related topic.
- Do not use outside knowledge.
- Judge only from the provided chunk.

Return ONLY one word:

SUPPORTED

or

UNSUPPORTED
"""


def ask_judge(question, claim, context):
    prompt = JUDGE_PROMPT.format(
        question=question,
        claim=claim,
        context=context
    )

    response = requests.post(
        f"{OLLAMA_URL}/api/generate",
        json={
            "model": MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0
            }
        },
        timeout=120
    )

    response.raise_for_status()

    result = (
        response.json()
        .get("response", "")
        .strip()
        .upper()
    )

    if "UNSUPPORTED" in result:
        return False

    if "SUPPORTED" in result:
        return True

    return None


def extract_sentences_with_citations(answer):
    """
    Split the answer into sentences/lines and collect
    sentences containing citation markers such as [1], [2], [1, 3].
    """

    parts = re.split(r'(?<=[.!?])\s+|\n+', answer)

    results = []

    for part in parts:
        part = part.strip()

        if not part:
            continue

        citation_groups = re.findall(
            r'\[([\d,\s]+)\]',
            part
        )

        if not citation_groups:
            continue

        citation_numbers = []

        for group in citation_groups:
            for n in group.split(","):
                n = n.strip()

                if n.isdigit():
                    citation_numbers.append(int(n))

        if citation_numbers:
            results.append({
                "claim": part,
                "citations": sorted(
                    set(citation_numbers)
                )
            })

    return results


def main():
    data = json.loads(
        INPUT_FILE.read_text(
            encoding="utf-8"
        )
    )

    # Evaluate hybrid system only
    results = data["hybrid"]["results"]

    citation_results = []

    supported_count = 0
    unsupported_count = 0
    skipped_count = 0

    print(
        f"\nEvaluating citations from "
        f"{len(results)} hybrid answers...\n"
    )

    for i, item in enumerate(results, 1):

        question = item["question"]
        answer = item["answer"]

        contexts = {
            c["citation_number"]: c
            for c in item["contexts"]
        }

        claims = extract_sentences_with_citations(
            answer
        )

        print(
            f"[{i}/{len(results)}] "
            f"{question}"
        )

        for claim_item in claims:

            claim = claim_item["claim"]

            for citation_number in (
                claim_item["citations"]
            ):

                context = contexts.get(
                    citation_number
                )

                if context is None:
                    skipped_count += 1

                    citation_results.append({
                        "question": question,
                        "claim": claim,
                        "citation":
                            citation_number,
                        "status":
                            "MISSING_CONTEXT"
                    })

                    print(
                        f"  [{citation_number}] "
                        f"MISSING CONTEXT"
                    )

                    continue

                supported = ask_judge(
                    question,
                    claim,
                    context["text"]
                )

                if supported is True:
                    status = "SUPPORTED"
                    supported_count += 1

                elif supported is False:
                    status = "UNSUPPORTED"
                    unsupported_count += 1

                else:
                    status = "UNKNOWN"
                    skipped_count += 1

                citation_results.append({
                    "question": question,
                    "claim": claim,
                    "citation":
                        citation_number,
                    "source_name":
                        context["source_name"],
                    "source_url":
                        context.get(
                            "source_url",
                            ""
                        ),
                    "status": status
                })

                print(
                    f"  [{citation_number}] "
                    f"{status}"
                )

    evaluated = (
        supported_count
        + unsupported_count
    )

    if evaluated > 0:
        citation_accuracy = (
            supported_count
            / evaluated
            * 100
        )
    else:
        citation_accuracy = 0

    summary = {
        "answers_evaluated":
            len(results),

        "supported_citations":
            supported_count,

        "unsupported_citations":
            unsupported_count,

        "skipped_or_unknown":
            skipped_count,

        "total_evaluated_citations":
            evaluated,

        "citation_accuracy_percent":
            round(
                citation_accuracy,
                2
            ),

        "definition":
            "A citation is correct when "
            "the cited retrieved chunk "
            "directly supports the claim."
    }

    output = {
        "summary": summary,
        "results": citation_results
    }

    OUTPUT_FILE.write_text(
        json.dumps(
            output,
            indent=2
        ),
        encoding="utf-8"
    )

    print("\n")
    print("=" * 60)
    print("CITATION ACCURACY RESULTS")
    print("=" * 60)

    print(
        f"Supported citations: "
        f"{supported_count}"
    )

    print(
        f"Unsupported citations: "
        f"{unsupported_count}"
    )

    print(
        f"Skipped/unknown: "
        f"{skipped_count}"
    )

    print(
        f"Total evaluated: "
        f"{evaluated}"
    )

    print(
        f"\nCitation accuracy: "
        f"{citation_accuracy:.2f}%"
    )

    print(
        f"\nFull results saved to "
        f"{OUTPUT_FILE}"
    )


if __name__ == "__main__":
    main()
