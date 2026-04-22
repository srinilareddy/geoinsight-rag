import re
from typing import List, Dict
from pypdf import PdfReader

# spacy is optional — falls back to paragraph splitting if not installed
try:
    import spacy
    _nlp = spacy.load("en_core_web_sm", disable=["ner", "tagger", "parser", "lemmatizer"])
    _nlp.enable_pipe("senter")  # fast sentence boundary detection
    _SPACY = True
except Exception:
    _SPACY = False


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def pdf_to_text(path: str) -> str:
    reader = PdfReader(path)
    pages = []
    for p in reader.pages:
        pages.append(p.extract_text() or "")
    return clean_text("\n".join(pages))


def txt_to_text(path: str) -> str:
    return clean_text(open(path, "r", encoding="utf-8", errors="ignore").read())


def _split_sentences(text: str) -> List[str]:
    """Split text into sentences using spacy or regex fallback."""
    if _SPACY:
        doc = _nlp(text)
        return [sent.text.strip() for sent in doc.sents if sent.text.strip()]
    # fallback: split on sentence-ending punctuation
    raw = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in raw if s.strip()]


def sentence_chunks(text: str, max_chars: int = 1200, overlap: int = 200) -> List[str]:
    """
    Build chunks by accumulating sentences up to max_chars.
    Overlap is sentence-aware: the last N chars of the previous chunk
    are prepended to the next, but only at a sentence boundary.
    """
    sentences = _split_sentences(text)
    chunks: List[str] = []
    cur_sents: List[str] = []
    cur_len = 0

    for sent in sentences:
        sent_len = len(sent)
        if cur_len + sent_len + 1 > max_chars and cur_sents:
            chunks.append(" ".join(cur_sents))
            # carry over sentences from the tail for overlap
            tail = ""
            carry: List[str] = []
            for s in reversed(cur_sents):
                if len(tail) + len(s) + 1 <= overlap:
                    carry.insert(0, s)
                    tail = " ".join(carry)
                else:
                    break
            cur_sents = carry
            cur_len = len(tail)

        cur_sents.append(sent)
        cur_len += sent_len + 1

    if cur_sents:
        chunks.append(" ".join(cur_sents))

    return chunks


def build_chunks(item: Dict, chunk_size: int = 1200, overlap: int = 200) -> List[Dict]:
    if item["type"] == "pdf":
        text = pdf_to_text(item["path"])
    else:
        text = txt_to_text(item["path"])

    pieces = sentence_chunks(text, max_chars=chunk_size, overlap=overlap)
    chunks = []
    for i, ch in enumerate(pieces):
        chunks.append({
            "chunk_id": f"{item['name']}::c{i}",
            "source_name": item["name"],
            "source_url": item["url"],
            "tags": item.get("tags", {}),
            "text": ch,
        })
    return chunks