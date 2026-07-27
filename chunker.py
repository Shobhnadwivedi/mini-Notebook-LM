"""
chunker.py — Split page text into overlapping, retrieval-sized chunks.

Strategy: sentence-aware greedy packing.
  - Never split mid-sentence (each chunk stays semantically coherent).
  - Pack sentences until the chunk nears CHUNK_SIZE characters.
  - Begin each new chunk with an OVERLAP-sized tail of the previous one,
    so a fact that straddles a boundary isn't lost to retrieval.

Every chunk carries source + page so answers remain citable.
"""

import re

CHUNK_SIZE = 800      # target chunk length in characters (~200 tokens)
OVERLAP = 150         # characters of context carried between adjacent chunks


def _split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()            # collapse whitespace
    sentences = re.split(r"(?<=[.!?])\s+", text)        # split after . ! ?
    return [s for s in sentences if s]


def _make_chunk(text: str, rec: dict, index: int) -> dict:
    return {
        "id": f"{rec['source']}_p{rec['page']}_c{index}",
        "text": text.strip(),
        "source": rec["source"],
        "page": rec["page"],
    }


def chunk_records(records: list[dict],
                  chunk_size: int = CHUNK_SIZE,
                  overlap: int = OVERLAP) -> list[dict]:
    chunks = []
    for rec in records:
        current = ""
        for sentence in _split_sentences(rec["text"]):
            if current and len(current) + len(sentence) + 1 > chunk_size:
                chunks.append(_make_chunk(current, rec, len(chunks)))
                current = current[-overlap:] + " " + sentence   # carry overlap
            else:
                current = (current + " " + sentence).strip()
        if current.strip():
            chunks.append(_make_chunk(current, rec, len(chunks)))
    return chunks
