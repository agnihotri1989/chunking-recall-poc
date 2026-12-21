import math
import re
from collections.abc import Callable
from chunking_recall_poc.schemas import ChildChunk, ParentChunk


def _split_sentences(text: str) -> list[str]:
    """Text ko clean sentences mein todta hai."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]

def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Pure Python cosine similarity (heavy numpy install karne ki zaroorat nahi)."""
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)

def fixed_chunk(document: str, chunk_size: int = 180) -> list[ChildChunk]:
    """Baseline: Har 180 characters par andha cut maarta hai (context aksar toot jata hai)."""
    # Text ki safai (extra spaces & newlines hatana)
    flat_text = re.sub(r"\s+", " ", document).strip()
    # empty list []
    chunks: list[ChildChunk] = []
    for idx, start in enumerate(range(0, len(flat_text), chunk_size), start=1):
        piece = flat_text[start : start + chunk_size].strip()
        chunks.append(
            ChildChunk(chunk_id=f"fixed-{idx}", strategy="fixed", text=piece)
        )
    return chunks

def semantic_chunk(
    document: str,
    embed_fn: Callable[[list[str]], list[list[float]]],
    similarity_threshold: float = 0.78,
) -> list[ChildChunk]:
    """
    Semantic Chunking:
    Sentences ko tab tak saath rakhta hai jab tak meaning similar rahe.
    Jahan cosine similarity threshold se gire (topic shift), wahin naya chunk!
    """
    # Markdown headings hata kar sirf pure sentences par topic-shift detect karte hain
    body_only = re.sub(r"^##\s+.*$", "", document, flags=re.MULTILINE)
    sentences = _split_sentences(body_only)
    if not sentences:
        return []

    vectors = embed_fn(sentences)
    grouped_chunks: list[list[str]] = [[sentences[0]]]

    for i in range(1, len(sentences)):
        sim = _cosine_similarity(vectors[i - 1], vectors[i])
        if sim < similarity_threshold:
            grouped_chunks.append([sentences[i]])  # Topic shift detected -> Naya chunk!
        else:
            grouped_chunks[-1].append(sentences[i])

    return [
        ChildChunk(
            chunk_id=f"semantic-{idx}",
            strategy="semantic",
            text=" ".join(group),
        )
        for idx, group in enumerate(grouped_chunks, start=1)
    ]

def hierarchical_chunk(document: str) -> tuple[list[ParentChunk], list[ChildChunk]]:
    """
    Hierarchical (Parent-Child) Chunking:
    1. Har '## Heading' ek complete Parent Chunk banta hai.
    2. Har Parent ke andar ke sentences Chhote Child Chunks bante hain (linked via parent_id).
    """
    raw_sections = re.split(r"(?=^##\s+)", document.strip(), flags=re.MULTILINE)
    parents: list[ParentChunk] = []
    children: list[ChildChunk] = []

    for p_idx, section in enumerate(raw_sections, start=1):
        lines = [line.strip() for line in section.strip().splitlines() if line.strip()]
        if not lines:
            continue

        title = lines[0].lstrip("#").strip()
        body = " ".join(lines[1:]) if len(lines) > 1 else lines[0]
        full_parent_text = f"{title}: {body}"
        parent_id = f"parent-{p_idx}"

        parents.append(
            ParentChunk(parent_id=parent_id, section_title=title, text=full_parent_text)
        )

        # Har sentence ek sharp Child Chunk banega jo Parent ko point karega
        for c_idx, sentence in enumerate(_split_sentences(body), start=1):
            children.append(
                ChildChunk(
                    chunk_id=f"hier-{p_idx}-{c_idx}",
                    strategy="hierarchical",
                    text=sentence,
                    parent_id=parent_id,
                    section_title=title,
                    parent_text=full_parent_text,
                )
            )

    return parents, children