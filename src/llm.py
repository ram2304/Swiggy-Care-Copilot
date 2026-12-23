from pathlib import Path
import re
import json

ROOT = Path(__file__).resolve().parents[1]

REFUSAL = "No policy found for this question."


def build_prompt(query, chunks, history=None):
    """Build a prompt using retrieved context."""

    template = (ROOT / "prompts/system_prompt.md").read_text(
        encoding="utf-8"
    )

    if chunks:
        context = "\n\n".join(
            f"[{chunk['id']}] {chunk['text']}"
            for chunk in chunks
        )
    else:
        context = "INSUFFICIENT"

    return template.format(
        query=json.dumps(query, ensure_ascii=False),
        history=json.dumps(history or [], ensure_ascii=False),
        context=context
    )


def mock_llm(prompt):
    """Generate a deterministic answer from the first context chunk."""

    context = prompt.split("\nContext:\n", 1)[1]
    context = context.split("\nConstraint:", 1)[0].strip()

    if context == "INSUFFICIENT":
        return REFUSAL

    chunks = re.split(
        r"\n(?=\[(?:P\d{2}|MEMORY)\])",
        context
    )

    first = re.match(r"\[([^\]]+)\]\s*(.*)", chunks[0], re.S)

    if not first:
        return REFUSAL

    source, text = first.groups()

    text = re.sub(r"^##[^\n]*\n", "", text).strip()

    text = " ".join(text.split()[:78])

    return f"{text} [{source}]"


def answer(query):
    """Retrieve policy chunks and answer only when context is sufficient."""

    from src.rag import retrieve, MIN_SCORE

    chunks = retrieve(query, k=3)

    if not chunks or chunks[0]["score"] < MIN_SCORE:
        chunks = []

    prompt = build_prompt(query, chunks, [])

    return mock_llm(prompt)