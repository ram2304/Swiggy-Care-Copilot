from pathlib import Path
import re
import json

import numpy as np
import pandas as pd

from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from src.text import embed_texts


ROOT = Path(__file__).resolve().parents[1]
STORE_PATH = ROOT / "data/processed/policy_store.json"

MIN_SCORE = (
    json.loads(STORE_PATH.read_text(encoding="utf-8"))["min_score"]
    if STORE_PATH.exists()
    else None
)


# D1 - Chunking

def section_chunks(text):
    matches = list(re.finditer(r"^## (P\d{2})[^\n]*", text, re.M))

    chunks = []

    for i, match in enumerate(matches):
        start = match.start()

        end = (
            matches[i + 1].start()
            if i + 1 < len(matches)
            else len(text)
        )

        chunks.append({
            "id": match.group(1),
            "text": text[start:end].strip(),
            "start": start,
            "end": end
        })

    return chunks


def fixed_chunks(text, size=200):
    sections = section_chunks(text)

    chunks = []

    for start in range(0, len(text), size):
        end = min(start + size, len(text))

        policies = [
            section["id"]
            for section in sections
            if start < section["end"] and end > section["start"]
        ]

        chunks.append({
            "id": f"F{len(chunks) + 1:02d}",
            "text": text[start:end],
            "policy_ids": policies,
            "start": start,
            "end": end
        })

    return chunks


# D2 - Cosine similarity

def cosine_sim(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    denominator = np.linalg.norm(a) * np.linalg.norm(b)

    if denominator == 0:
        return 0.0

    return float(np.dot(a, b) / denominator)


def create_store(chunks):
    vectors = embed_texts([chunk["text"] for chunk in chunks])

    assert vectors.shape[1] == 384

    return [
        {**chunk, "vector": vector.tolist()}
        for chunk, vector in zip(chunks, vectors)
    ]


# D3 - Retrieval

def retrieve(query, k=3, store=None):

    if store is None:
        store = json.loads(
            STORE_PATH.read_text(encoding="utf-8")
        )["chunks"]

    query_vector = embed_texts([query])[0]

    results = []

    for chunk in store:
        result = {
            key: value for key, value in chunk.items()
            if key != "vector"
        }

        result["score"] = cosine_sim(query_vector, chunk["vector"])
        results.append(result)

    return sorted(
        results, key=lambda result: result["score"], reverse=True
    )[:k]


# D4 - Keyword baseline

def keywords(text):
    words = set(re.findall(r"\b\w+\b", text.lower()))

    return words - ENGLISH_STOP_WORDS


def keyword_retrieve(query, store, k=3):
    query_words = keywords(query)

    results = [
        {
            "id": chunk["id"],
            "text": chunk["text"],
            "score": len(query_words & keywords(chunk["text"]))
        }
        for chunk in store
    ]

    return sorted(
        results, key=lambda result: result["score"], reverse=True
    )[:k]


# Exact evaluation questions from the capstone

QUESTIONS = [
    ("My food reached after an hour, do I get anything for the wait?", "P01"),
    ("How long until the money is back in my bank account after cancelling?", "P02"),
    ("They forgot to include my raita", "P03"),
    ("The biryani was stone cold and soggy when it arrived", "P04"),
    ("Amount debited from my UPI but the order did not go through", "P05"),
    ("Can I pay by cash for a 3000 rupee order?", "P06"),
    ("I changed my mind right after placing the order, any charge?", "P07"),
    ("Can I use two coupons together?", "P08"),
    ("I got a new SIM and need to update my registered number", "P09"),
    ("The app freezes whenever I open the cart", "P10"),
    ("Do Gold members pay delivery fee on small orders?", "P11"),
    ("Nobody solved my issue for three days, who do I talk to?", "P12")
]

OUT_OF_SCOPE = [
    "What is the capital of Australia?",
    "Recommend a good laptop under 60000 rupees",
    "How do I invest in mutual funds?"
]

GAPS = [
    "wait versus late delivery compensation",
    "money back versus refund",
    "forgot raita versus missing item",
    "soggy biryani versus food quality complaint",
    "debited versus deducted",
    "cash payment versus Cash on Delivery",
    "changed my mind versus cancellation",
    "coupons versus promo codes",
    "new SIM versus mobile number change",
    "freezes versus freezing",
    "delivery fee versus free delivery",
    "nobody solved versus unresolved ticket escalation"
]


def correct(result, policy):
    return policy in result.get("policy_ids", [result["id"]])


if __name__ == "__main__":

    text = (ROOT / "data/raw/policies.md").read_text(encoding="utf-8")

    sections = section_chunks(text)
    fixed = fixed_chunks(text)

    assert len(sections) == 12

    print("Section chunks:", len(sections))
    print("Fixed-size chunks:", len(fixed))

    # D1 report

    report = [
        "# Part D - Retrieval-Augmented Generation",
        "",
        "## D1 - Chunking",
        "",
        f"- Section chunks: {len(sections)}",
        f"- Fixed-size chunks (200 characters): {len(fixed)}",
        "",
        "### Fixed-size boundary examples"
    ]

    examples = []

    for chunk in fixed:
        start, end = chunk["start"], chunk["end"]

        broken_start = (
            start > 0 and text[start - 1].isalnum()
            and text[start].isalnum()
        )

        broken_end = (
            end < len(text) and text[end - 1].isalnum()
            and text[end].isalnum()
        )

        if broken_start or broken_end:
            examples.append(chunk)

        if len(examples) == 3:
            break

    for chunk in examples:
        report.extend([
            "",
            f"- {chunk['id']}: {chunk['text']!r}"
        ])

    report.extend([
        "",
        "Fixed-size splitting can break words, sentences and policy conditions.",
        "Section-based splitting preserves the complete meaning of each policy."
    ])

    # D2 - Embed both chunk sets

    section_store = create_store(sections)
    fixed_store = create_store(fixed)

    vectors = np.array([chunk["vector"] for chunk in section_store])

    differences = []

    for i in range(len(vectors)):
        for j in range(i + 1, len(vectors)):

            manual = cosine_sim(vectors[i], vectors[j])

            library = cosine_similarity(
                [vectors[i]], [vectors[j]]
            )[0, 0]

            differences.append(abs(manual - library))

    largest_difference = max(differences)

    assert len(differences) >= 20
    assert largest_difference <= 1e-6

    print("Cosine similarity pairs:", len(differences))
    print("Largest absolute difference:", largest_difference)

    report.extend([
        "",
        "## D2 - Embeddings and Similarity",
        "",
        f"- Section embedding shape: ({len(section_store)}, 384)",
        f"- Fixed embedding shape: ({len(fixed_store)}, 384)",
        f"- Vector pairs checked: {len(differences)}",
        f"- Largest absolute difference: {largest_difference:.10e}"
    ])

    # D4 - Compare retrieval methods

    methods = ["Section semantic", "Fixed semantic", "Keyword"]

    hits = {name: [0, 0] for name in methods}

    evaluations = []
    analyses = []
    top_scores = []

    for i, (query, policy) in enumerate(QUESTIONS):

        section_results = retrieve(query, store=section_store)
        fixed_results = retrieve(query, store=fixed_store)
        keyword_results = keyword_retrieve(query, section_store)

        results = [section_results, fixed_results, keyword_results]

        top_scores.append(section_results[0]["score"])

        row = {"Question": query, "Expected": policy}

        for name, found in zip(methods, results):

            hit1 = correct(found[0], policy)
            hit3 = any(correct(result, policy) for result in found)

            hits[name][0] += int(hit1)
            hits[name][1] += int(hit3)

            row[name] = ", ".join(
                found[0].get("policy_ids", [found[0]["id"]])
            )

        evaluations.append(row)

        if not correct(keyword_results[0], policy) and correct(
            section_results[0], policy
        ):
            analyses.append(f"- Q{i + 1}: Vocabulary gap: {GAPS[i]}.")

        if not correct(section_results[0], policy):
            analyses.append(
                f"- Q{i + 1}: Section retrieval miss; possible ambiguity "
                f"around {GAPS[i]}."
            )

        if not correct(fixed_results[0], policy):
            analyses.append(
                f"- Q{i + 1}: Fixed retrieval miss; splitting may have "
                "removed relevant policy context."
            )

    summary = pd.DataFrame([
        {
            "Method": name,
            "Hit@1": f"{counts[0]}/12",
            "Hit@1 (%)": 100 * counts[0] / 12,
            "Hit@3": f"{counts[1]}/12",
            "Hit@3 (%)": 100 * counts[1] / 12
        }
        for name, counts in hits.items()
    ])

    print("\nRetrieval evaluation:")
    print(summary.to_string(index=False))

    # D6 - Choose one threshold using actual similarity scores

    outside_scores = [
        retrieve(query, store=section_store)[0]["score"]
        for query in OUT_OF_SCOPE
    ]

    highest_outside = max(outside_scores)
    lowest_inside = min(top_scores)

    if highest_outside < lowest_inside:
        MIN_SCORE = (highest_outside + lowest_inside) / 2
    else:
        MIN_SCORE = highest_outside + 0.000001

    print("\nLowest in-scope score:", lowest_inside)
    print("Highest out-of-scope score:", highest_outside)
    print("Selected MIN_SCORE:", MIN_SCORE)

    # D3 - Save the vector store and selected threshold

    STORE_PATH.write_text(
        json.dumps({
            "min_score": MIN_SCORE,
            "chunks": section_store
        }, indent=2),
        encoding="utf-8"
    )

    report.extend([
        "",
        "## D3 - Vector Store",
        "",
        "- Saved to data/processed/policy_store.json.",
        "- Each entry contains a policy ID, original text and vector.",
        "- Retrieval sorts chunks by descending cosine similarity.",
        "",
        "## D4 - Retrieval Evaluation",
        "",
        summary.to_markdown(index=False, floatfmt=".2f"),
        "",
        pd.DataFrame(evaluations).to_markdown(index=False),
        "",
        "### Retrieval error analysis",
        "",
        *analyses
    ])

    # D5 and D6 - Prompt construction and hallucination evaluation

    from src.llm import build_prompt, mock_llm, answer, REFUSAL

    example_prompt = build_prompt(
        QUESTIONS[0][0],
        retrieve(QUESTIONS[0][0], store=section_store),
        []
    )

    assert mock_llm(example_prompt) == mock_llm(example_prompt)

    report.extend([
        "",
        "## D5 - Prompt and Mock LLM",
        "",
        "The mock LLM uses only the first context chunk.",
        "It returns a source citation and makes no network calls.",
        "",
        "### Example generated prompt",
        "",
        "```text",
        example_prompt,
        "```"
    ])

    answer_results = []

    correct_answers = 0
    wrong_refusals = 0
    correct_refusals = 0

    for query, policy in QUESTIONS + [
        (query, "Out of scope") for query in OUT_OF_SCOPE
    ]:

        score = retrieve(query, store=section_store)[0]["score"]
        response = answer(query)

        if policy == "Out of scope":
            passed = response == REFUSAL
            correct_refusals += int(passed)
        else:
            passed = response.endswith(f"[{policy}]")
            correct_answers += int(passed)
            wrong_refusals += int(response == REFUSAL)

        answer_results.append({
            "Question": query,
            "Expected": policy,
            "Top-1 score": score,
            "Answer": response,
            "Correct": passed
        })

    report.extend([
        "",
        "## D6 - Hallucination Check",
        "",
        f"- Lowest in-scope top-1 score: {lowest_inside:.6f}",
        f"- Highest out-of-scope top-1 score: {highest_outside:.6f}",
        f"- Selected MIN_SCORE: {MIN_SCORE:.8f}",
        "- The threshold was chosen using the observed score ranges.",
        "- When ranges overlap, refusal of the three unrelated questions "
        "is prioritized.",
        "- Independent queries are needed to validate this threshold.",
        "",
        pd.DataFrame(answer_results).to_markdown(
            index=False, floatfmt=".6f"
        ),
        "",
        f"- Correct policy answers: {correct_answers}/12",
        f"- Incorrect in-scope refusals: {wrong_refusals}/12",
        f"- Correct out-of-scope refusals: {correct_refusals}/3",
        "",
        "## D7 - RAG versus Fine-Tuning",
        "",
        "- Care policies may change frequently.",
        "- RAG retrieves the current policy instead of relying on memorized facts.",
        "- Compensation thresholds can change without retraining a model.",
        "- Updated policy sections only need to be embedded again.",
        "- Source citations make answers easier to verify.",
        "- Fine-tuning would require additional training data and computation.",
        "- RAG reduces unsupported answers by providing relevant context.",
        "- Trained models are better for refund-risk prediction because they "
        "learn statistical patterns from historical orders."
    ])

    (ROOT / "docs/rag_report.md").write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    print("\nCorrect policy answers:", correct_answers, "/12")
    print("Incorrect in-scope refusals:", wrong_refusals, "/12")
    print("Correct out-of-scope refusals:", correct_refusals, "/3")

    print("\nPart D report generated successfully.")