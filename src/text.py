from pathlib import Path
from functools import lru_cache
import re
import math

import pandas as pd
import numpy as np
import joblib
import torch
from torch import nn

from nltk.stem import PorterStemmer
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import (
    CountVectorizer, TfidfVectorizer, ENGLISH_STOP_WORDS
)
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    classification_report, confusion_matrix, f1_score
)


ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"

stemmer = PorterStemmer()
stop_words = ENGLISH_STOP_WORDS - {"no", "not", "never"}


# C1 - Text cleaning

def clean_text(s):
    s = str(s).lower()
    s = re.sub(r"https?://\S+|www\.\S+", " ", s)
    s = re.sub(r"\border\s*#?\s*ord\d+|\b#?ord\d+", " ", s)
    s = re.sub(r"[@#]\w+", " ", s)
    s = re.sub(r"[^a-z\s]", " ", s)

    return " ".join(s.split())


def preprocess(s):
    tokens = clean_text(s).split()
    tokens = [word for word in tokens if word not in stop_words]
    tokens = [stemmer.stem(word) for word in tokens]

    return " ".join(tokens)


# C2 - Manual TF-IDF

def tfidf_manual(corpus, doc_index, term):
    documents = [
        doc.split() if isinstance(doc, str) else doc
        for doc in corpus
    ]

    document = documents[doc_index]
    df = sum(term in doc for doc in documents)

    if not document or df == 0:
        return 0.0

    tf = document.count(term) / len(document)
    idf = math.log(len(documents) / df)

    return tf * idf


# Sentence embeddings - reused in Part D

@lru_cache(maxsize=1)
def get_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2", device="cpu")


def embed_texts(texts):
    embeddings = get_embedder().encode(list(texts))
    assert embeddings.shape[1] == 384

    return embeddings


# C5 - Neural network

class TicketMLP(nn.Module):

    def __init__(self):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Linear(384, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 6)
        )

    def forward(self, x):
        return self.layers(x)


# C6 - Ticket classification

def classify_ticket(text):
    saved = torch.load(
        MODELS / "ticket_mlp_v1.pt",
        map_location="cpu",
        weights_only=True
    )

    if saved["selected"] == "TF-IDF":
        model = joblib.load(MODELS / "ticket_tfidf_v1.pkl")

        probabilities = model.predict_proba([preprocess(text)])[0]
        index = probabilities.argmax()

        return str(model.classes_[index]), float(probabilities[index])

    model = TicketMLP()
    model.load_state_dict(saved["weights"])
    model.eval()

    vector = torch.tensor(
        embed_texts([clean_text(text)]), dtype=torch.float32
    )

    with torch.no_grad():
        probabilities = torch.softmax(model(vector), dim=1)[0]

    index = probabilities.argmax().item()

    return saved["labels"][index], probabilities[index].item()


# Helper for Markdown tables

def table(df):
    return df.to_markdown(floatfmt=".4f")


if __name__ == "__main__":

    torch.manual_seed(42)
    torch.set_num_threads(4)

    tickets = pd.read_csv(ROOT / "data/raw/tickets.csv")

    report = ["# Part C - Ticket Text Classification"]

    def section(title, *content):
        report.extend(["", f"## {title}", "", *content])

    # C1 - Clean and preprocess 900 tickets

    tickets["cleaned"] = tickets["ticket_text"].apply(clean_text)
    tickets["processed"] = tickets["ticket_text"].apply(preprocess)

    assert tickets["cleaned"].str.fullmatch(r"[a-z\s]*").all()

    examples = tickets[
        ["ticket_text", "cleaned", "processed"]
    ].head(5)

    words = ["delivery", "received", "quality"]

    stems = pd.DataFrame({
        "Word": words,
        "Stem": [stemmer.stem(word) for word in words],
        "Typical lemma": ["delivery", "receive", "quality"]
    })

    section(
        "C1 - Text Cleaning",
        table(examples),
        "",
        table(stems),
        "",
        "Porter stemming was chosen because it groups related word forms "
        "for ticket classification. Lemmatization retains dictionary forms. "
        "Negation words are preserved because they can change meaning."
    )

    # C2 - Bag of Words and TF-IDF

    corpus = tickets["processed"].tolist()

    bow = CountVectorizer().fit_transform(corpus)
    tfidf = TfidfVectorizer().fit_transform(corpus)

    matrices = []

    for name, matrix in [("BoW", bow), ("TF-IDF", tfidf)]:
        matrices.append({
            "Matrix": name,
            "Vocabulary size": matrix.shape[1],
            "Shape": str(matrix.shape),
            "Zero cells (%)":
                100 * (1 - matrix.nnz / np.prod(matrix.shape))
        })

    matrix_summary = pd.DataFrame(matrices)

    # Manual TF-IDF calculation

    i = next(
        i for i, doc in enumerate(corpus)
        if "refund" in doc.split() and len(set(doc.split())) >= 5
    )

    term = "refund"
    words = corpus[i].split()

    count = words.count(term)
    df = sum(term in doc.split() for doc in corpus)

    tf = count / len(words)
    idf = math.log(len(corpus) / df)

    top_terms = sorted(
        [(word, tfidf_manual(corpus, i, word)) for word in set(words)],
        key=lambda item: (-item[1], item[0])
    )[:5]

    section(
        "C2 - Bag of Words and TF-IDF",
        table(matrix_summary),
        "",
        f"- Ticket: {tickets.loc[i, 'ticket_text']}",
        f"- Processed text: {corpus[i]}",
        f"- TF = {count}/{len(words)} = {tf:.6f}",
        f"- IDF = ln({len(corpus)}/{df}) = {idf:.6f}",
        f"- TF-IDF = {tf:.6f} x {idf:.6f} "
        f"= {tfidf_manual(corpus, i, term):.6f}",
        "",
        "Five highest-scoring terms:",
        "",
        table(pd.DataFrame(top_terms, columns=["Term", "TF-IDF"]))
    )

    # C3 - Class distribution

    distribution = tickets["category"].value_counts()

    section(
        "C3 - Class Distribution",
        table(distribution.to_frame("Count"))
    )

    print("\nTicket distribution:")
    print(distribution)

    # Common training and testing split

    labels = sorted(set(map(str, tickets["category"])))

    train_idx, test_idx = train_test_split(
        np.arange(len(tickets)),
        test_size=0.2,
        random_state=42,
        stratify=tickets["category"]
    )

    y_train = tickets.loc[train_idx, "category"].tolist()
    y_test = tickets.loc[test_idx, "category"].tolist()

    print("\nTraining tickets:", len(train_idx))
    print("Testing tickets:", len(test_idx))

    # C4 - TF-IDF + Logistic Regression

    lr = make_pipeline(
        TfidfVectorizer(),
        LogisticRegression(max_iter=1000, random_state=42)
    )

    lr.fit(tickets.loc[train_idx, "processed"], y_train)

    lr_pred = lr.predict(tickets.loc[test_idx, "processed"])

    joblib.dump(lr, MODELS / "ticket_tfidf_v1.pkl")

    # C5 - Sentence embeddings + MLP

    embeddings = embed_texts(tickets["cleaned"])

    print("\nEmbedding shape:", embeddings.shape)

    X_train = torch.tensor(embeddings[train_idx], dtype=torch.float32)
    X_test = torch.tensor(embeddings[test_idx], dtype=torch.float32)

    targets = torch.tensor(
        [labels.index(label) for label in y_train],
        dtype=torch.long
    )

    mlp = TicketMLP()

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(mlp.parameters(), lr=0.005)

    losses = []

    mlp.train()

    for epoch in range(1, 101):

        optimizer.zero_grad()
        outputs = mlp(X_train)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        if epoch % 10 == 0:
            losses.append({"Epoch": epoch, "Loss": loss.item()})
            print(f"Epoch {epoch}: Loss = {loss.item():.4f}")

    mlp.eval()

    with torch.no_grad():
        train_pred = mlp(X_train).argmax(dim=1).tolist()
        test_pred = mlp(X_test).argmax(dim=1).tolist()

    mlp_train_pred = [labels[i] for i in train_pred]
    mlp_pred = [labels[i] for i in test_pred]

    # Evaluate both classifiers

    scores = {}
    class_f1 = {}

    for name, predictions in [
        ("TF-IDF", lr_pred),
        ("MLP", mlp_pred)
    ]:

        metrics = pd.DataFrame(
            classification_report(
                y_test, predictions,
                labels=labels,
                output_dict=True,
                zero_division=0
            )
        ).T

        matrix = pd.DataFrame(
            confusion_matrix(y_test, predictions, labels=labels),
            index=labels,
            columns=labels
        )

        scores[name] = f1_score(y_test, predictions, average="macro")
        class_f1[name] = metrics.loc[labels, "f1-score"]

        assert (matrix.sum(axis=1) == 30).all()

        if name == "TF-IDF":
            section(
                "C4 - TF-IDF and Logistic Regression",
                "- Stratified 80/20 split with random_state=42.",
                f"- Training tickets: {len(y_train)}",
                f"- Testing tickets: {len(y_test)}",
                "- Training-only TF-IDF fitting on preprocessed text."
            )
        else:
            section(
                "C5 - Sentence Embeddings and PyTorch",
                f"- Embedding shape: {embeddings.shape}",
                "- Architecture: 384 -> 128 -> 6.",
                "- ReLU activation and dropout of 0.2 to reduce overfitting.",
                "- Adam optimizer with learning rate 0.005.",
                "- CrossEntropyLoss uses raw logits and integer labels.",
                "- Training epochs: 100.",
                "- Evaluation mode with no gradient updates.",
                "",
                "### Training loss",
                "",
                table(pd.DataFrame(losses))
            )

        report.extend([
            "",
            table(metrics),
            "",
            "### Confusion matrix",
            "",
            table(matrix),
            "",
            f"Macro-F1: {scores[name]:.4f}"
        ])

    train_f1 = f1_score(y_train, mlp_train_pred, average="macro")

    gap = train_f1 - scores["MLP"]

    report.extend([
        "",
        f"- Training macro-F1: {train_f1:.4f}",
        f"- Test macro-F1: {scores['MLP']:.4f}",
        f"- Train-test gap: {gap:.4f}",
        f"Training loss changed from {losses[0]['Loss']:.4f} "
        f"to {losses[-1]['Loss']:.4f}, showing the model's training progress.",
        (
            "The train-test gap suggests possible overfitting."
            if gap > 0.05
            else "The train-test gap shows limited evidence of overfitting."
        )
    ])

    # C6 - Compare classifiers

    comparison = pd.DataFrame(class_f1)
    comparison.loc["Macro-F1"] = scores

    selected = max(scores, key=scores.get)

    torch.save({
        "weights": mlp.state_dict(),
        "labels": labels,
        "selected": selected
    }, MODELS / "ticket_mlp_v1.pt")

    print("\nClassifier comparison:")
    print(comparison.round(4))

    print("\nSelected classifier:", selected)

    # Find at least five distinct classification errors

    errors = []
    seen = set()

    predictions = {"TF-IDF": lr_pred, "MLP": mlp_pred}

    for name in sorted(scores, key=scores.get, reverse=True):

        for idx, actual, pred in zip(
            test_idx, y_test, predictions[name]
        ):

            text = tickets.loc[idx, "ticket_text"]

            if actual == pred or text in seen:
                continue

            seen.add(text)

            cause = (
                "Secondary distracting complaint"
                if " also " in text.lower()
                else f"Possible vocabulary overlap: {actual} and {pred}"
            )

            errors.append({
                "Classifier": name,
                "Ticket": text,
                "Actual": actual,
                "Predicted": pred,
                "Likely cause": cause
            })

            if len(errors) == 5:
                break

        if len(errors) == 5:
            break

    section(
        "C6 - Model Comparison and Error Analysis",
        table(comparison),
        "",
        table(pd.DataFrame(errors)),
        "",
        f"- Selected classifier: {selected}.",
        "- Selected using the highest test macro-F1.",
        "- Test-based selection requires independent future validation."
    )

    # Save the report

    (ROOT / "docs/text_report.md").write_text(
        "\n".join(report), encoding="utf-8"
    )

    # Final prediction test

    sample = classify_ticket("my order has not arrived and it is late")

    print("\nSample classification:", sample)
    print("Distinct errors analysed:", len(errors))
    print("Part C report generated successfully.")