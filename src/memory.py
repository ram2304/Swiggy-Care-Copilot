import re

from src.text import embed_texts
from src.rag import cosine_sim


MAX_CONTEXT_TOKENS = 150


class Memory:

    def __init__(self):
        self.buffer = []
        self.key_facts = {}
        self.vector_memory = []

    def update_facts(self, message):

        name = re.search(
            r"\b(?:I am|my name is)\s+([A-Za-z]+)",
            message, re.I
        )

        city = re.search(
            r"\bfrom\s+([A-Za-z]+)",
            message, re.I
        )

        order = re.search(r"\bORD\d{6}\b", message)

        if name:
            self.key_facts["name"] = name.group(1)

        if city:
            self.key_facts["city"] = city.group(1)

        if order:
            self.key_facts["last_order_id"] = order.group()

    def add_turn(self, message, answer):

        self.buffer.append({
            "role": "user",
            "text": message
        })

        self.buffer.append({
            "role": "AI",
            "text": answer
        })

        vector = embed_texts([message])[0]

        self.vector_memory.append({
            "turn": len(self.vector_memory) + 1,
            "text": message,
            "vector": vector
        })

    def history_for_prompt(self):

        history = []
        tokens = 0

        for item in reversed(self.buffer):

            size = len(item["text"].split())

            if tokens + size > MAX_CONTEXT_TOKENS:
                break

            history.append(item)
            tokens += size

        return list(reversed(history))

    def recall(self, query, k=2):

        if not self.vector_memory:
            return []

        query_vector = embed_texts([query])[0]

        results = []

        for item in self.vector_memory:
            results.append({
                "turn": item["turn"],
                "text": item["text"],
                "score": cosine_sim(query_vector, item["vector"])
            })

        return sorted(
            results,
            key=lambda result: result["score"],
            reverse=True
        )[:k]