"""Small lexical reference retriever; no extra dependencies or model downloads."""

import math
import re
from collections import Counter
from copy import deepcopy

from src.evaluation._common import pair


def _tokens(text):
    return re.findall(r"\b\w+\b", text.casefold(), flags=re.UNICODE)


class TfidfBaseline:
    """Word unigrams, raw TF, smoothed IDF, L2 normalization, cosine.

    The vocabulary and IDF are fitted ONLY on the exact chunks of the
    pinned index; questions/annotations never enter fit. Zero-overlap
    results are not returned. Equal scores break ties by chunk position.
    """

    def __init__(self, chunks: list[dict]):
        if not isinstance(chunks, list) or not chunks:
            raise ValueError("TF-IDF requires a nonempty chunk list")
        self._chunks = deepcopy(chunks)
        ids = set()
        terms = []
        df = Counter()
        for chunk in self._chunks:
            pair(chunk)
            if (not isinstance(chunk.get("chunk_id"), str) or not chunk["chunk_id"]
                    or chunk["chunk_id"] in ids
                    or not isinstance(chunk.get("text"), str) or not chunk["text"].strip()):
                raise ValueError("Invalid/duplicate chunk")
            ids.add(chunk["chunk_id"])
            counts = Counter(_tokens(chunk["text"]))
            terms.append(counts)
            df.update(counts.keys())
        n = len(self._chunks)
        self._idf = {word: 1.0 + math.log((1 + n) / (1 + count))
                     for word, count in df.items()}
        self._vectors = [self._vector(counts) for counts in terms]

    def _vector(self, counts):
        values = {word: tf * self._idf[word]
                  for word, tf in counts.items() if word in self._idf}
        norm = math.sqrt(sum(x * x for x in values.values()))
        return {word: value / norm for word, value in values.items()} if norm else {}

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a nonempty string")
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        vector = self._vector(Counter(_tokens(query)))
        if not vector:
            return []
        ranked = []
        for i, chunk_vector in enumerate(self._vectors):
            score = sum(weight * chunk_vector.get(word, 0.0)
                        for word, weight in vector.items())
            if score > 0:
                ranked.append((min(1.0, score), i))
        ranked.sort(key=lambda x: (-x[0], x[1]))
        return [{**deepcopy(self._chunks[i]), "score": score, "rank": rank}
                for rank, (score, i) in enumerate(ranked[:top_k], 1)]
