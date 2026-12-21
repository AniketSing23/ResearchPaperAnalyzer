
import faiss
import numpy as np
import re
from sentence_transformers import SentenceTransformer


EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

BGE_QUERY_PREFIX = (
    "Represent this sentence for searching relevant passages: "
)

BATCH_SIZE = 32
TOKEN_RE = re.compile(r"[a-z0-9]+")
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "how", "in", "into", "is", "it", "of", "on", "or", "that", "the",
    "their", "this", "to", "was", "were", "what", "which", "with"
}


class VectorStore:
    def __init__(self):
        self.model = SentenceTransformer(
            EMBEDDING_MODEL,
            device="cpu"
        )

        self.index = None
        self.chunks = []

    def build(self, chunks):
        if not chunks:
            raise ValueError(
                "No chunks available to build the index."
            )

        self.chunks = chunks

        texts = [
            f"Section: {chunk.heading or 'General Section'}\n{chunk.text.strip()}"
            for chunk in chunks
        ]

        if any(not text for text in texts):
            raise ValueError(
                "One or more chunks contain empty text."
            )

        embeddings = self.model.encode(
            texts,
            batch_size=BATCH_SIZE,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        embeddings = np.asarray(
            embeddings,
            dtype=np.float32
        )

        if embeddings.ndim != 2 or len(embeddings) != len(chunks):
            raise ValueError(
                "Embedding generation returned an unexpected shape."
            )

        dimension = embeddings.shape[1]

        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(embeddings)

        print(
            f"FAISS index created with {self.index.ntotal} vectors."
        )

    def search(self, query, top_k=8):
        return self.search_many([query], top_k=top_k)[0]

    def search_many(self, queries, top_k=8):
        if self.index is None:
            raise ValueError(
                "Build the vector index before searching."
            )

        if not queries or any(not query or not query.strip() for query in queries):
            raise ValueError(
                "Search query cannot be empty."
            )

        if top_k <= 0:
            raise ValueError(
                "top_k must be greater than zero."
            )

        query_embedding = self.model.encode(
            [BGE_QUERY_PREFIX + query.strip() for query in queries],
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        query_embedding = np.asarray(
            query_embedding,
            dtype=np.float32
        )

        search_k = min(
            max(top_k * 8, 40),
            self.index.ntotal
        )

        scores, indices = self.index.search(
            query_embedding,
            search_k
        )

        all_results = []
        for query, row_scores, row_indices in zip(queries, scores, indices):
            query_terms = {
                token for token in TOKEN_RE.findall(query.lower())
                if token not in STOP_WORDS and len(token) > 2
            }
            results = []
            for score, idx in zip(row_scores, row_indices):
                if idx < 0:
                    continue
                chunk = self.chunks[idx]
                passage_terms = {
                    token for token in TOKEN_RE.findall(
                        f"{chunk.heading} {chunk.text}".lower()
                    )
                    if token not in STOP_WORDS and len(token) > 2
                }
                lexical = (
                    len(query_terms & passage_terms) / len(query_terms)
                    if query_terms else 0.0
                )
                boost = float(getattr(chunk, "boost_score", 1.0))
                adjusted = (
                    float(score)
                    + 0.10 * lexical
                    + 0.025 * (boost - 1.0)
                )
                results.append((adjusted, chunk))
            results.sort(key=lambda item: item[0], reverse=True)
            all_results.append([chunk for _, chunk in results[:top_k]])
        return all_results
