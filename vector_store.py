
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

BGE_QUERY_PREFIX = (
    "Represent this sentence for searching relevant passages: "
)

BATCH_SIZE = 32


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
            chunk.text.strip()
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
        if self.index is None:
            raise ValueError(
                "Build the vector index before searching."
            )

        if not query or not query.strip():
            raise ValueError(
                "Search query cannot be empty."
            )

        if top_k <= 0:
            raise ValueError(
                "top_k must be greater than zero."
            )

        query_embedding = self.model.encode(
            [BGE_QUERY_PREFIX + query.strip()],
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        query_embedding = np.asarray(
            query_embedding,
            dtype=np.float32
        )

        search_k = min(
            top_k * 3,
            self.index.ntotal
        )

        scores, indices = self.index.search(
            query_embedding,
            search_k
        )

        results = []

        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue

            chunk = self.chunks[idx]

            # FAISS uses cosine similarity because embeddings
            # are normalized and IndexFlatIP is used.
            similarity = float(score)

            # Apply section importance without replacing the
            # original semantic similarity score.
            adjusted_score = similarity * float(
                getattr(chunk, "boost_score", 1.0)
            )

            results.append(
                (adjusted_score, chunk)
            )

        results.sort(
            key=lambda item: item[0],
            reverse=True
        )

        return [
            chunk
            for _, chunk in results[:top_k]
        ]
