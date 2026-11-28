# Switch provider to "qwen" once hackathon credits are available

from sentence_transformers import SentenceTransformer
import numpy as np


class Embedder:
    def __init__(self, provider: str = "sentence-transformers", model_name: str = None):
        """
        Initialize the embedder with a specific provider and model.

        Args:
            provider: "sentence-transformers" (local) or "qwen" (API, future)
            model_name: model to use. Defaults to all-MiniLM-L6-v2 for sentence-transformers.
        """
        self.provider = provider

        if provider == "sentence-transformers":
            self.model_name = model_name or "all-MiniLM-L6-v2"
            self.model = SentenceTransformer(self.model_name)

        elif provider == "qwen":
            # Placeholder — wire Qwen embedding API here once credits available
            # Will use openai-compatible client with different base_url
            raise NotImplementedError("Qwen provider not yet implemented")

        else:
            raise ValueError(f"Unknown provider: {provider}")

    def embed(self, texts: list[str]) -> list[list[float]]:
        """
        Generate embedding vectors for a list of texts.

        Args:
            texts: list of strings to embed

        Returns:
            list of embedding vectors (each vector is a list of floats)
        """
        if self.provider == "sentence-transformers":
            embeddings = self.model.encode(texts, convert_to_numpy=True)
            return embeddings.tolist()