from sentence_transformers import SentenceTransformer

from .device import device


class EmbeddingModel:
    """Sentence embedding model used to vectorize knowledge base entries."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        self.model = SentenceTransformer(model_name).to(device)

    def embed_documents(self, texts):
        return self.model.encode(texts)

    def embed_query(self, text):
        return self.model.encode([text])[0]
