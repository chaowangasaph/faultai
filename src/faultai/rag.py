import json
import os

import numpy as np

DEFAULT_KNOWLEDGE_PATH = "data/knowledge/default.json"

SAMPLE_KNOWLEDGE = [
    {
        "fault_type": "broken insulator",
        "content": "Insulator breakage is usually caused by mechanical stress or aging. Replace it as soon as possible and check whether the fittings are loose. Risk level: high",
    },
    {
        "fault_type": "flashover damage",
        "content": "Flashover is usually caused by contamination or humidity. Check the insulation level and add protective measures. Risk level: high",
    },
    {
        "fault_type": "bird nest",
        "content": "A bird nest on equipment can cause rust, short circuit, or discharge. Clean it promptly and install bird repellent devices. Risk level: medium",
    },
    {
        "fault_type": "flashover damage",
        "content": "Flashover discharge is usually triggered by heavy surface contamination in humid air (dense fog, drizzle). Maintenance recommendation: clean surface contamination and spray RTV anti-flashover coating on the insulator surface. Risk level: medium",
    },
]


class RAGEngine:
    """Local, lightweight retrieval-augmented generation engine.

    Vectorizes the whole knowledge base once at init and keeps it in memory,
    then retrieves the most similar entries for a query using cosine similarity.
    """

    def __init__(self, embedding_model, knowledge_path: str = DEFAULT_KNOWLEDGE_PATH):
        self.embedding_model = embedding_model

        if not os.path.exists(knowledge_path):
            os.makedirs(os.path.dirname(knowledge_path), exist_ok=True)
            with open(knowledge_path, "w", encoding="utf-8") as f:
                json.dump(SAMPLE_KNOWLEDGE, f, ensure_ascii=False, indent=4)

        with open(knowledge_path, "r", encoding="utf-8") as f:
            self.knowledge = json.load(f)

        self.texts = [item["content"] for item in self.knowledge]
        self.embeddings = np.array(
            self.embedding_model.embed_documents(self.texts)
        )

    def retrieve(self, query, top_k: int = 1):
        query_vec = np.array(self.embedding_model.embed_query(query))

        scores = np.dot(self.embeddings, query_vec) / (
            np.linalg.norm(self.embeddings, axis=1) * np.linalg.norm(query_vec) + 1e-8
        )

        idx = np.argsort(scores)[-top_k:][::-1]
        return [self.texts[i] for i in idx]
