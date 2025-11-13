import os
from typing import List
from openai import OpenAI


class EmbeddingClient:
    def __init__(self):
        self.base_url = os.getenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
        self.api_key = os.getenv("OPENAI_API_KEY", "ollama")
        # Ollama 常用嵌入模型：nomic-embed-text / all-minilm
        self.embed_model = os.getenv("EMBED_MODEL", "nomic-embed-text")
        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        resp = self.client.embeddings.create(model=self.embed_model, input=texts, timeout=60)
        return [item.embedding for item in resp.data]