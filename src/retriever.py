import faiss
import numpy as np
import google.generativeai as genai
from src.config import EMBED_MODEL

class Retriever:
    def __init__(self, index_path, texts):
        self.index = faiss.read_index(index_path)
        self.texts = texts

    def search(self, query, top_k=3):
        q_emb = genai.embed_content(model=EMBED_MODEL, content=query)["embedding"]
        q_emb = np.array([q_emb]).astype("float32")
        D, I = self.index.search(q_emb, top_k)
        return [self.texts[i] for i in I[0]]
