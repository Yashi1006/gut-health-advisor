import faiss
import numpy as np
import google.generativeai as genai
from src.config import EMBED_MODEL
from src.data_loader import load_dataset

def build_vector_store(data_path="data/gut_health_dataset.json", save_path="embeddings/vector_store.faiss"):
    data = load_dataset(data_path)
    texts = [item["response"] for item in data]

    embeddings = []
    for t in texts:
        emb = genai.embed_content(model=EMBED_MODEL, content=t)["embedding"]
        embeddings.append(emb)

    embeddings = np.array(embeddings).astype("float32")

    # Build FAISS index
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)

    # Save to disk
    faiss.write_index(index, save_path)

    return texts, save_path
