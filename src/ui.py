import gradio as gr
import os
from src.retriever import Retriever
from src.rag_pipeline import gut_health_coach
from src.embed_store import build_vector_store

# Ensure embeddings folder exists
os.makedirs("embeddings", exist_ok=True)

# Build FAISS index + texts
texts, index_path = build_vector_store()
retriever = Retriever(index_path, texts)

def chat(query):
    return gut_health_coach(query, retriever)

gr.Interface(
    fn=chat,
    inputs="text",
    outputs="text",
    title="Gut Health Coach",
    description="Ask me anything about gut health."
).launch()
