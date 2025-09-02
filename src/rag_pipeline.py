import google.generativeai as genai
from src.config import GEN_MODEL

def gut_health_coach(query, retriever):
    docs = retriever.search(query, top_k=3)
    context = "\n".join(docs)

    prompt = f"""
    You are a friendly gut health coach. 
    Speak with warmth, reassurance, and scientific accuracy.
    Keep answers concise: no more than 4–5 sentences. 
    Focus on 1–2 key suggestions, not long lists.

    Context:
    {context}

    User Question: {query}

    Answer kindly, avoid jargon unless explained.
    """

    model = genai.GenerativeModel(GEN_MODEL)
    response = model.generate_content(prompt)
    return response.text
