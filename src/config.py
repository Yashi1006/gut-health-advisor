import os
import google.generativeai as genai

# Load Gemini API key
API_KEY = "AIzaSyABXH_yOj2ejLfBqzRqzcXvsJarbell5xE"
genai.configure(api_key=API_KEY)

# Models
EMBED_MODEL = "models/embedding-001"
GEN_MODEL = "gemini-1.5-flash"
