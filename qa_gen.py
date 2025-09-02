import requests
from bs4 import BeautifulSoup
import google.generativeai as genai
import json
import pandas as pd
import time
from dotenv import load_dotenv
import os
import re

# --------------------------
# LOAD ENV AND GEMINI
# --------------------------
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
genai.configure(api_key=api_key)
model = genai.GenerativeModel("gemini-1.5-flash")

# --------------------------
# LOAD URLS FROM FILE
# --------------------------
def load_urls(file_path="urls.txt"):
    """Read URLs from a text file, one per line."""
    try:
        with open(file_path, "r") as f:
            urls = [line.strip() for line in f if line.strip()]
        return urls
    except FileNotFoundError:
        print(f"❌ URL file {file_path} not found.")
        return []

URLS = load_urls()

# --------------------------
# FUNCTIONS
# --------------------------

def scrape_article(url):
    """Scrape main text from a health article with browser headers."""
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"
    }
    clean_url = url.split("#")[0]  # Remove fragment identifiers

    try:
        response = requests.get(clean_url, headers=headers, timeout=10)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        paragraphs = [p.get_text().strip() for p in soup.find_all("p")]
        text = " ".join(paragraphs)
        if not text:
            print(f"⚠️ No text found at {clean_url}")
        return text
    except Exception as e:
        print(f"❌ Failed to scrape {clean_url}: {e}")
        return ""

def extract_json(text):
    """Extract the first JSON array/object from model output."""
    # Remove code fences like ```json ... ```
    text = re.sub(r"```json|```", "", text).strip()

    # Try to find a JSON block (array or object)
    match = re.search(r"\[.*\]|\{.*\}", text, re.DOTALL)
    if match:
        return match.group(0)
    return text  # fallback


def generate_qa_pairs(article_text, url):
    if not article_text:
        return []

    snippet = article_text[:3000]

    prompt = f"""
You are a caring gut health coach.
Extract 5–7 Q&A pairs from the text below.
Return ONLY a JSON array of objects like:
[
  {{ "instruction": "user question?", "response": "empathetic science-based answer" }}
]

Rules:
- Do not include explanations or markdown fences.
- Make sure the JSON is valid.
- Tone: warm, empathetic, supportive, like August AI.

Return ONLY raw JSON” in prompt (no explanations).

Text from {url}:
{snippet}
"""

    try:
        response = model.generate_content(prompt)
        text = response.text.strip()

        # Extract and clean JSON
        clean_json = extract_json(text)

        qa_pairs = json.loads(clean_json)
        return qa_pairs

    except json.JSONDecodeError:
        print(f"❌ Gemini returned invalid JSON for {url}:\n{text[:500]}")
        return []
    except Exception as e:
        print(f"❌ Gemini failed for {url}: {e}")
        return []

# --------------------------
# MAIN PIPELINE
# --------------------------

all_qa_pairs = []

for url in URLS:
    print(f"🔍 Processing: {url}")
    text = scrape_article(url)
    qa_pairs = generate_qa_pairs(text, url)
    if qa_pairs:
        all_qa_pairs.extend(qa_pairs)
    time.sleep(2)  # polite delay to avoid rate limits

# --------------------------
# SAVE DATASET
# --------------------------

# Ensure data folder exists
os.makedirs("data", exist_ok=True)

if all_qa_pairs:
    save_path = os.path.join("data", "gut_health_dataset.json")
    with open(save_path, "w") as f:
        json.dump(all_qa_pairs, f, indent=2)

    # Uncomment if you also want CSV
    # df = pd.DataFrame(all_qa_pairs)
    # df.to_csv(os.path.join("data", "gut_health_dataset.csv"), index=False)

    print(f"✅ Saved {len(all_qa_pairs)} Q&A pairs to {save_path}")
else:
    print("⚠️ No Q&A pairs generated.")

