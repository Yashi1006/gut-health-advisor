import json

def load_dataset(path="data/gut_health_dataset.json"):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)   # list of {instruction, response}
