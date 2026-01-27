import json
import re
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# =====================================================
# CONFIG
# =====================================================
CONTENT_FIELD = "content"

CRIME_SYNONYMS = {
    "ಗಾಂಜಾ ಸೇವನೆ": ["ಗಾಂಜಾ", "ಗಾಂಜಾ ಸೇವನೆ", "NDPS"],
    "ಮಟ್ಕಾ ಜುಗಾರಿ": ["ಮಟ್ಕಾ", "ಜುಗಾರಿ"],
    "ಅಸ್ವಾಭಾವಿಕ ಮರಣ": ["ಅಸ್ವಾಭಾವಿಕ ಮರಣ"],
    "ಅಪಘಾತ": ["ಅಪಘಾತ"],
    "ಕಳ್ಳತನ": ["ಕಳ್ಳತನ"],
    "ಹತ್ಯೆ": ["ಹತ್ಯೆ"]
}

# =====================================================
# Load embedding model
# =====================================================
embed_model = SentenceTransformer("paraphrase-multilingual-mpnet-base-v2")

# =====================================================
# Helpers
# =====================================================
def normalize_query(q: str) -> str:
    q = q.lower()
    replacements = {
        "ganja": "ಗಾಂಜಾ",
        "drug": "ಗಾಂಜಾ",
        "matka": "ಮಟ್ಕಾ",
        "gambling": "ಜುಗಾರಿ",
        "death": "ಅಸ್ವಾಭಾವಿಕ ಮರಣ",
        "unnatural death": "ಅಸ್ವಾಭಾವಿಕ ಮರಣ",
        "accident": "ಅಪಘಾತ",
        "theft": "ಕಳ್ಳತನ",
        "murder": "ಹತ್ಯೆ",
    }
    for k, v in replacements.items():
        q = q.replace(k, v)
    return q.strip()

def detect_crime(query: str):
    for crime, keys in CRIME_SYNONYMS.items():
        for k in keys:
            if k in query:
                return crime, keys
    return None, None

def extract_case_and_fir(text: str):
    case_ids = re.findall(r"ಅಪರಾಧ\s*ದಾಖಲೆ\s*(\d+)", text)
    firs = re.findall(r"\b\d+/\d{4}\b", text)
    return [(cid, fir) for cid in case_ids for fir in firs]

def extract_single_case_query(query: str):
    cid = re.search(r"ಅಪರಾಧ\s*-\s*ದಾಖಲೆ\s*(\d+)", query)
    fir = re.search(r"\b\d+/\d{4}\b", query)
    if cid and fir:
        return cid.group(1), fir.group(0)
    return None, None

def avg_similarity(query_vec, texts):
    if not texts:
        return 0.0
    text_vecs = embed_model.encode(texts)
    scores = cosine_similarity(query_vec, text_vecs)[0]
    return float(np.mean(scores))

# =====================================================
# LOAD DATA
# =====================================================
with open("vector_store/metadata.json", "r", encoding="utf-8") as f:
    metadata = json.load(f)

# =====================================================
# INPUT
# =====================================================
raw_query = input("👮 Enter your question (Kannada / English): ").strip()
query = normalize_query(raw_query)
query_vec = embed_model.encode([query])

# =====================================================
# MODE 2: SINGLE CASE DRILL-DOWN
# =====================================================
req_case_id, req_fir = extract_single_case_query(query)

if req_case_id and req_fir:
    matched_texts = []

    for record in metadata:
        text = record.get(CONTENT_FIELD, "")
        if f"ಅಪರಾಧ ದಾಖಲೆ {req_case_id}" in text and req_fir in text:
            matched_texts.append(text)

    if not matched_texts:
        print("❌ ಕೇಳಿದ ಅಪರಾಧ ದಾಖಲೆ ಲಭ್ಯವಿಲ್ಲ.")
        exit()

    score = avg_similarity(query_vec, matched_texts)

    print("\n🧠 LLaMA Answer:\n")
    print("ಠಾಣೆ: ಮಣಿಪಾಲ ಪೊಲೀಸ್ ಠಾಣೆ\n")
    print(f"ಅಪರಾಧ - ದಾಖಲೆ {req_case_id} - {req_fir}\n")
    print("ಪೂರ್ಣ ಪ್ರಕರಣ ವಿವರ:\n")

    for t in matched_texts:
        print(t.strip())
        print("\n" + "-" * 60 + "\n")

    exit()

# =====================================================
# MODE 1: CRIME LISTING
# =====================================================
crime, keywords = detect_crime(query)
if not crime:
    print("❌ ಅಪರಾಧದ ಸ್ವರೂಪ ಗುರುತಿಸಲಾಗಲಿಲ್ಲ.")
    exit()

case_fir_map = {}
all_texts = []

for record in metadata:
    text = record.get(CONTENT_FIELD, "")
    if not any(k in text for k in keywords):
        continue

    all_texts.append(text)

    for cid, fir in extract_case_and_fir(text):
        if fir not in case_fir_map:
            case_fir_map[fir] = cid

if not case_fir_map:
    print("❌ ಕೇಳಿದ ಅಪರಾಧಕ್ಕೆ ಸಂಬಂಧಿಸಿದ ದಾಖಲೆಗಳು ಲಭ್ಯವಿಲ್ಲ.")
    exit()

score = avg_similarity(query_vec, all_texts)

sorted_items = sorted(
    case_fir_map.items(),
    key=lambda x: (int(x[0].split("/")[1]), int(x[0].split("/")[0]))
)

# =====================================================
# OUTPUT
# =====================================================
print("\n🧠 LLaMA Answer:\n")
print("ಠಾಣೆ: ಮಣಿಪಾಲ ಪೊಲೀಸ್ ಠಾಣೆ\n")
print("ಅಪರಾಧ ಕ್ರಮಾಂಕಗಳು:")

for idx, (fir, cid) in enumerate(sorted_items, start=1):
    print(f"{idx}. ಅಪರಾಧ - ದಾಖಲೆ {cid} - {fir}")

print(f"\nOverall Similarity Score: {score:.2f}")
print(f"\nಅಪರಾಧದ ಸ್ವರೂಪ: {crime} ಪ್ರಕರಣಗಳು")
