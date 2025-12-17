# ingest.py
# pip install pymupdf tiktoken supabase tqdm python-dotenv sentence-transformers torch

import os, re
import fitz  # PyMuPDF
import tiktoken
from supabase import create_client, Client
from tqdm import tqdm
from dotenv import load_dotenv, find_dotenv
from sentence_transformers import SentenceTransformer # CHANGED: Import the new library

# ---- Load environment
load_dotenv(find_dotenv(usecwd=True))

SUPABASE_URL = os.environ["SUPABASE_URL"]
SUPABASE_SERVICE_ROLE_KEY = os.environ["SUPABASE_SERVICE_ROLE_KEY"]
# REMOVED: No API key needed for local models

# ---- Config
PDF_PATH = "human-nutrition-text.pdf"
DOC_ID = "nutrition-v1"
# CHANGED: Use a local Sentence Transformer model
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2" 
BATCH_INSERT = 200

# Sentence chunking params (can remain the same)
SENTS_PER_CHUNK = 20
SENT_OVERLAP = 2
MAX_TOKENS = 1300
MIN_TOKENS = 50

enc = tiktoken.get_encoding("cl100k_base")

# --- All helper functions (clean_text, split_sentences, etc.) remain the same ---

def clean_text(t: str) -> str:
    # (No changes to this function)
    t = t.replace("\r", " ")
    t = re.sub(r"-\s*\n\s*", "", t)
    t = re.sub(r"\s+\n", "\n", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = t.replace("\n", " ").strip()
    return t

def split_sentences(text: str):
    # (No changes to this function)
    sents = re.split(r'(?<=[.!?])\s+', text.strip())
    return [s.strip() for s in sents if s.strip()]

def chunk_page_by_sentences(text: str,
                            sents_per_chunk: int = SENTS_PER_CHUNK,
                            overlap: int = SENT_OVERLAP,
                            max_tokens: int = MAX_TOKENS,
                            min_tokens: int = MIN_TOKENS):
    # (No changes to this function)
    sents = split_sentences(text)
    i = 0
    step = max(1, sents_per_chunk - overlap)
    while i < len(sents):
        piece = sents[i:i + sents_per_chunk]
        if not piece: break
        chunk = " ".join(piece)
        ids = enc.encode(chunk)
        while max_tokens and len(ids) > max_tokens and len(piece) > 1:
            piece = piece[:-1]
            chunk = " ".join(piece)
            ids = enc.encode(chunk)
        if len(ids) >= min_tokens: yield chunk
        i += step

def pdf_pages(path: str):
    # (No changes to this function)
    doc = fitz.open(path)
    try:
        for i in range(len(doc)):
            txt = doc[i].get_text("text") or ""
            yield (i + 1, clean_text(txt))
    finally:
        doc.close()

def main():
    sb: Client = create_client(SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY)

    # Optional: keep the table clean for this document
    sb.table("chunks").delete().eq("doc_id", DOC_ID).execute()

    # --- MODEL LOADING ---
    print(f"Loading local embedding model: {EMBED_MODEL_NAME}")
    # The first time you run this, it will download the model (a few hundred MB)
    embed_model = SentenceTransformer(EMBED_MODEL_NAME)
    
    print("Reading PDF by pages...")
    pages = list(pdf_pages(PDF_PATH))

    inputs, metas = [], []
    print("Chunking...")
    for page, text in pages:
        if not text: continue
        for chunk in chunk_page_by_sentences(text):
            inputs.append(chunk)
            metas.append({"page": page, "source": PDF_PATH})

    print(f"✅ Built {len(inputs)} chunks from {PDF_PATH}")

    # --- ENTIRE EMBEDDING SECTION REPLACED ---
    print("Generating embeddings with local model...")
    vectors = embed_model.encode(
        inputs, 
        show_progress_bar=True,
        batch_size=128 # You can adjust this based on your machine's RAM
    )
    # The output is a numpy array, convert it to a list of lists
    vectors = [v.tolist() for v in vectors]
    # --- END OF REPLACED SECTION ---

    rows = []
    for idx, (content, emb, meta) in enumerate(zip(inputs, vectors, metas)):
        rows.append({
            "doc_id": DOC_ID, "chunk_index": idx, "content": content,
            "metadata": meta, "embedding": emb
        })

    print("Uploading to Supabase...")
    for j in tqdm(range(0, len(rows), BATCH_INSERT), desc="Uploading"):
        sb.table("chunks").insert(rows[j:j+BATCH_INSERT]).execute()

    print(f"🎉 Done! Inserted {len(rows)} chunks for doc_id={DOC_ID}")

if __name__ == "__main__":
    main()