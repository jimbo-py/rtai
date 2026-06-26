import os
import numpy as np
import faiss
import torch
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
import mysql.connector
from pathlib import Path
import shutil

# ─────────────────────────────────────────────────────────────
# CONFIG & PATH RESOLUTION
# ─────────────────────────────────────────────────────────────

DB_CONFIG = {
    "host": "localhost",
    "user": "root", 
    "password": "Iqueen18!",
    "database": "rt4database_jun26",
}

# Automatically detect the folder where this script lives
SCRIPT_DIR = Path(__file__).resolve().parent

# Define and create the absolute subfolder path safely
SUBFOLDER_DIR = SCRIPT_DIR / "qa_data"
SUBFOLDER_DIR.mkdir(parents=True, exist_ok=True)

# Target files in the script directory (for legacy movement check)
current_index      = SCRIPT_DIR / "faiss_index.bin"
current_embeddings = SCRIPT_DIR / "embeddings.npy"
current_ids        = SCRIPT_DIR / "ticket_ids.npy"

target_files = [current_index, current_embeddings, current_ids]

# Move any loose historical files into the dedicated qa_data folder
for file_path in target_files:
    if file_path.is_file():
        destination = SUBFOLDER_DIR / file_path.name
        # str() ensures Windows compatibility with shutil
        shutil.move(str(file_path), str(destination))
        print(f"Successfully moved {file_path.name} -> {SUBFOLDER_DIR.name}/")
    else:
        pass # Cleaned up terminal noise for missing legacy files

# Target paths for FAISS and NumPy generations
INDEX_FILE      = str(SUBFOLDER_DIR / "faiss_index.bin")
EMBEDDINGS_FILE = str(SUBFOLDER_DIR / "embeddings.npy")
IDS_FILE        = str(SUBFOLDER_DIR / "ticket_ids.npy")

MODEL_NAME      = "BAAI/bge-large-en-v1.5"
BATCH_SIZE      = 32   # safer for RTX 3060 12GB with bge-large

# ─────────────────────────────────────────────────────────────
# DEVICE
# ─────────────────────────────────────────────────────────────

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# ─────────────────────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────────────────────

model = SentenceTransformer(MODEL_NAME, device=device)
BGE_PREFIX = "Represent this sentence for searching relevant passages: "

# ─────────────────────────────────────────────────────────────
# CONNECT DB
# ─────────────────────────────────────────────────────────────

print("Connecting to DB...")
conn = mysql.connector.connect(**DB_CONFIG)
cursor = conn.cursor(dictionary=True)

# ─────────────────────────────────────────────────────────────
# ONE VECTOR PER TICKET
# ─────────────────────────────────────────────────────────────

query = """
SELECT 
    tk.id AS ticket_id, 
    tk.Subject, 
    tk.Status, 
    tk.Queue, 
    GROUP_CONCAT(a.Content ORDER BY a.id SEPARATOR ' ') AS messages 
FROM tickets tk 
LEFT JOIN transactions t ON t.ObjectId = tk.id AND t.ObjectType = 'RT::Ticket'
LEFT JOIN attachments a ON a.TransactionId = t.id AND a.ContentType = 'text/plain'
GROUP BY tk.id, tk.Subject, tk.Status, tk.Queue;
"""

cursor.execute(query)
rows = cursor.fetchall()

cursor.close()
conn.close()

print(f"Fetched {len(rows)} tickets")

# ─────────────────────────────────────────────────────────────
# BUILD TEXTS
# ─────────────────────────────────────────────────────────────

def build_ticket_text(r):
    return f"""
Subject: {r['Subject']}
Status: {r['Status']}
Queue: {r['Queue']}
Messages: {(r['messages'] or '')[:4000]}
""".strip()

texts = [build_ticket_text(r) for r in rows]
ids   = np.array([r["ticket_id"] for r in rows], dtype=np.int64)

# ─────────────────────────────────────────────────────────────
# EMBEDDINGS
# ─────────────────────────────────────────────────────────────

embeddings = []

for i in tqdm(range(0, len(texts), BATCH_SIZE)):
    batch = texts[i:i+BATCH_SIZE]
    batch = [BGE_PREFIX + t for t in batch]

    with torch.inference_mode():
        emb = model.encode(
            batch,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False
        )
    embeddings.append(emb)

embeddings = np.vstack(embeddings).astype("float32")

print("Embedding shape:", embeddings.shape)

# ─────────────────────────────────────────────────────────────
# SAVE
# ─────────────────────────────────────────────────────────────

np.save(EMBEDDINGS_FILE, embeddings)
np.save(IDS_FILE, ids)

# ─────────────────────────────────────────────────────────────
# FAISS INDEX
# ─────────────────────────────────────────────────────────────

dim = embeddings.shape[1]
index = faiss.IndexFlatIP(dim)
index.add(embeddings)

faiss.write_index(index, INDEX_FILE)

print(f"\nSaved FAISS index to: {INDEX_FILE}")
print(f"Saved embeddings to:  {EMBEDDINGS_FILE}")
print(f"Saved ids to:         {IDS_FILE}")

# ─────────────────────────────────────────────────────────────
# SANITY CHECK
# ─────────────────────────────────────────────────────────────

q = model.encode(
    [BGE_PREFIX + "password reset issue"],
    normalize_embeddings=True,
    convert_to_numpy=True
).astype("float32")

D, I = index.search(q, k=3)

print("\nTop matches:")
for score, idx in zip(D[0], I[0]):
    print(f"ticket_id={ids[idx]} score={score:.4f}")