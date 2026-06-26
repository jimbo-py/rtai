"""
Shared configuration for the ticket RAG system.
Keep these values in sync with the indexing script that built the FAISS index.
"""

import os

# ---- Database (live re-query for fresh ticket content) --------------------
DB_CONFIG = {
    "host": "localhost",
    "user": "root",
    "password": "Iqueen18!",
    "database": "rt4database_jun26",
}

# ---- Files produced by the indexing script ---------------------------------
INDEX_FILE      = "C:/Users/lavai/Downloads/rtai/qa_data/faiss_index.bin"
EMBEDDINGS_FILE = "C:/Users/lavai/Downloads/rtai/qa_data/embeddings.npy"
IDS_FILE        = "C:/Users/lavai/Downloads/rtai/qa_data/ticket_ids.npy"

# ---- Embedding model (MUST match the model used to build the index) -------
EMBED_MODEL_NAME = "BAAI/bge-large-en-v1.5"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# ---- Ollama (local LLM for answer generation) ------------------------------
# llama3.1:8b (q4_K_M, ~4.7GB VRAM) is a safe default for a 12GB RTX 3060 and
# leaves headroom for the embedding model if both happen to load at once.
# Swap to "qwen2.5:7b-instruct" or "mistral:7b-instruct" by changing this
# line, or set the OLLAMA_MODEL environment variable.
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.1:8b")
OLLAMA_HOST  = os.environ.get("OLLAMA_HOST", "http://localhost:11434")

# ---- Retrieval defaults -----------------------------------------------------
DEFAULT_K         = 5
MAX_MESSAGE_CHARS = 10000   # matches truncation used at indexing time