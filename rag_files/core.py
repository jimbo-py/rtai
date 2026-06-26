"""
Core retrieval + generation logic for the ticket RAG system.

Retrieval: embed an incoming query/ticket with the same BGE model used to
build the FAISS index, search the index, then re-query MySQL live for the
matched tickets so the context returned is always current (latest status,
latest replies, etc) rather than whatever existed at indexing time.

Generation: feed the retrieved tickets as context to a local Ollama model
and ask it to draft a suggested resolution / reply.
"""

import numpy as np
import faiss
import requests
import torch
import mysql.connector
from sentence_transformers import SentenceTransformer
from datetime import datetime, date
from decimal import Decimal

import rag_config as cfg

_model = None
_index = None
_ids = None


def _device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(cfg.EMBED_MODEL_NAME, device=_device())
    return _model


def get_index():
    global _index, _ids
    if _index is None:
        _index = faiss.read_index(cfg.INDEX_FILE)
        _ids = np.load(cfg.IDS_FILE)
    return _index, _ids


def embed_text(text: str) -> np.ndarray: #n-dimensional vector. calling upon object instead of conveience factor (np.array) to ensure that the output is a numpy array of floats, which is compatible with FAISS for similarity search.
    model = get_model() # vector is created by the model, which is a sentence transformer/ model is loaded if it hasn't been already.
    with torch.inference_mode():
        vec = model.encode(
            [cfg.BGE_QUERY_PREFIX + text],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
    return vec.astype("float32")


def _get_db_connection():
    return mysql.connector.connect(**cfg.DB_CONFIG)


def build_ticket_text(row: dict) -> str:
   
    """Same formatting used at index time, so a live-fetched ticket produces
    a query embedding that's comparable to what's stored in the index."""
    return f"""

Subject: {row['Subject']}
Status: {row['Status']}
Queue: {row['Queue']}
Messages: {(row['messages'] or '')[:cfg.MAX_MESSAGE_CHARS]}
""".strip()


def fetch_tickets_by_ids(ticket_ids):
    ticket_ids = list(ticket_ids)
    if not ticket_ids:
        return {}

    placeholders = ", ".join(["%s"] * len(ticket_ids))
    query = f"""
      SELECT
    tk.id AS ticket_id,
    tk.Subject,
    tk.Status,
    tk.Queue,
    c.Name AS CreatorName,
    o.Name AS OwnerName,
    tk.Started,
    GROUP_CONCAT(a.Content ORDER BY a.id SEPARATOR ' ') AS messages
FROM Tickets tk
LEFT JOIN Users c ON c.id = tk.Creator
LEFT JOIN Users o ON o.id = tk.Owner
LEFT JOIN Transactions t
    ON t.ObjectId = tk.id
   AND t.ObjectType = 'RT::Ticket'
LEFT JOIN Attachments a
    ON a.TransactionId = t.id
   AND a.ContentType = 'text/plain'
WHERE tk.id IN ({placeholders})
GROUP BY
    tk.id,
    tk.Subject,
    tk.Status,
    tk.Queue,
    c.Name,
    o.Name,
    tk.Started;
    """
    conn = _get_db_connection()
    cursor = conn.cursor(dictionary=True)
    cursor.execute(query, tuple(ticket_ids))
    rows = cursor.fetchall()
    cursor.close()
    conn.close()
    return {r["ticket_id"]: r for r in rows}


def retrieve_similar(query_text: str, k: int = cfg.DEFAULT_K, exclude_ids=None):
    """Embed query_text, search FAISS, then re-fetch the matched tickets
    live from MySQL so the returned content/status is current."""
    exclude_ids = set(exclude_ids or [])
    index, ids = get_index()

    qvec = embed_text(query_text)
    # over-fetch a bit in case some hits need to be dropped (excluded /
    # since-deleted) so we can still return a full k results
    search_k = min(len(ids), k + len(exclude_ids) + 10)
    scores, idxs = index.search(qvec, search_k)

    candidate_ids, candidate_scores = [], {}
    for score, i in zip(scores[0], idxs[0]):
        if i < 0:
            continue
        tid = int(ids[i])
        if tid in exclude_ids:
            continue
        candidate_ids.append(tid)
        candidate_scores[tid] = float(score)
        if len(candidate_ids) >= k:
            break

    rows_by_id = fetch_tickets_by_ids(candidate_ids)

    results = []
    for tid in candidate_ids:
        row = rows_by_id.get(tid)
        if not row:
            continue  # ticket may have been deleted/merged since indexing
        results.append({
            "ticket_id": tid,
            "score": candidate_scores[tid],
            "subject": row["Subject"],
            "status": row["Status"],
            "queue": row["Queue"],
            "requester": (row["CreatorName"] or "")[:100],
            "Owner": (row["OwnerName"] or "")[:100],
            #"started": str(row["Started"]) if row["Started"] else None,
            "snippet": (row["messages"] or "")[:500],
            #"full messages" : (row["messages"] or "")[:cfg.MAX_MESSAGE_CHARS],
        })
    return results


def retrieve_similar_to_ticket(ticket_id: int, k: int = cfg.DEFAULT_K):
    """Find tickets similar to an existing ticket (excludes itself). This is
    the call you'd make when a ticket is opened/created inside RT."""
    row = fetch_tickets_by_ids([ticket_id]).get(ticket_id)
    if not row:
        raise ValueError(f"Ticket {ticket_id} not found")
    text = build_ticket_text(row)
    return retrieve_similar(text, k=k, exclude_ids=[ticket_id])


def call_ollama_chat(messages, model: str = None) -> str:
    model = model or cfg.OLLAMA_MODEL
    resp = requests.post(
        f"{cfg.OLLAMA_HOST}/api/chat",
        json={"model": model, "messages": messages, "stream": False},
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"]


def generate_suggested_response(query_text: str, retrieved: list) -> str:
    if not retrieved:
        context = "No similar past tickets were found."
    else:
        blocks = []
        for r in retrieved:
            blocks.append(
                f"[Ticket #{r['ticket_id']}] (score={r['score']:.3f}, "
                f"status={r['status']}, queue={r['queue']})\n"
                f"Subject: {r['subject']}\n"
                f"Excerpt: {r['snippet']}"
            )
        context = "\n\n".join(blocks)

    system_prompt = (
        "You are a support assistant for an IT helpdesk ticketing system. "
        "Your name is 'JVZ'. "
        "You are given a new ticket or question and a set of similar past "
        "tickets retrieved from the ticket database. Use them to draft a "
        "concise, practical suggested resolution or reply for the agent. "
        "Reference past ticket numbers in brackets like [#1234] when you "
        "rely on them. If the retrieved tickets aren't actually relevant, "
        "say so plainly and answer from general best practice instead."
    )
    user_prompt = (
        f"New ticket / question:\n{query_text}\n\n"
        f"Similar past tickets:\n{context}\n\n"
        "Draft a suggested response for the agent handling this ticket."
    )

    return call_ollama_chat([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ])


def answer(query_text: str, k: int = cfg.DEFAULT_K) -> dict:
    """Free-text query -> similar tickets + LLM-drafted suggested response."""
    sources = retrieve_similar(query_text, k=k)
    suggested = generate_suggested_response(query_text, sources)
    return {"query": query_text, "answer": suggested, "sources": sources}


def answer_for_ticket(ticket_id: int, k: int = cfg.DEFAULT_K) -> dict:
    """Existing ticket id -> similar past tickets + LLM-drafted suggested reply."""
    row = fetch_tickets_by_ids([ticket_id]).get(ticket_id)
    if not row:
        raise ValueError(f"Ticket {ticket_id} not found")
    query_text = build_ticket_text(row)
    sources = retrieve_similar(query_text, k=k, exclude_ids=[ticket_id])
    suggested = generate_suggested_response(query_text, sources)
    return {"ticket_id": ticket_id, "answer": suggested, "sources": sources}


def refresh_index():
    """Utility to re-load the FAISS index and IDs from disk, in case you want
    to rebuild the index with new data and then refresh without restarting the app."""
    global _index, _ids
    _index = None
    _ids = None


def fetch_last_10_tickets() -> list[dict]:
    
    query = (
        "SELECT tk.id AS ticket_id, tk.Subject, tk.Status, tk.Queue, "
        "c.Name AS requester, o.Name AS owner, tk.Started, "
        "GROUP_CONCAT(a.Content ORDER BY a.id SEPARATOR ' ') AS messages "
        "FROM tickets tk "
        "LEFT JOIN users c ON c.id = tk.Creator "
        "LEFT JOIN users o ON o.id = tk.Owner "
        "LEFT JOIN transactions t ON t.ObjectId = tk.id AND t.ObjectType = 'RT::Ticket' "
        "LEFT JOIN attachments a ON a.TransactionId = t.id AND a.ContentType = 'text/plain' "
        "GROUP BY tk.id, tk.Subject, tk.Status, tk.Queue, c.Name, o.Name, tk.Started "
        "ORDER BY tk.id DESC "
        "LIMIT 10"
    )
    conn = _get_db_connection()
    cursor = conn.cursor(dictionary=True)
    cursor.execute(query)
    rows = cursor.fetchall()
    cursor.close()
    conn.close()

    clean = []
    for row in rows:
        clean.append({
            k: (
                v.isoformat() if isinstance(v, (datetime, date)) else
                float(v)      if isinstance(v, Decimal) else
                ""            if v is None else
                v
            )
            for k, v in row.items()
        })
    return clean


def print_first_10_tickets() -> None:
    """Print the first 10 tickets from the database for quick inspection."""
    rows = fetch_last_10_tickets()

    for row in rows:
        print(
            f"#{row['ticket_id']}: {row['Subject']} "
            f"[Status={row['Status']}] Queue={row['Queue']}"
            f" Requester={row['requester']} Owner={row['owner']}"
        )
    