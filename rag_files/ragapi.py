"""
FastAPI service exposing the ticket RAG system for integration with RT
(Request Tracker) or any other ticketing system that can make an HTTP call.

Run with:
    uvicorn rag_api:app --host 0.0.0.0 --port 8000

Typical integration: a Scrip (on ticket Create) or a custom portlet inside
RT's UI calls POST /similar_to_ticket or /suggest_answer_for_ticket with the
ticket id, and renders the returned similar tickets / suggested reply
alongside the ticket for the agent.

"""





from fastapi import FastAPI, HTTPException, status, Depends
from fastapi.middleware.cors import CORSMiddleware
from flask import jsonify
from pydantic import BaseModel
  
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

import core as rag
import rag_config as cfg
import auth


app = FastAPI(title="Ticket RAG API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class SearchRequest(BaseModel):
      query: str
      k: int = cfg.DEFAULT_K


class AskRequest(BaseModel):
      query: str
      k: int = cfg.DEFAULT_K


class TicketRequest(BaseModel):
      ticket_id: int
      k: int = cfg.DEFAULT_K

  
@app.get("/")
def ui(): 
    return FileResponse("C:\\Users\\lavai\\Downloads\\rtai\\index.html")
  
@app.get("/health")
def health():
      return {"status": "ok", "ollama_model": cfg.OLLAMA_MODEL}


@app.get("/first_tickets")
def first_tickets():
      return {"tickets": rag.fetch_last_10_tickets()}


@app.post("/similar_tickets")
def similar_tickets(req: SearchRequest):
      """Free-text search -> similar tickets only, no LLM call (fast path)."""
      return {"results": rag.retrieve_similar(req.query, k=req.k)}


@app.post("/similar_to_ticket")
def similar_to_ticket(req: TicketRequest):
      """Existing ticket id -> similar past tickets (excludes itself)."""
      try:
          return {"results": rag.retrieve_similar_to_ticket(req.ticket_id, k=req.k)}
      except ValueError as e:
          raise HTTPException(status_code=404, detail=str(e))


@app.post("/suggest_answer")
def suggest_answer(req: AskRequest):
      """Free-text query -> similar tickets + an LLM-drafted suggested reply."""
      return rag.answer(req.query, k=req.k)


@app.post("/suggest_answer_for_ticket")
def suggest_answer_for_ticket(req: TicketRequest):
      """Existing ticket id -> similar past tickets + an LLM-drafted suggested reply."""
      try:
          return rag.answer_for_ticket(req.ticket_id, k=req.k)
      except ValueError as e:
          raise HTTPException(status_code=404, detail=str(e))
      
@app.post("/first_tickets")
def first_tickets():
      rows = rag.fetch_last_10_tickets()
      return jsonify({"tickets": rows})
  
@app.get("/first_tickets")
def first_tickets():
        rows = rag.fetch_last_10_tickets()
        return {"ticekts" : rows}
    
@app.post("/login")
def login(form_data: auth.OAuth2PasswordRequestForm = Depends(), db: auth.Session = Depends(auth.get_db)):
    user = db.query(auth.DBUser).filter(auth.DBUser.username == form_data.username).first()
    if not user or not auth.verify_password(form_data.password, user.hashed_password):
        raise HTTPException(status_code=400, detail="Incorrect username or password")
    
@app.post("/signup", response_model=auth.UserResponse)
def signup(user: auth.UserCreate, db: auth.Session = Depends(auth.get_db)):
    # Check if user already exists
    existing_user = db.query(auth.DBUser).filter((auth.DBUser.username == user.username) | (auth.DBUser.email == user.email)).first()
    if existing_user:
        raise HTTPException(status_code=400, detail="Username or Email already registered")
    
    # Hash password and save
    hashed_pw = auth.hash_password(user.password)
    new_user = auth.DBUser(username=user.username, email=user.email, hashed_password=hashed_pw)
    db.add(new_user)
    db.commit()
    db.refresh(new_user)
    return new_user


@app.get("/dashboard", response_model=auth.UserResponse)
def get_dashboard(current_user: auth.DBUser = Depends(auth.get_current_user)):
    # This route is protected. Only logged-in users can reach it.
    return current_user


if __name__ == "__main__":
      import uvicorn
      uvicorn.run(app, host="0.0.0.0", port=8000)
    
