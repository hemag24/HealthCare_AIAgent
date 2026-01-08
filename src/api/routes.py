"""
API Routes
Defines the endpoints for the RAG platform.
"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List, Optional

router = APIRouter()

# Global orchestrator instance (set in main.py)
orchestrator = None

class QueryRequest(BaseModel):
    query: str

class QueryResponse(BaseModel):
    answer: str
    confidence: float
    sources: List[str]
    verification_notes: str

@router.post("/query", response_model=QueryResponse)
async def query_endpoint(request: QueryRequest):
    """
    Process a medical query through the multi-agent pipeline.
    """
    if not orchestrator:
        raise HTTPException(status_code=500, detail="Orchestrator not initialized")
    
    try:
        print(f"Received query: {request.query}")
        result = orchestrator.run_query(request.query)
        
        return QueryResponse(
            answer=result.get("answer", "No answer generated"),
            confidence=result.get("confidence", 0.0),
            sources=result.get("sources", []),
            verification_notes=result.get("verification_notes", "")
        )
    except Exception as e:
        print(f"Error processing query: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "ok", "service": "healthcare-rag-platform"}
