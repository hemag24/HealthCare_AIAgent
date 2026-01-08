"""
Shared State for Multi-Agent System.
"""
from typing import TypedDict, List, Annotated
import operator

class AgentState(TypedDict):
    query: str
    retrieved_docs: List[str]
    graph_context: List[str]
    answer: str
    confidence: float
    sources: List[str]
    verification_notes: str
