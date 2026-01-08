"""
Retriever Agent
Fetches information from both Vector Store (FAISS) and Knowledge Graph.
"""
import sys
from pathlib import Path
from typing import Dict, Any

# Add src to path
src_dir = Path(__file__).parent.parent.absolute()
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from embedding.text_embedder import TextEmbedder
from embedding.faiss_indexer import FAISSIndexer
from rag.retriever import SemanticRetriever
from graph.knowledge_graph import MedicalKnowledgeGraph
from graph.graph_query import GraphQueryEngine
from agents.states import AgentState

class RetrieverAgent:
    def __init__(self):
        print("Initializing Retriever Agent...")
        
        # Paths
        base_dir = Path(__file__).parent.parent.parent
        data_dir = base_dir / "data"
        
        # Load Vector Store
        index_path = data_dir / "vector_store" / "faiss.index"
        metadata_path = data_dir / "vector_store" / "metadata.pkl"
        
        self.embedder = TextEmbedder(model_name="all-MiniLM-L6-v2")
        self.indexer = FAISSIndexer(dimension=384)
        
        if index_path.exists():
            self.indexer.load(str(index_path), str(metadata_path))
            self.doc_retriever = SemanticRetriever(self.indexer, self.embedder)
        else:
            print("Warning: Vector store not found.")
            self.doc_retriever = None

        # Load Graph
        graph_path = data_dir / "graph_store" / "knowledge_graph.pkl"
        self.graph_engine = None
        
        if graph_path.exists():
            kg = MedicalKnowledgeGraph()
            kg.load_graph(str(graph_path))
            self.graph_engine = GraphQueryEngine(kg.graph)
        else:
            print("Warning: Knowledge graph not found.")

    def run(self, state: AgentState) -> AgentState:
        """
        Execute retrieval based on query.
        """
        query = state["query"]
        print(f"🕵️ Retriever retrieving for: {query}")
        
        # 1. Vector Retrieval
        docs = []
        if self.doc_retriever:
            results = self.doc_retriever.retrieve(query, k=3)
            docs = [f"[Text] {r['text'][:300]}... (ID: {r.get('abstract_id', 'N/A')})" for r in results]
        
        # 2. Graph Retrieval (Naive entity extraction for demo)
        graph_ctx = []
        if self.graph_engine:
            # Simple keyword matching to find entry nodes
            words = query.lower().split()
            found_nodes = []
            
            # This is slow, in production use NER or mapped index. 
            # For now, we search existing nodes in graph
            # Optim: The GraphQueryEngine could have a name index.
            # Let's just assume we extracting known entities previously or do a quick scan
            # For this MVP, we won't implement full NER here, rely on what we can match.
            pass 
            
        print(f"found {len(docs)} documents")
        
        return {
            "retrieved_docs": docs,
            "graph_context": graph_ctx,
            "sources": [d.split("(ID: ")[1].strip(")") for d in docs if "(ID: " in d]
        }
