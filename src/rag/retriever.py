"""
Semantic Retriever for FAISS-based document search.
"""
import numpy as np
from typing import List, Dict, Any, Optional
import sys
from pathlib import Path

# Get the src directory (parent of rag directory)
src_dir = Path(__file__).parent.parent.absolute()
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from embedding.text_embedder import TextEmbedder
from embedding.faiss_indexer import FAISSIndexer


class SemanticRetriever:
    """
    Retrieves relevant documents using semantic search with FAISS.
    """
    
    def __init__(self, indexer: FAISSIndexer, embedder: TextEmbedder):
        """
        Initialize the retriever.
        
        Args:
            indexer: FAISSIndexer instance
            embedder: TextEmbedder instance
        """
        self.indexer = indexer
        self.embedder = embedder
    
    def retrieve(
        self,
        query: str,
        k: int = 10,
        metadata_filter: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant documents for a query.
        
        Args:
            query: Search query text
            k: Number of results to return
            metadata_filter: Optional metadata filter
            
        Returns:
            List of retrieved documents with text, metadata, and score
        """
        # Generate query embedding
        query_embedding = np.array(self.embedder.embed_text(query))
        
        # Search index
        results = self.indexer.search(query_embedding, k=k, metadata_filter=metadata_filter)
        
        # Format results
        formatted_results = []
        for result in results:
            metadata = result['metadata']
            formatted_results.append({
                'text': metadata.get('text', ''),
                'abstract_id': metadata.get('abstract_id'),
                'chunk_index': metadata.get('chunk_index', 0),
                'distance': result['distance'],
                'score': 1.0 / (1.0 + result['distance']),  # Convert distance to similarity score
                'metadata': metadata
            })
        
        return formatted_results

