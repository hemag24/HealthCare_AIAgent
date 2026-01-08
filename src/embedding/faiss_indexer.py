"""
FAISS Indexer for efficient similarity search.
Builds IVF index for 200k+ documents with metadata filtering support.
"""
import faiss
import numpy as np
import pickle
import os
from typing import List, Dict, Any, Optional, Tuple
import pandas as pd


class FAISSIndexer:
    """
    FAISS index manager with IVF clustering and metadata filtering.
    """
    
    def __init__(self, dimension: int = 1536, n_clusters: int = 100):
        """
        Initialize FAISS indexer.
        
        Args:
            dimension: Embedding dimension (1536 for text-embedding-ada-002)
            n_clusters: Number of clusters for IVF index (default: 100)
        """
        self.dimension = dimension
        self.n_clusters = n_clusters
        self.index = None
        self.metadata = []
        self.is_trained = False
    
    def build_index(self, embeddings: np.ndarray, metadata: List[Dict[str, Any]] = None):
        """
        Build FAISS index with IVF clustering.
        
        Args:
            embeddings: numpy array of embeddings (n_samples, dimension)
            metadata: Optional list of metadata dicts (one per embedding)
        """
        n_samples = embeddings.shape[0]
        
        if n_samples < self.n_clusters:
            # Use flat index for small datasets
            self.index = faiss.IndexFlatL2(self.dimension)
        else:
            # Use IVF index for large datasets
            quantizer = faiss.IndexFlatL2(self.dimension)
            self.index = faiss.IndexIVFFlat(quantizer, self.dimension, self.n_clusters)
            
            # Train the index
            print(f"Training FAISS index with {n_samples} samples...")
            self.index.train(embeddings.astype('float32'))
            self.is_trained = True
        
        # Add embeddings to index
        print(f"Adding {n_samples} embeddings to FAISS index...")
        self.index.add(embeddings.astype('float32'))
        
        # Store metadata
        self.metadata = metadata if metadata else [{}] * n_samples
        
        print(f"FAISS index built successfully. Index size: {self.index.ntotal}")
    
    def search(
        self,
        query_embedding: np.ndarray,
        k: int = 10,
        metadata_filter: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Search for similar embeddings.
        
        Args:
            query_embedding: Query embedding vector
            k: Number of results to return
            metadata_filter: Optional metadata filter dict
            
        Returns:
            List of result dicts with text, metadata, and distance
        """
        if self.index is None:
            raise ValueError("Index not built. Call build_index() first.")
        
        query_embedding = query_embedding.reshape(1, -1).astype('float32')
        
        # Search
        distances, indices = self.index.search(query_embedding, k * 2 if metadata_filter else k)
        
        results = []
        for i, idx in enumerate(indices[0]):
            if idx == -1:
                continue
            
            result = {
                'index': int(idx),
                'distance': float(distances[0][i]),
                'metadata': self.metadata[idx] if idx < len(self.metadata) else {}
            }
            
            # Apply metadata filter if provided
            if metadata_filter:
                if not self._matches_filter(result['metadata'], metadata_filter):
                    continue
            
            results.append(result)
            
            if len(results) >= k:
                break
        
        return results
    
    def _matches_filter(self, metadata: Dict[str, Any], filter_dict: Dict[str, Any]) -> bool:
        """
        Check if metadata matches filter criteria.
        
        Args:
            metadata: Metadata to check
            filter_dict: Filter criteria
            
        Returns:
            True if metadata matches filter
        """
        for key, value in filter_dict.items():
            if key not in metadata:
                return False
            if isinstance(value, (list, tuple)):
                if metadata[key] not in value:
                    return False
            elif metadata[key] != value:
                return False
        return True
    
    def save(self, index_path: str, metadata_path: str):
        """
        Save index and metadata to disk.
        
        Args:
            index_path: Path to save FAISS index
            metadata_path: Path to save metadata
        """
        if self.index is None:
            raise ValueError("No index to save. Build index first.")
        
        faiss.write_index(self.index, index_path)
        
        with open(metadata_path, 'wb') as f:
            pickle.dump(self.metadata, f)
        
        print(f"Index saved to {index_path}")
        print(f"Metadata saved to {metadata_path}")
    
    def load(self, index_path: str, metadata_path: str):
        """
        Load index and metadata from disk.
        
        Args:
            index_path: Path to FAISS index file
            metadata_path: Path to metadata file
        """
        if not os.path.exists(index_path):
            raise FileNotFoundError(f"Index file not found: {index_path}")
        if not os.path.exists(metadata_path):
            raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
        
        self.index = faiss.read_index(index_path)
        
        with open(metadata_path, 'rb') as f:
            self.metadata = pickle.load(f)
        
        print(f"Index loaded from {index_path}")
        print(f"Metadata loaded from {metadata_path}")
        print(f"Index size: {self.index.ntotal}")


