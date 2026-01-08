"""
Embedding module for text embeddings and FAISS indexing.
"""
from .text_embedder import TextEmbedder
from .faiss_indexer import FAISSIndexer

__all__ = ['TextEmbedder', 'FAISSIndexer']


