"""
Text Chunker for medical abstracts.
Chunks abstracts into 500-token segments with 50-token overlap.
"""
import tiktoken
from typing import List, Dict, Any


class TextChunker:
    """
    Chunks medical abstracts into fixed-size segments with overlap.
    """
    
    def __init__(self, chunk_size: int = 500, overlap: int = 50, model: str = "text-embedding-ada-002"):
        """
        Initialize the chunker.
        
        Args:
            chunk_size: Number of tokens per chunk (default: 500)
            overlap: Number of overlapping tokens between chunks (default: 50)
            model: Model name for tokenizer (default: text-embedding-ada-002)
        """
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.encoding = tiktoken.encoding_for_model(model)
    
    def chunk_text(self, text: str, metadata: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """
        Chunk a single text into segments.
        
        Args:
            text: Text to chunk
            metadata: Optional metadata to attach to each chunk
            
        Returns:
            List of chunk dictionaries with text and metadata
        """
        if not text or not text.strip():
            return []
        
        tokens = self.encoding.encode(text)
        
        if len(tokens) <= self.chunk_size:
            return [{
                'text': text,
                'tokens': len(tokens),
                'chunk_index': 0,
                'metadata': metadata or {}
            }]
        
        chunks = []
        start = 0
        chunk_index = 0
        
        while start < len(tokens):
            end = start + self.chunk_size
            chunk_tokens = tokens[start:end]
            chunk_text = self.encoding.decode(chunk_tokens)
            
            chunk_metadata = (metadata.copy() if metadata else {})
            chunk_metadata.update({
                'text': chunk_text,
                'chunk_index': chunk_index,
                'total_chunks': (len(tokens) + self.chunk_size - self.overlap - 1) // (self.chunk_size - self.overlap)
            })
            
            chunks.append({
                'text': chunk_text,
                'tokens': len(chunk_tokens),
                'chunk_index': chunk_index,
                'metadata': chunk_metadata
            })
            
            start += self.chunk_size - self.overlap
            chunk_index += 1
        
        return chunks
    
    def chunk_batch(self, texts: List[str], metadata_list: List[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        Chunk multiple texts.
        
        Args:
            texts: List of texts to chunk
            metadata_list: Optional list of metadata dicts (one per text)
            
        Returns:
            List of all chunks from all texts
        """
        all_chunks = []
        
        for idx, text in enumerate(texts):
            metadata = metadata_list[idx] if metadata_list else None
            chunks = self.chunk_text(text, metadata)
            all_chunks.extend(chunks)
        
        return all_chunks

