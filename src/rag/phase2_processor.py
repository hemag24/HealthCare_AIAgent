"""
Phase 2: Embedding + FAISS Setup - Main Processing Script
"""
import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path

# Get the src directory (parent of rag directory)
src_dir = Path(__file__).parent.parent.absolute()
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from rag.chunker import TextChunker
from embedding.text_embedder import TextEmbedder
from embedding.faiss_indexer import FAISSIndexer


def main():
    """
    Main function to run Phase 2: Embedding + FAISS Setup.
    """
    print("=" * 60)
    print("Phase 2: Embedding + FAISS Setup")
    print("=" * 60)
    
    base_dir = Path(__file__).parent.parent.parent
    vector_data_path = base_dir / "data" / "processed" / "vector_store_data.csv"
    output_dir = base_dir / "data" / "vector_store"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load vector store data from Phase 1
    print("\n[1/5] Loading vector store data...")
    if not vector_data_path.exists():
        print(f"Error: Vector store data not found at {vector_data_path}")
        print("Please run Phase 1 first.")
        return
    
    df = pd.read_csv(vector_data_path)
    print(f"✓ Loaded {len(df)} abstracts")
    
    # Initialize chunker
    print("\n[2/5] Initializing text chunker...")
    chunker = TextChunker(chunk_size=500, overlap=50)
    print("✓ Chunker initialized (500 tokens, 50-token overlap)")
    
    # Chunk abstracts
    print("\n[3/5] Chunking abstracts...")
    import ast
    all_chunks = []
    for idx, row in df.iterrows():
        try:
            metadata_dict = ast.literal_eval(row['metadata'])
        except:
            metadata_dict = {}
        
        metadata = {
            'abstract_id': row['abstract_id'],
            'text': row['abstract_text'],
            'has_diseases': metadata_dict.get('has_diseases', False),
            'has_drugs': metadata_dict.get('has_drugs', False),
            'has_symptoms': metadata_dict.get('has_symptoms', False),
            'has_genes': metadata_dict.get('has_genes', False),
        }
        chunks = chunker.chunk_text(row['abstract_text'], metadata)
        all_chunks.extend(chunks)
    
    print(f"✓ Created {len(all_chunks)} chunks from {len(df)} abstracts")
    
    # Initialize embedder
    print("\n[4/5] Initializing text embedder...")
    try:
        embedder = TextEmbedder()
        print("✓ Embedder initialized (text-embedding-ada-002 via DIAL API)")
    except Exception as e:
        print(f"✗ Error initializing embedder: {e}")
        print("Please set DIAL_API_KEY environment variable")
        return
    
    # Generate embeddings
    print("\n[5/5] Generating embeddings and building FAISS index...")
    texts = [chunk['text'] for chunk in all_chunks]
    metadata_list = [chunk['metadata'] for chunk in all_chunks]
    
    print(f"Generating embeddings for {len(texts)} chunks...")
    embeddings = embedder.embed_batch(texts, batch_size=100)
    embeddings_array = np.array(embeddings)
    
    print(f"✓ Generated {len(embeddings)} embeddings (dimension: {embeddings_array.shape[1]})")
    
    # Build FAISS index
    print("Building FAISS index...")
    indexer = FAISSIndexer(dimension=embeddings_array.shape[1], n_clusters=100)
    indexer.build_index(embeddings_array, metadata_list)
    
    # Save index
    index_path = output_dir / "faiss.index"
    metadata_path = output_dir / "metadata.pkl"
    indexer.save(str(index_path), str(metadata_path))
    
    # Save chunk data for reference
    chunks_df = pd.DataFrame(all_chunks)
    chunks_path = output_dir / "chunks.csv"
    chunks_df.to_csv(chunks_path, index=False)
    
    print("\n" + "=" * 60)
    print("Phase 2 Complete! ✓")
    print("=" * 60)
    print(f"\nOutputs saved to: {output_dir}")
    print(f"  - FAISS index: {index_path}")
    print(f"  - Metadata: {metadata_path}")
    print(f"  - Chunks: {chunks_path}")
    print(f"\nIndex statistics:")
    print(f"  - Total chunks: {len(all_chunks)}")
    print(f"  - Embedding dimension: {embeddings_array.shape[1]}")
    print(f"  - Index size: {indexer.index.ntotal}")
    print("\nNext steps:")
    print("1. Test semantic search with retriever")
    print("2. Proceed to Phase 3: Graph RAG")


if __name__ == "__main__":
    main()

