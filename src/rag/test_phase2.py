"""
Test script for Phase 2: Embedding + FAISS Setup
Tests chunking, embedding, indexing, and retrieval functionality.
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
from rag.retriever import SemanticRetriever


def test_chunker():
    """Test text chunking functionality."""
    print("=" * 60)
    print("Test 1: Text Chunker")
    print("=" * 60)
    
    chunker = TextChunker(chunk_size=500, overlap=50)
    
    # Sample medical abstract
    sample_text = """
    To determine the effects of potassium chloride 60 mmol/day supplementation on clinic and 24-h ambulatory blood pressure values in elderly untreated hypertensive patients. 
    A double-blind randomized placebo-controlled crossover study lasting 8 weeks, following a 4-week run-in period. 
    Outpatient clinic in a district general hospital. Eighteen untreated elderly hypertensive patients (mean age 75 years, range 66-79) with a systolic blood pressure of > or = 160 mmHg and/or a diastolic blood pressure of > or = 95 mmHg were recruited from the clinics of local general practitioners and from the current hospital outpatient department. 
    Patients had not received any antihypertensive medication for at least 4 weeks before entry into the study. Before entry into the study, the daily dietary electrolyte intake of each individual was established and this was maintained during the run-in and intervention periods. 
    Following a 4-week run-in period patients received potassium supplements or matching placebo, each for 4 weeks. The within-patient changes in clinic and 24-h ambulatory blood pressures at the end of each intervention period. 
    After 4 weeks potassium supplementation compared with placebo there was a significant fall in supine clinic blood pressure, standing and 24-h ambulatory systolic blood pressure. There was no significant change in clinic standing diastolic blood pressure, 24-h ambulatory diastolic blood pressure or pulse rate. 
    Plasma renin activity increased and body weight fell after potassium supplementation. Twenty-four-hour urinary potassium rose significantly, whereas urinary sodium excretion was unchanged. 
    A 60-mmol daily supplement of potassium chloride reduces clinic and 24-h ambulatory blood pressure in elderly hypertensive patients.
    """
    
    metadata = {'abstract_id': 'test_001', 'has_diseases': True, 'has_drugs': True}
    chunks = chunker.chunk_text(sample_text, metadata)
    
    print(f"✓ Original text length: {len(sample_text)} characters")
    print(f"✓ Number of chunks created: {len(chunks)}")
    for i, chunk in enumerate(chunks):
        print(f"  Chunk {i+1}: {chunk['tokens']} tokens")
    print()


def test_embedder():
    """Test text embedding functionality."""
    print("=" * 60)
    print("Test 2: Text Embedder")
    print("=" * 60)
    
    try:
        embedder = TextEmbedder()
        
        sample_texts = [
            "Patient with diabetes treated with metformin",
            "Hypertension management using ACE inhibitors",
            "Cardiovascular disease prevention strategies"
        ]
        
        print(f"✓ Generating embeddings for {len(sample_texts)} texts...")
        embeddings = embedder.embed_batch(sample_texts)
        
        print(f"✓ Generated {len(embeddings)} embeddings")
        print(f"✓ Embedding dimension: {len(embeddings[0])}")
        print(f"✓ Sample embedding (first 5 values): {embeddings[0][:5]}")
        print()
        
        return embedder
        
    except Exception as e:
        print(f"✗ Error: {e}")
        print("Please set DIAL_API_KEY environment variable")
        return None


def test_faiss_indexer(embedder):
    """Test FAISS indexing functionality."""
    print("=" * 60)
    print("Test 3: FAISS Indexer")
    print("=" * 60)
    
    if embedder is None:
        print("Skipping FAISS test (embedder not available)")
        return None
    
    # Create sample embeddings
    sample_texts = [
        "Diabetes treatment with metformin",
        "Hypertension management using ACE inhibitors",
        "Cardiovascular disease prevention",
        "Type 2 diabetes medication options",
        "Blood pressure control strategies",
        "Heart disease risk factors"
    ]
    
    print(f"✓ Generating embeddings for {len(sample_texts)} texts...")
    embeddings = embedder.embed_batch(sample_texts)
    embeddings_array = np.array(embeddings)
    
    # Create metadata
    metadata_list = [
        {'text': text, 'id': i, 'category': 'treatment' if i < 3 else 'prevention'}
        for i, text in enumerate(sample_texts)
    ]
    
    # Build index
    print(f"✓ Building FAISS index...")
    indexer = FAISSIndexer(dimension=embeddings_array.shape[1], n_clusters=3)
    indexer.build_index(embeddings_array, metadata_list)
    
    print(f"✓ Index built successfully")
    print(f"✓ Index size: {indexer.index.ntotal}")
    print()
    
    return indexer


def test_retriever(indexer, embedder):
    """Test semantic retrieval functionality."""
    print("=" * 60)
    print("Test 4: Semantic Retriever")
    print("=" * 60)
    
    if indexer is None or embedder is None:
        print("Skipping retrieval test (indexer or embedder not available)")
        return
    
    retriever = SemanticRetriever(indexer, embedder)
    
    # Test queries
    queries = [
        "What are the treatment options for diabetes?",
        "How to manage high blood pressure?",
        "Cardiovascular disease prevention methods"
    ]
    
    for query in queries:
        print(f"\nQuery: '{query}'")
        results = retriever.retrieve(query, k=3)
        print(f"✓ Retrieved {len(results)} results:")
        for i, result in enumerate(results, 1):
            print(f"  {i}. Score: {result['score']:.4f}, Text: {result['text'][:80]}...")
    print()


def test_full_pipeline():
    """Test the full Phase 2 pipeline with actual data."""
    print("=" * 60)
    print("Test 5: Full Pipeline (with Phase 1 data)")
    print("=" * 60)
    
    base_dir = Path(__file__).parent.parent.parent.parent
    vector_data_path = base_dir / "data" / "processed" / "vector_store_data.csv"
    index_path = base_dir / "data" / "vector_store" / "faiss.index"
    metadata_path = base_dir / "data" / "vector_store" / "metadata.pkl"
    
    if not vector_data_path.exists():
        print("✗ Phase 1 data not found. Run Phase 1 first.")
        return
    
    if not index_path.exists():
        print("✗ FAISS index not found. Run Phase 2 processor first.")
        print("  Run: python src/rag/phase2_processor.py")
        return
    
    try:
        # Load index
        print("✓ Loading FAISS index...")
        indexer = FAISSIndexer(dimension=1536)
        indexer.load(str(index_path), str(metadata_path))
        
        # Initialize embedder (using DIAL API)
        try:
            embedder = TextEmbedder()
        except Exception as e:
            print(f"✗ Error initializing embedder: {e}")
            print("Please set DIAL_API_KEY environment variable")
            return
        
        # Initialize retriever
        retriever = SemanticRetriever(indexer, embedder)
        
        # Test queries
        test_queries = [
            "What are the treatment protocols for Type 2 Diabetes?",
            "Hypertension management in elderly patients",
            "Cardiovascular disease prevention strategies"
        ]
        
        for query in test_queries:
            print(f"\nQuery: '{query}'")
            results = retriever.retrieve(query, k=5)
            print(f"✓ Retrieved {len(results)} results:")
            for i, result in enumerate(results[:3], 1):
                print(f"  {i}. Score: {result['score']:.4f}")
                print(f"     Abstract ID: {result.get('abstract_id', 'N/A')}")
                print(f"     Text preview: {result['text'][:100]}...")
        
        # Test metadata filtering
        print("\n" + "-" * 60)
        print("Testing metadata filtering...")
        query = "diabetes treatment"
        results_with_filter = retriever.retrieve(
            query,
            k=5,
            metadata_filter={'has_diseases': True}
        )
        print(f"✓ Retrieved {len(results_with_filter)} results with disease filter")
        
    except Exception as e:
        print(f"✗ Error: {e}")


def main():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("Phase 2 Testing Suite")
    print("=" * 60 + "\n")
    
    # Test 1: Chunker
    test_chunker()
    
    # Test 2: Embedder
    embedder = test_embedder()
    
    # Test 3: FAISS Indexer
    indexer = test_faiss_indexer(embedder)
    
    # Test 4: Retriever
    test_retriever(indexer, embedder)
    
    # Test 5: Full Pipeline
    test_full_pipeline()
    
    print("\n" + "=" * 60)
    print("Testing Complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()

