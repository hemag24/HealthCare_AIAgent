"""
Phase 1 Data Ingestion - Main Processing Script
Runs complete Phase 1 pipeline: loading, entity extraction, and data structuring.
"""
import os
import sys
import pandas as pd
from pathlib import Path

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from ingestion.entity_parser import MedicalEntityParser
from ingestion.data_processor import DataProcessor
from ingestion.pubmed_loader import load_pubmed_csv
from ingestion.drug_loader import load_drugscom_csv
from ingestion.symptom_loader import load_symptom_severity
from ingestion.drugbank_loader import load_drugbank_csv


def main():
    """
    Main function to run Phase 1 data ingestion pipeline.
    """
    print("=" * 60)
    print("Phase 1: Data Ingestion Pipeline")
    print("=" * 60)
    
    # Initialize paths (adjust based on your file locations)
    base_dir = Path(__file__).parent.parent.parent
    data_raw_dir = base_dir / "data" / "raw"
    pubmed_path = data_raw_dir / "PubMed_200k_RCT" / "dev.csv"
    drugs_path = data_raw_dir / "drugs_side_effects_drugs_com.csv"
    symptoms_path = data_raw_dir / "Symptom-severity.csv"
    drugbank_path = data_raw_dir / "drugbank vocabulary.csv"
    
    # Initialize entity parser
    print("\n[1/4] Initializing Medical Entity Parser...")
    try:
        entity_parser = MedicalEntityParser()
        print("✓ Entity parser initialized successfully")
    except Exception as e:
        print(f"✗ Error initializing entity parser: {e}")
        print("\nPlease install the scispacy model:")
        print("pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.1/en_core_sci_md-0.5.1.tar.gz")
        return
    
    # Initialize data processor
    print("\n[2/4] Initializing Data Processor...")
    processor = DataProcessor(entity_parser)
    print("✓ Data processor initialized")
    
    # Process all data
    print("\n[3/4] Processing data sources...")
    results = processor.process_all_data(
        pubmed_path=str(pubmed_path) if pubmed_path.exists() else None,
        drugs_path=str(drugs_path) if drugs_path.exists() else None,
        symptoms_path=str(symptoms_path) if symptoms_path.exists() else None,
        drugbank_path=str(drugbank_path) if drugbank_path.exists() else None
    )
    
    # Save processed data
    print("\n[4/4] Saving processed data...")
    output_dir = base_dir / "data" / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if 'vector_data' in results:
        vector_output = output_dir / "vector_store_data.csv"
        results['vector_data'].to_csv(vector_output, index=False)
        print(f"✓ Vector store data saved to: {vector_output}")
        print(f"  - {len(results['vector_data'])} abstracts processed")
    
    if 'graph_data' in results:
        # Save graph data as JSON-compatible format
        import json
        graph_output = output_dir / "graph_store_data.json"
        
        # Convert to JSON-serializable format
        graph_json = {
            'nodes': results['graph_data']['nodes'],
            'edges': results['graph_data']['edges'],
            'entity_counts': results['graph_data']['entity_counts']
        }
        
        with open(graph_output, 'w') as f:
            json.dump(graph_json, f, indent=2)
        
        print(f"✓ Graph store data saved to: {graph_output}")
        print(f"  - {len(results['graph_data']['nodes'])} nodes")
        print(f"  - {len(results['graph_data']['edges'])} edges")
        print(f"  - Entity breakdown:")
        for entity_type, count in results['graph_data']['entity_counts'].items():
            print(f"    • {entity_type}: {count}")
    
    print("\n" + "=" * 60)
    print("Phase 1 Complete! ✓")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Review processed data in data/processed/")
    print("2. Proceed to Phase 2: Embedding + FAISS Setup")


if __name__ == "__main__":
    main()


