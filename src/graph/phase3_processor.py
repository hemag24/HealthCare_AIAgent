"""
Phase 3: Graph RAG - Knowledge Graph Construction
"""
import sys
from pathlib import Path

# Add src to path
src_dir = Path(__file__).parent.parent.absolute()
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from graph.knowledge_graph import MedicalKnowledgeGraph

def main():
    print("=" * 60)
    print("Phase 3: Knowledge Graph Construction")
    print("=" * 60)
    
    # Paths
    base_dir = Path(__file__).parent.parent.parent
    data_dir = base_dir / "data"
    input_json = data_dir / "processed" / "graph_store_data.json"
    output_dir = data_dir / "graph_store"
    output_dir.mkdir(exist_ok=True)
    output_graph_path = output_dir / "knowledge_graph.pkl"
    
    if not input_json.exists():
        print(f"Error: Input file not found at {input_json}")
        print("Please run Phase 1 first.")
        return

    # Initialize and load
    kg = MedicalKnowledgeGraph()
    kg.load_from_json(str(input_json))
    
    # Save processed graph
    kg.save_graph(str(output_graph_path))
    
    # Display stats
    stats = kg.get_stats()
    print("\nGraph Statistics:")
    print(f"  - Nodes: {stats['total_nodes']}")
    print(f"  - Edges: {stats['total_edges']}")
    print(f"  - Density: {stats['density']:.6f}")
    
    print("\n" + "=" * 60)
    print("Phase 3 Complete! ✓")
    print("=" * 60)

if __name__ == "__main__":
    main()
