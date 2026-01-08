import sys
from pathlib import Path
import networkx as nx

# Add src to path
src_dir = Path(__file__).parent.parent.absolute()
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from graph.knowledge_graph import MedicalKnowledgeGraph

def demo_graph():
    print("Loading Knowledge Graph...")
    base_dir = Path(__file__).parent.parent.parent
    graph_path = base_dir / "data" / "graph_store" / "knowledge_graph.pkl"
    
    kg = MedicalKnowledgeGraph()
    kg.load_graph(str(graph_path))
    
    print(f"Graph Loaded!")
    print(f"Total Nodes: {kg.graph.number_of_nodes()}")
    print(f"Total Edges: {kg.graph.number_of_edges()}")
    
    print("\n--- Sample Nodes ---")
    nodes = list(kg.graph.nodes(data=True))[:5]
    for n, data in nodes:
        print(f"ID: {n} | Type: {data.get('type')} | Name: {data.get('name')}")
        
    print("\n--- Sample Edges ---")
    edges = list(kg.graph.edges(data=True))[:5]
    for u, v, data in edges:
        print(f"{u} --[{data.get('relation')}]--> {v}")

    print("\n--- Diabetes Neighborhood ---")
    try:
        # Find diabetes node
        diabetes_nodes = [n for n, d in kg.graph.nodes(data=True) if 'diabetes' in str(d.get('name', '')).lower()]
        if diabetes_nodes:
            target = diabetes_nodes[0]
            print(f"Neighbors for {target}:")
            neighbors = list(kg.graph.neighbors(target))
            for n in neighbors[:5]: # Show first 5
                 print(f"  -> {n} ({kg.graph.nodes[n].get('name')})")
    except Exception as e:
        print(f"Error querying neighborhood: {e}")

if __name__ == "__main__":
    demo_graph()
