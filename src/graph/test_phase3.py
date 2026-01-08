"""
Tests for Phase 3: Graph RAG
"""
import sys
import unittest
from pathlib import Path

# Add src to path
src_dir = Path(__file__).parent.parent.absolute()
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from graph.knowledge_graph import MedicalKnowledgeGraph
from graph.graph_query import GraphQueryEngine

class TestGraphRAG(unittest.TestCase):
    
    @classmethod
    def setUpClass(cls):
        # Locate the graph pickle file
        base_dir = Path(__file__).parent.parent.parent
        cls.graph_path = base_dir / "data" / "graph_store" / "knowledge_graph.pkl"
        
        if not cls.graph_path.exists():
            print(f"Warning: Graph file not found at {cls.graph_path}. Some tests may fail.")
            cls.kg = None
        else:
            cls.kg = MedicalKnowledgeGraph()
            cls.kg.load_graph(str(cls.graph_path))
            cls.query_engine = GraphQueryEngine(cls.kg.graph)

    def test_graph_loading(self):
        if not self.kg:
            self.skipTest("Graph file not generated")
        stats = self.kg.get_stats()
        self.assertGreater(stats['total_nodes'], 0)
        self.assertGreater(stats['total_edges'], 0)
        print(f"\n[Test] Graph Stats: {stats}")

    def test_find_related(self):
        if not self.kg:
            self.skipTest("Graph file not generated")
        
        # Pick a random node to test (e.g., first one)
        nodes = list(self.kg.graph.nodes())
        if not nodes:
            self.skipTest("Graph is empty")
            
        test_node = nodes[0]
        neighbors = self.query_engine.find_related_entities(test_node)
        print(f"\n[Test] Neighbors for {test_node}: {len(neighbors)}")
        
    # More specific tests can be added once we know specific entities exist

if __name__ == '__main__':
    unittest.main()
