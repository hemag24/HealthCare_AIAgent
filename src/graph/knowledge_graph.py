"""
Medical Knowledge Graph Module
Wraps NetworkX to manage the disease-drug-symptom-gene graph.
"""
import networkx as nx
import json
import pickle
from pathlib import Path
from typing import Dict, List, Any, Optional

class MedicalKnowledgeGraph:
    def __init__(self):
        self.graph = nx.Graph()
        self.stats = {}

    def load_from_json(self, json_path: str):
        """
        Load nodes and edges from Phase 1 JSON output.
        """
        print(f"Loading graph data from {json_path}...")
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Add nodes
        nodes = data.get('nodes', [])
        print(f"Adding {len(nodes)} nodes...")
        for node in nodes:
            self.graph.add_node(
                node['id'],
                type=node['type'],
                **node.get('properties', {})
            )
            
        # Add edges
        edges = data.get('edges', [])
        print(f"Adding {len(edges)} edges...")
        for edge in edges:
            self.graph.add_edge(
                edge['source'],
                edge['target'],
                relation=edge.get('type', edge.get('relation', 'unknown')),
                weight=edge.get('weight', 1.0)
            )
            
        print("✓ Graph construction complete.")
        self._update_stats()

    def _update_stats(self):
        """Update internal statistics."""
        self.stats = {
            "total_nodes": self.graph.number_of_nodes(),
            "total_edges": self.graph.number_of_edges(),
            "density": nx.density(self.graph)
        }

    def get_stats(self) -> Dict[str, Any]:
        """Return graph statistics."""
        return self.stats

    def save_graph(self, output_path: str):
        """Save the graph object as a pickle file."""
        print(f"Saving graph to {output_path}...")
        with open(output_path, 'wb') as f:
            pickle.dump(self.graph, f)
        print("✓ Graph saved.")

    def load_graph(self, input_path: str):
        """Load a saved graph object."""
        print(f"Loading graph from {input_path}...")
        with open(input_path, 'rb') as f:
            self.graph = pickle.load(f)
        self._update_stats()
        print("✓ Graph loaded.")
