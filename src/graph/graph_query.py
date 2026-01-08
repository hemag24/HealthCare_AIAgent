"""
Graph Query Engine
Handles traversal and relationship finding in the Medical Knowledge Graph.
"""
import networkx as nx
from typing import List, Dict, Any, Tuple

class GraphQueryEngine:
    def __init__(self, graph: nx.Graph):
        self.graph = graph

    def find_related_entities(self, entity_id: str, relation_type: str = None, target_type: str = None, depth: int = 1) -> List[Dict[str, Any]]:
        """
        Find entities related to the start entity.
        """
        if entity_id not in self.graph:
            return []

        results = []
        # Get neighbors
        neighbors = list(self.graph.neighbors(entity_id))
        
        for neighbor in neighbors:
            edge_data = self.graph.get_edge_data(entity_id, neighbor)
            node_data = self.graph.nodes[neighbor]
            
            # Filter by relation type if specified
            if relation_type and edge_data.get('relation') != relation_type:
                continue
                
            # Filter by target node type if specified
            if target_type and node_data.get('type') != target_type:
                continue

            results.append({
                "id": neighbor,
                "type": node_data.get('type'),
                "relation": edge_data.get('relation'),
                "properties": node_data
            })
            
        return results

    def find_path(self, start_id: str, end_id: str) -> List[str]:
        """
        Find the shortest path between two entities.
        """
        try:
            return nx.shortest_path(self.graph, source=start_id, target=end_id)
        except nx.NetworkXNoPath:
            return []
        except nx.NodeNotFound:
            return []

    def find_drugs_for_symptom(self, symptom_id: str) -> List[str]:
        """
        Find drugs that treat conditions associated with a symptom.
        Path: Symptom -> (HAS_SYMPTOM) -> Disease -> (TREATED_BY) -> Drug
        """
        diseases = self.find_related_entities(
            symptom_id, 
            relation_type="HAS_SYMPTOM" # Note: direction might vary, verifying during traversal
        ) 
        # Actually usually Disease -> HAS_SYMPTOM -> Symptom.
        # So if we are at Symptom, we look for neighbors.
        
        # Let's assume edges are undirected or we check both ways
        # NetworkX Graph is undirected by default unless DiGraph is used.
        # Our base class uses nx.Graph(), so it's undirected.
        
        drugs = set()
        for disease in diseases:
            disease_id = disease['id']
            # Find drugs for this disease
            related_drugs = self.find_related_entities(
                disease_id,
                relation_type="TREATED_BY",
                target_type="DRUG"
            )
            for drug in related_drugs:
                drugs.add(drug['id'])
                
        return list(drugs)
