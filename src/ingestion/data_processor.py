"""
Data Processor for structuring data for vector and graph storage.
Combines data loaders with entity extraction to prepare data for Phase 2.
"""
import pandas as pd
import os
from typing import Dict, List, Any
from .entity_parser import MedicalEntityParser
from .pubmed_loader import load_pubmed_csv
from .drug_loader import load_drugscom_csv
from .symptom_loader import load_symptom_severity
from .drugbank_loader import load_drugbank_csv


class DataProcessor:
    """
    Processes and structures data for vector store (FAISS) and graph store (NetworkX).
    """
    
    def __init__(self, entity_parser: MedicalEntityParser = None):
        """
        Initialize the data processor.
        
        Args:
            entity_parser: MedicalEntityParser instance (creates one if not provided)
        """
        self.entity_parser = entity_parser or MedicalEntityParser()
    
    def process_pubmed_for_vector_store(self, pubmed_df: pd.DataFrame) -> pd.DataFrame:
        """
        Process PubMed abstracts for vector storage (FAISS).
        Adds entity information and structures data for embedding.
        
        Args:
            pubmed_df: DataFrame from load_pubmed_csv
            
        Returns:
            DataFrame structured for vector storage with columns:
            - abstract_id, abstract_text, entities, metadata
        """
        print("Processing PubMed abstracts for vector storage...")
        
        # Extract entities for each abstract
        abstracts = pubmed_df['abstract_text'].tolist()
        entity_results = self.entity_parser.extract_entities_batch(abstracts)
        
        # Create structured DataFrame
        vector_data = pd.DataFrame({
            'abstract_id': pubmed_df['abstract_id'],
            'abstract_text': pubmed_df['abstract_text'],
            'entities': [entities for entities in entity_results],
            'diseases': [entities['diseases'] for entities in entity_results],
            'drugs': [entities['drugs'] for entities in entity_results],
            'symptoms': [entities['symptoms'] for entities in entity_results],
            'genes': [entities['genes'] for entities in entity_results],
            'sections': pubmed_df['target'],
            'total_lines': pubmed_df['total_lines']
        })
        
        # Add metadata column for filtering
        vector_data['metadata'] = vector_data.apply(
            lambda row: {
                'abstract_id': row['abstract_id'],
                'entity_count': len(row['diseases']) + len(row['drugs']) + len(row['symptoms']) + len(row['genes']),
                'has_diseases': len(row['diseases']) > 0,
                'has_drugs': len(row['drugs']) > 0,
                'has_symptoms': len(row['symptoms']) > 0,
                'has_genes': len(row['genes']) > 0
            },
            axis=1
        )
        
        print(f"Processed {len(vector_data)} abstracts for vector storage")
        return vector_data
    
    def process_data_for_graph_store(
        self,
        pubmed_df: pd.DataFrame,
        drugs_df: pd.DataFrame,
        symptoms_df: pd.DataFrame,
        drugbank_df: pd.DataFrame
    ) -> Dict[str, Any]:
        """
        Process all data sources for graph storage (NetworkX).
        Creates structured data for building knowledge graph.
        Optimized version with improved performance.
        
        Args:
            pubmed_df: DataFrame from load_pubmed_csv
            drugs_df: DataFrame from load_drugscom_csv
            symptoms_df: DataFrame from load_symptom_severity
            drugbank_df: DataFrame from load_drugbank_csv
            
        Returns:
            Dictionary with structured graph data:
            - nodes: List of node dictionaries
            - edges: List of edge dictionaries
            - entity_mappings: Mappings for entity resolution
        """
        print("Processing data for graph storage...")
        
        # Extract entities from PubMed abstracts
        abstracts = pubmed_df['abstract_text'].tolist()
        abstract_ids = pubmed_df['abstract_id'].tolist()
        entity_results = self.entity_parser.extract_entities_batch(abstracts)
        
        # Collect all unique entities from all sources
        all_diseases, all_drugs, all_symptoms, all_genes = self._collect_all_entities(
            entity_results, drugs_df, symptoms_df, drugbank_df
        )
        
        # Create nodes
        nodes, node_id_map, entity_counts = self._create_nodes(
            all_diseases, all_drugs, all_symptoms, all_genes
        )
        
        # Create edges
        edge_dict = self._create_edges_from_pubmed(
            entity_results, abstract_ids, node_id_map
        )
        self._add_edges_from_drugs_com(drugs_df, node_id_map, edge_dict)
        
        # Convert edge_dict to list
        edges = list(edge_dict.values())
        
        print(f"Created {len(nodes)} nodes and {len(edges)} edges for graph storage")
        
        return {
            'nodes': nodes,
            'edges': edges,
            'node_id_map': node_id_map,
            'entity_counts': entity_counts
        }
    
    def _collect_all_entities(
        self,
        entity_results: List[Dict[str, List[str]]],
        drugs_df: pd.DataFrame,
        symptoms_df: pd.DataFrame,
        drugbank_df: pd.DataFrame
    ) -> tuple:
        """
        Collect all unique entities from all data sources.
        
        Args:
            entity_results: List of entity dictionaries from PubMed abstracts
            drugs_df: DataFrame from Drugs.com
            symptoms_df: DataFrame from symptoms dataset
            drugbank_df: DataFrame from DrugBank
            
        Returns:
            Tuple of (diseases_set, drugs_set, symptoms_set, genes_set)
        """
        # Initialize sets
        all_diseases = set()
        all_drugs = set()
        all_symptoms = set()
        all_genes = set()
        
        # Collect from PubMed abstracts
        for entities in entity_results:
            all_diseases.update(entities['diseases'])
            all_drugs.update(entities['drugs'])
            all_symptoms.update(entities['symptoms'])
            all_genes.update(entities['genes'])
        
        # Add from Drugs.com dataset
        if not drugs_df.empty:
            if 'drug_name' in drugs_df.columns:
                all_drugs.update(drugs_df['drug_name'].dropna().str.lower())
            if 'medical_condition' in drugs_df.columns:
                all_diseases.update(drugs_df['medical_condition'].dropna().str.lower())
        
        # Add from symptoms dataset
        if not symptoms_df.empty and 'Symptom' in symptoms_df.columns:
            all_symptoms.update(symptoms_df['Symptom'].dropna().str.lower())
        
        # Add from DrugBank dataset
        if not drugbank_df.empty and 'Common name' in drugbank_df.columns:
            all_drugs.update(drugbank_df['Common name'].dropna().str.lower())
        
        # Filter out empty strings
        return (
            {e for e in all_diseases if e},
            {e for e in all_drugs if e},
            {e for e in all_symptoms if e},
            {e for e in all_genes if e}
        )
    
    def _create_nodes(
        self,
        all_diseases: set,
        all_drugs: set,
        all_symptoms: set,
        all_genes: set
    ) -> tuple:
        """
        Create graph nodes from entity sets.
        
        Args:
            all_diseases: Set of disease entities
            all_drugs: Set of drug entities
            all_symptoms: Set of symptom entities
            all_genes: Set of gene entities
            
        Returns:
            Tuple of (nodes_list, node_id_map, entity_counts_dict)
        """
        nodes = []
        node_id_map = {}
        node_id_counter = 0
        entity_counts = {'diseases': 0, 'drugs': 0, 'symptoms': 0, 'genes': 0}
        
        # Create nodes for each entity type
        entity_configs = [
            (all_diseases, 'disease', str.title),
            (all_drugs, 'drug', str.title),
            (all_symptoms, 'symptom', str.title),
            (all_genes, 'gene', str.upper)
        ]
        
        for entity_set, entity_type, label_func in entity_configs:
            count = 0
            for entity in entity_set:
                node_id = f"{entity_type}_{node_id_counter}"
                nodes.append({
                    'id': node_id,
                    'type': entity_type,
                    'name': entity,
                    'label': label_func(entity)
                })
                node_id_map[(entity_type, entity)] = node_id
                node_id_counter += 1
                count += 1
            
            # Store count for this entity type
            entity_counts[f'{entity_type}s'] = count
        
        return nodes, node_id_map, entity_counts
    
    def _create_edges_from_pubmed(
        self,
        entity_results: List[Dict[str, List[str]]],
        abstract_ids: List[str],
        node_id_map: Dict[tuple, str]
    ) -> Dict[tuple, Dict[str, Any]]:
        """
        Create edges from PubMed abstracts.
        
        Args:
            entity_results: List of entity dictionaries from abstracts
            abstract_ids: List of abstract IDs
            node_id_map: Mapping from (entity_type, entity_name) to node_id
            
        Returns:
            Dictionary of edges keyed by (source, target, type)
        """
        edge_dict = {}
        
        for idx, entities in enumerate(entity_results):
            abstract_id = abstract_ids[idx]
            
            # Create all edge types for this abstract
            self._add_bipartite_edges(
                entities['diseases'], entities['drugs'],
                'disease', 'drug', 'treats',
                abstract_id, node_id_map, edge_dict
            )
            self._add_bipartite_edges(
                entities['diseases'], entities['symptoms'],
                'disease', 'symptom', 'has_symptom',
                abstract_id, node_id_map, edge_dict
            )
            self._add_bipartite_edges(
                entities['diseases'], entities['genes'],
                'disease', 'gene', 'associated_with_gene',
                abstract_id, node_id_map, edge_dict
            )
        
        return edge_dict
    
    def _add_bipartite_edges(
        self,
        source_entities: List[str],
        target_entities: List[str],
        source_type: str,
        target_type: str,
        edge_type: str,
        abstract_id: str,
        node_id_map: Dict[tuple, str],
        edge_dict: Dict[tuple, Dict[str, Any]]
    ):
        """
        Add edges between two sets of entities (bipartite graph).
        
        Args:
            source_entities: List of source entity names
            target_entities: List of target entity names
            source_type: Type of source entities ('disease', 'drug', etc.)
            target_type: Type of target entities ('drug', 'symptom', etc.)
            edge_type: Type of edge ('treats', 'has_symptom', etc.)
            abstract_id: ID of the source abstract
            node_id_map: Mapping from (entity_type, entity_name) to node_id
            edge_dict: Dictionary to add edges to
        """
        for source_entity in source_entities:
            source_key = (source_type, source_entity)
            if source_key not in node_id_map:
                continue
            
            source_id = node_id_map[source_key]
            
            for target_entity in target_entities:
                target_key = (target_type, target_entity)
                if target_key not in node_id_map:
                    continue
                
                target_id = node_id_map[target_key]
                edge_key = (source_id, target_id, edge_type)
                
                if edge_key not in edge_dict:
                    edge_dict[edge_key] = {
                        'source': source_id,
                        'target': target_id,
                        'type': edge_type,
                        'source_type': source_type,
                        'target_type': target_type,
                        'source_abstract': abstract_id,
                        'weight': 0
                    }
                edge_dict[edge_key]['weight'] += 1
    
    def _add_edges_from_drugs_com(
        self,
        drugs_df: pd.DataFrame,
        node_id_map: Dict[tuple, str],
        edge_dict: Dict[tuple, Dict[str, Any]]
    ):
        """
        Add edges from Drugs.com dataset.
        
        Args:
            drugs_df: DataFrame with drug and condition information
            node_id_map: Mapping from (entity_type, entity_name) to node_id
            edge_dict: Dictionary to add edges to
        """
        if drugs_df.empty or 'drug_name' not in drugs_df.columns or 'medical_condition' not in drugs_df.columns:
            return
        
        # Pre-compute valid entity sets for faster lookup
        valid_drugs = {k[1] for k in node_id_map.keys() if k[0] == 'drug'}
        valid_diseases = {k[1] for k in node_id_map.keys() if k[0] == 'disease'}
        
        # Filter rows where both entities exist
        mask = (
            drugs_df['drug_name'].isin(valid_drugs) &
            drugs_df['medical_condition'].isin(valid_diseases)
        )
        valid_rows = drugs_df[mask]
        
        # Process valid rows
        for drug, condition in zip(valid_rows['drug_name'], valid_rows['medical_condition']):
            drug_key = ('drug', drug)
            condition_key = ('disease', condition)
            
            source_id = node_id_map[drug_key]
            target_id = node_id_map[condition_key]
            edge_key = (source_id, target_id, 'treats')
            
            if edge_key not in edge_dict:
                edge_dict[edge_key] = {
                    'source': source_id,
                    'target': target_id,
                    'type': 'treats',
                    'source_type': 'drug',
                    'target_type': 'disease',
                    'source_dataset': 'drugs_com',
                    'weight': 0
                }
            edge_dict[edge_key]['weight'] += 1
    
    def process_all_data(
        self,
        pubmed_path: str = None,
        drugs_path: str = None,
        symptoms_path: str = None,
        drugbank_path: str = None
    ) -> Dict[str, Any]:
        """
        Process all data sources and return structured data for both vector and graph storage.
        
        Args:
            pubmed_path: Path to PubMed CSV file
            drugs_path: Path to Drugs.com CSV file
            symptoms_path: Path to symptoms CSV file
            drugbank_path: Path to DrugBank CSV file
            
        Returns:
            Dictionary with 'vector_data' and 'graph_data'
        """
        results = {}
        
        # Load data
        if pubmed_path and os.path.exists(pubmed_path):
            print(f"Loading PubMed data from {pubmed_path}...")
            pubmed_df = load_pubmed_csv(pubmed_path)
            results['vector_data'] = self.process_pubmed_for_vector_store(pubmed_df)
        else:
            pubmed_df = None
            print("Warning: PubMed path not provided or file not found")
        
        drugs_df = None
        if drugs_path and os.path.exists(drugs_path):
            print(f"Loading Drugs.com data from {drugs_path}...")
            drugs_df = load_drugscom_csv(drugs_path)
        
        symptoms_df = None
        if symptoms_path and os.path.exists(symptoms_path):
            print(f"Loading symptoms data from {symptoms_path}...")
            symptoms_df = load_symptom_severity(symptoms_path)
        
        drugbank_df = None
        if drugbank_path and os.path.exists(drugbank_path):
            print(f"Loading DrugBank data from {drugbank_path}...")
            drugbank_df = load_drugbank_csv(drugbank_path)
        
        # Process for graph storage
        if pubmed_df is not None:
            results['graph_data'] = self.process_data_for_graph_store(
                pubmed_df,
                drugs_df if drugs_df is not None else pd.DataFrame(),
                symptoms_df if symptoms_df is not None else pd.DataFrame(),
                drugbank_df if drugbank_df is not None else pd.DataFrame()
            )
        
        return results

