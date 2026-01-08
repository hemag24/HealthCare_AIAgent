"""
Entity Parser using scispacy's en_core_sci_md model
Extracts medical entities (diseases, drugs, symptoms, genes) from text.
"""
import spacy
import pandas as pd
from typing import List, Dict, Set
import warnings
warnings.filterwarnings('ignore')


class MedicalEntityParser:
    """
    Parser for extracting medical entities from text using scispacy.
    """
    
    def __init__(self, model_name: str = "en_core_sci_md"):
        """
        Initialize the parser with scispacy model.
        
        Args:
            model_name: Name of the scispacy model to use
            
        Raises:
            OSError: If the model cannot be loaded
        """
        try:
            self.nlp = spacy.load(model_name)
        except OSError as e:
            raise OSError(f"Model '{model_name}' not found") from e
    
    def extract_entities(self, text: str) -> Dict[str, List[str]]:
        """
        Extract medical entities from text.
        
        Args:
            text: Input text to parse
            
        Returns:
            Dictionary with entity types as keys and lists of unique entities as values
        """
        if not text or pd.isna(text):
            return {"diseases": [], "drugs": [], "symptoms": [], "genes": []}
        
        doc = self.nlp(text)
        
        entities = {
            "diseases": set(),
            "drugs": set(),
            "symptoms": set(),
            "genes": set()
        }
        
        # Extract named entities
        for ent in doc.ents:
            entity_text = ent.text.strip().lower()
            label = ent.label_.upper()  # scispacy uses uppercase labels
            
            # Map scispacy labels to our categories
            # Common scispacy labels: DISEASE, CHEMICAL, GENE_OR_GENE_PRODUCT, etc.
            if label in ["DISEASE", "DISORDER", "SYNDROME", "PATHOLOGY", "DISEASE_CAUSING_AGENT"]:
                entities["diseases"].add(entity_text)
            elif label in ["CHEMICAL", "DRUG", "MEDICATION", "COMPOUND", "ORGANIC_CHEMICAL", 
                          "INORGANIC_CHEMICAL", "PHARMACEUTICAL"]:
                entities["drugs"].add(entity_text)
            elif label in ["SYMPTOM", "SIGN", "FINDING", "CLINICAL_ATTRIBUTE"]:
                entities["symptoms"].add(entity_text)
            elif label in ["GENE_OR_GENE_PRODUCT", "GENE", "PROTEIN", "MUTATION", 
                          "GENE_OR_GENE_PRODUCT", "AMINO_ACID", "NUCLEOTIDE"]:
                entities["genes"].add(entity_text)
        
        # Convert sets to sorted lists for consistency
        return {k: sorted(list(v)) for k, v in entities.items()}
    
    def extract_entities_batch(self, texts: List[str]) -> List[Dict[str, List[str]]]:
        """
        Extract entities from multiple texts efficiently.
        
        Args:
            texts: List of texts to parse
            
        Returns:
            List of entity dictionaries
        """
        return [self.extract_entities(text) for text in texts]
    
    def get_entity_counts(self, text: str) -> Dict[str, int]:
        """
        Get counts of each entity type in text.
        
        Args:
            text: Input text to parse
            
        Returns:
            Dictionary with entity type counts
        """
        entities = self.extract_entities(text)
        return {k: len(v) for k, v in entities.items()}

