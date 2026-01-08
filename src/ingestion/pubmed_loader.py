import pandas as pd
import os

def load_pubmed_csv(file_path):
    """
    Load PubMed dataset (RCT CSV), group by abstract_id, and return DataFrame with concatenated abstract_text and list of target sections.
    """
    df = pd.read_csv(file_path)
    # Combine lines to form full abstract and section breakdown
    result = (
        df.groupby('abstract_id')
        .agg({
            'abstract_text': lambda x: ' '.join(x),
            'target': list,
            'line_id': list,
            'line_number': list,
            'total_lines': 'first'
        })
        .reset_index()
    )
    return result

if __name__ == "__main__":
    # Demo: load dev.csv
    demo_csv = os.path.join("data", "raw", "PubMed_200k_RCT", "dev.csv")
    df = load_pubmed_csv(demo_csv)
    print(f"Loaded {len(df)} abstracts. Example:")
    print(df.head())

