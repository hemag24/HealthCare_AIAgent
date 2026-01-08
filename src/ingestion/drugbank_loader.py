import pandas as pd
import os

def load_drugbank_csv(file_path):
    """
    Loads DrugBank vocabulary csv for drug entity/identifier information.
    """
    df = pd.read_csv(file_path)
    # Typical cleanup: lower-case common name, strip whitespace from IDs
    df['Common name'] = df['Common name'].astype(str).str.strip().str.lower()
    df['DrugBank ID'] = df['DrugBank ID'].astype(str).str.strip()
    return df

if __name__ == "__main__":
    demo_csv = os.path.join("data", "raw", "drugbank vocabulary.csv")
    df = load_drugbank_csv(demo_csv)
    print(f"Loaded {len(df)} DrugBank entries. Example:")
    print(df.head())


