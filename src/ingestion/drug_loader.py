import pandas as pd
import os

def load_drugscom_csv(file_path):
    """
    Loads Drugs.com dataset for drug side effects and related information.
    """
    df = pd.read_csv(file_path)
    # Normalize: lowercase drug name, strip whitespace, drop NAs
    df['drug_name'] = df['drug_name'].str.strip().str.lower()
    df['medical_condition'] = df['medical_condition'].str.strip().str.lower()
    df = df.dropna(subset=['drug_name', 'medical_condition'])
    return df

if __name__ == "__main__":
    demo_csv = os.path.join("data", "raw", "drugs_side_effects_drugs_com.csv")
    df = load_drugscom_csv(demo_csv)
    print(f"Loaded {len(df)} drug records. Example:")
    print(df.head())


