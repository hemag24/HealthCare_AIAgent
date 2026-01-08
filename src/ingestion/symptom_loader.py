import pandas as pd
import os

def load_symptom_severity(file_path):
    """
    Loads symptom severity mapping (Symptom-severity.csv)
    """
    df = pd.read_csv(file_path)
    df['Symptom'] = df['Symptom'].str.strip().str.lower()
    df['weight'] = pd.to_numeric(df['weight'], errors='coerce').fillna(0)
    return df

if __name__ == "__main__":
    demo_csv = os.path.join("data", "raw", "Symptom-severity.csv")
    df = load_symptom_severity(demo_csv)
    print(f"Loaded {len(df)} symptoms. Example:")
    print(df.head())


