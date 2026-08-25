import os
import pandas as pd
from sklearn.model_selection import train_test_split

# File Paths
PREPROCESSED_DIR = os.path.join("data", "preprocessed")
MASTER_FILE = os.path.join(PREPROCESSED_DIR, "master_dataset.csv")

def perform_stratified_split():
    print(f"Loading master dataset: {MASTER_FILE}")
    if not os.path.exists(MASTER_FILE):
        print("Error: master_dataset.csv not found! Run merge_dataset.py first.")
        return

    df = pd.read_csv(MASTER_FILE)

    # Create a composite stratification key (Class + Language)
    df['Stratify_Key'] = df['Label'].astype(str) + "_" + df['Language']

    # 1. Split out the 70% Training set
    train_df, temp_df = train_test_split(
        df, 
        test_size=0.30, 
        stratify=df['Stratify_Key'], 
        random_state=42
    )

    # 2. Split the remaining 30% perfectly in half to get 15% Val and 15% Test
    val_df, test_df = train_test_split(
        temp_df, 
        test_size=0.50, 
        stratify=temp_df['Stratify_Key'], 
        random_state=42
    )

    # Drop the temporary Stratify_Key column to keep the data clean
    train_df = train_df.drop(columns=['Stratify_Key'])
    val_df = val_df.drop(columns=['Stratify_Key'])
    test_df = test_df.drop(columns=['Stratify_Key'])

    # Save the splits back to the preprocessed folder
    train_df.to_csv(os.path.join(PREPROCESSED_DIR, "train_70.csv"), index=False, encoding="utf-8")
    val_df.to_csv(os.path.join(PREPROCESSED_DIR, "val_15.csv"), index=False, encoding="utf-8")
    test_df.to_csv(os.path.join(PREPROCESSED_DIR, "test_15.csv"), index=False, encoding="utf-8")

    print("\n=== STRATIFIED SPLIT SUCCESSFUL ===")
    print(f"Total Master Dataset: {len(df)} rows")
    print(f"Train Set (70%):      {len(train_df)} rows")
    print(f"Validation Set (15%): {len(val_df)} rows")
    print(f"Test Set (15%):       {len(test_df)} rows")
    
    print("\nSample Stratification Check (Test Set - Label Distribution):")
    print(test_df['Label'].value_counts().rename({1: "Scam (1)", 0: "Ham (0)"}))

if __name__ == "__main__":
    perform_stratified_split()