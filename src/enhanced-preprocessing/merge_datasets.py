import os
import pandas as pd

# Directories
PREPROCESSED_DIR = os.path.join("data", "preprocessed")
MASTER_FILE = os.path.join(PREPROCESSED_DIR, "master_dataset.csv")

# HARDCODED SOURCE FILES — only these four cleaned datasets are legitimate inputs.
# Never glob the folder; pipeline outputs (train_70.csv, val_15.csv, test_15.csv,
# train_70_balanced.csv) must never be re-ingested into the master dataset.
SOURCE_FILES = [
    "CLEANED_SMSSpamCollection.csv",
    "CLEANED PH Spam + Marketing SMS.csv",
    "CLEANED_tagalog_sms.csv",
    "CLEANED_Philippine_Spam_Scam_SMS.csv",
]


def merge_preprocessed_data():
    print("--- Starting Master Merge ---")

    # 1. Read ONLY the explicitly named source files
    df_list = []
    for file in SOURCE_FILES:
        filepath = os.path.join(PREPROCESSED_DIR, file)
        if not os.path.exists(filepath):
            print(f"WARNING: Source file not found, skipping: {file}")
            continue
        print(f"Reading {file}...")
        df = pd.read_csv(filepath)
        df_list.append(df)

    if not df_list:
        print("No source files found to merge!")
        return

    # 2. Concatenate all source dataframes
    master_df = pd.concat(df_list, ignore_index=True)
    initial_count = len(master_df)
    print(f"\nTotal rows before final deduplication: {initial_count}")

    # 3. Final Deduplication (Checks across all batches)
    master_df.drop_duplicates(subset=["Text"], inplace=True)
    final_count = len(master_df)
    print(f"Removed {initial_count - final_count} cross-batch duplicates.")

    # 4. Shuffle the Dataset
    # Crucial for Machine Learning so the model doesn't learn in "chunks" of specific batches
    master_df = master_df.sample(frac=1, random_state=42).reset_index(drop=True)

    # 5. Save the Master Dataset
    master_df.to_csv(MASTER_FILE, index=False, encoding="utf-8")

    print("\n=== FINAL MASTER DATASET STATS ===")
    print(f"Total Rows: {final_count}")
    print("\nLabel Distribution:")
    print(master_df['Label'].value_counts().rename({1: "Scam (1)", 0: "Ham (0)"}))
    print(f"\nSaved successfully to: {MASTER_FILE}")


if __name__ == "__main__":
    merge_preprocessed_data()