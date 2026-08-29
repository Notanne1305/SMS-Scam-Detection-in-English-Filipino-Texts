import os
import pandas as pd
import random
import re

# File Paths
PREPROCESSED_DIR = os.path.join("data", "preprocessed")
TRAIN_FILE = os.path.join(PREPROCESSED_DIR, "train_70.csv")
BALANCED_TRAIN_FILE = os.path.join(PREPROCESSED_DIR, "train_70_balanced.csv")

def simple_text_augmentation(text):
    """
    Applies light augmentation to create synthetic variations of scam messages.
    Simulates synonym replacement and random swapping.
    """
    words = str(text).split()
    if len(words) < 4:
        return text # Too short to augment
    
    # Randomly choose an augmentation technique
    aug_type = random.choice(['swap', 'drop', 'duplicate'])
    
    if aug_type == 'swap':
        # Swap two adjacent words
        idx = random.randint(0, len(words) - 2)
        words[idx], words[idx+1] = words[idx+1], words[idx]
    
    elif aug_type == 'drop':
        # Drop one random word (simulating informal texting)
        idx = random.randint(0, len(words) - 1)
        words.pop(idx)
        
    elif aug_type == 'duplicate':
        # Duplicate an urgent word
        idx = random.randint(0, len(words) - 1)
        words.insert(idx, words[idx])
        
    return " ".join(words)

def optimize_training_data():
    print("========================================")
    print(" STEP 5: TRAINING DATA OPTIMIZATION")
    print("========================================\n")
    
    if not os.path.exists(TRAIN_FILE):
        print(f"Error: {TRAIN_FILE} not found!")
        return

    df_train = pd.read_csv(TRAIN_FILE)
    
    # 1. Check current imbalance
    ham_count = len(df_train[df_train['Label'] == 0])
    scam_count = len(df_train[df_train['Label'] == 1])
    deficit = ham_count - scam_count
    
    print(f"Current Training Distribution:")
    print(f" Ham (0):  {ham_count}")
    print(f" Scam (1): {scam_count}")
    
    if deficit <= 0:
        print("Dataset is already balanced or has more scams. No augmentation needed.")
        return
        
    print(f"\nImbalance detected! Generating {deficit} synthetic Scam messages...")
    
    # 2. Separate the scam messages
    df_scam = df_train[df_train['Label'] == 1].copy()
    
    # 3. Generate synthetic data (Textual Oversampling / SMOTE equivalent)
    synthetic_rows = []
    
    # Loop until we generate enough synthetic messages to cover the deficit
    while len(synthetic_rows) < deficit:
        # Sample a random real scam message
        sample = df_scam.sample(1).iloc[0]
        
        # Augment its text
        augmented_text = simple_text_augmentation(sample['Text'])
        
        # Create the synthetic row (copying all original feature flags)
        new_row = sample.copy()
        new_row['Text'] = augmented_text
        synthetic_rows.append(new_row)
        
        # Print progress every 1000 rows
        if len(synthetic_rows) % 1000 == 0:
            print(f" Generated {len(synthetic_rows)} / {deficit}...")

    df_synthetic = pd.DataFrame(synthetic_rows)
    
    # 4. Merge original training data with synthetic data
    df_balanced = pd.concat([df_train, df_synthetic], ignore_index=True)
    
    # 5. Shuffle the balanced dataset
    df_balanced = df_balanced.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # 6. Save the optimized training set
    df_balanced.to_csv(BALANCED_TRAIN_FILE, index=False, encoding="utf-8")
    
    print("\n=== OPTIMIZATION COMPLETE ===")
    print("New Balanced Training Distribution:")
    print(df_balanced['Label'].value_counts().rename({1: "Scam (1)", 0: "Ham (0)"}))
    print(f"\nSaved optimized training data to: {BALANCED_TRAIN_FILE}")
    print("========================================")

if __name__ == "__main__":
    optimize_training_data()