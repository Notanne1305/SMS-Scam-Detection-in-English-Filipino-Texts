import os
import re
import numpy as np
import pandas as pd

# ---------------------------------------------------------
# DIRECTORY ROUTING
# ---------------------------------------------------------
RAW_DIR = os.path.join("data", "raw")
PREPROCESSED_DIR = os.path.join("data", "preprocessed")

# Ensure output directory exists
os.makedirs(PREPROCESSED_DIR, exist_ok=True)

def preprocess_and_annotate(input_csv, output_csv, text_col="text", dataset_type="scam_only", label_col=None):
    """
    Cleans and annotates SMS datasets according to the proposed thesis methodology (Section 2.2),
    equipped with highly observant regex patterns for Philippine smishing context.
    """
    print(f"Loading '{input_csv}'...")

    if not os.path.exists(input_csv):
        raise FileNotFoundError(f"Could not find the file at: {input_csv}")

    df = pd.read_csv(input_csv, encoding="utf-8", encoding_errors="replace")

    if text_col not in df.columns:
        raise ValueError(f"Column '{text_col}' not found in the dataset.")

    if dataset_type == 'mixed' and label_col is None:
        raise ValueError("For mixed datasets, label_col must be provided.")

    df_clean = df[[text_col]].copy()
    if dataset_type == 'mixed' and label_col in df.columns:
        df_clean[label_col] = df[label_col]

    df_clean.rename(columns={text_col: "Text"}, inplace=True)

    # ---------------------------------------------------------
    # SECTION 2.2.1: Text Cleaning and Normalization
    # ---------------------------------------------------------
    initial_count = len(df_clean)
    df_clean.drop_duplicates(subset=['Text'], inplace=True)
    print(f"Removed {initial_count - len(df_clean)} duplicate messages.")

    # Lowercasing and cleaning unnecessary control/weird unicode characters while preserving structure
    df_clean["Cleaned_Text"] = df_clean["Text"].str.lower()
    df_clean["Cleaned_Text"] = df_clean["Cleaned_Text"].apply(lambda x: re.sub(r'[^\w\s.,!?@/:-]', ' ', str(x)))

    # Detect Language (Preserving Taglish/mixed-language as stated in 2.2.1)
    filipino_markers = r"\b(?:ng|mga|ang|sa|na|ko|mo|yung|ikaw|kita|tayo|kayo|nito|naka|lang|pa|ba|ako|sakin|sayo|namin|natin|niyo|kanila|amin|atin|inyo|kanya|siya|daw|raw|pala|naman|din|rin|po|opo|oho|eh|ano|bakit|paano|saan|kailan|sino|alin|magkano|ilan|gaano|kumusta|salamat|sorry|paalam|ngayon|agad|swerte|panalo|nagwagi|libre|pera|sweldo|utang|magparehistro|tumaya)\b"
    df_clean["Language"] = np.where(
        df_clean["Cleaned_Text"].str.contains(filipino_markers, case=False, regex=True, na=False),
        "Taglish",
        "English"
    )

    # ---------------------------------------------------------
    # SECTION 2.2.2: Highly Observant Scam Feature Annotation
    # ---------------------------------------------------------

    # 1. Urgency Language (Expanded for time pressure & delivery notices)
    urgency_keywords = r"\b(?:ngayon|today|asap|act now|limited|24\s*hours|24\s*hrs|expire|soon|immediately|agad|hurry|last chance|now|urgent|emergency|critical|deadline|tonight|this week|agahan|madali|mabilis|kailangan na|oras|limitado|couldn't reach you|suspended|deactivated|restricted|habang|nandito pa|hanggang)\b"
    df_clean["has_urgency"] = np.where(df_clean["Cleaned_Text"].str.contains(urgency_keywords, regex=True, na=False), 1, 0)

    # 2. Suspicious Keywords (Expanded for local gaming, registration traps, delivery scams)
    sus_keywords = r"\b(?:win|panalo|nagwagi|otp|password|block|alert|warning|verify|confirm|click|swerte|bonus|lucky|claim|update|deal|package|prize|nanalo|premyo|gantimpala|babala|kumpirmahin|i-click|link|scam|fraud|phishing|hack|parcel|delivery|j&t|shopee|lazada|spin|jackpot|bingo|casino|sabong|vip|register|mag-register|maglaro|sumali|tumaya|magparehistro|reply)\b"
    df_clean["has_sus_keyword"] = np.where(df_clean["Cleaned_Text"].str.contains(sus_keywords, regex=True, na=False), 1, 0)

    # 3. Financial Lure Terms (Enhanced for amounts like ₱7777, k-notation like 100k, and local terms)
    fin_keywords = r"(?:\b(?:peso|php|₱|\$|cash|loan|utang|bank|gcash|paymaya|maya|prize|free|libre|salary|sweldo|pera|money|reward|discount|interest|credit|debt|payment|transaction|deposit|withdraw|investment|profit|earn|kita|pautang|pahiram|gantimpala|libreng pera|cash prize|komisyon|commission)\b|\b[pP]\d+|\d+\s*pesos|\d+[kKmM]\b)"
    df_clean["has_financial_lure"] = np.where(df_clean["Cleaned_Text"].str.contains(fin_keywords, regex=True, na=False), 1, 0)

    # 4. Suspicious URL Patterns & Numbers (Handles weird spaces, brackets, and all TLDs like .auction, .ph, .com, etc.)
    url_pattern = r"(?:http|www|[a-zA-Z0-9-]+\.(?:com|ph|link|click|bond|auction|de|me|xyz|top|cc|net|org|info|io)|bit\.ly|tinyurl|goo\.gl|ow\.ly|t\.me|wa\.me|viber|browser|\[.*\]|(?:\b09\d{9}\b|\+639\d{9}\b))"
    df_clean["has_sus_url_num"] = np.where(df_clean["Cleaned_Text"].str.contains(url_pattern, regex=True, na=False), 1, 0)

    # ---------------------------------------------------------
    # SECTION 2.2.3: Label Encoding
    # ---------------------------------------------------------
    if dataset_type == 'scam_only':
        df_clean["Label"] = 1
    elif dataset_type == 'ham_only':
        df_clean["Label"] = 0
    elif dataset_type == 'mixed':
        df_clean["Label"] = np.where(df_clean[label_col].astype(str).str.lower() == 'spam', 1, 0)
        df_clean.drop(columns=[label_col], inplace=True)

    # Cleanup temporary working columns
    df_clean.drop(columns=["Cleaned_Text"], inplace=True)

    # Save to preprocessed folder
    os.makedirs(os.path.dirname(output_csv) or '.', exist_ok=True)
    tmp_output = output_csv + ".tmp"

    try:
        df_clean.to_csv(tmp_output, index=False, encoding="utf-8")
        os.replace(tmp_output, output_csv)
    except PermissionError as exc:
        if os.path.exists(tmp_output):
            os.remove(tmp_output)
        raise PermissionError(
            f"Could not write to '{output_csv}'. Close any program using this file and try again."
        ) from exc

    print(f"Success! Processed and highly annotated {len(df_clean)} rows.")
    print(f"Saved to: '{output_csv}'\n")
    return df_clean

# ==========================================
# EXECUTION (MULTI-BATCH PROCESSING)
# ==========================================
if __name__ == "__main__":
    
    # --- BATCH 1 ---
    input_batch1 = os.path.join(RAW_DIR, "SPAM_SMS.csv")
    output_batch1 = os.path.join(PREPROCESSED_DIR, "CLEANED_SPAM_SMS.csv")
    
    print("\n--- Processing Batch 1 ---")
    try:
        preprocess_and_annotate(
            input_csv=input_batch1, 
            output_csv=output_batch1, 
            text_col="text", 
            dataset_type="scam_only"
        )
    except Exception as e:
        print(f"Failed to process Batch 1: {e}")

    # # --- BATCH 2 (Template for future files) ---
    # # To use this later, just drop your new file in data/raw/ and uncomment below:
    
    # input_batch2 = os.path.join(RAW_DIR, "SPAM_SMS_BATCH2.csv")
    # output_batch2 = os.path.join(PREPROCESSED_DIR, "CLEANED_SPAM_SMS_2.csv")
    
    # print("\n--- Processing Batch 2 ---")
    # try:
    #     preprocess_and_annotate(
    #         input_csv=input_batch2, 
    #         output_csv=output_batch2, 
    #         text_col="text",  # Change to 'Message' or 'SMS' if your new CSV uses a different column name
    #         dataset_type="scam_only"
    #     )
    # except Exception as e:
    #     print(f"Failed to process Batch 2: {e}")
    