import pandas as pd
import numpy as np
import re

def preprocess_and_annotate(input_csv, output_csv, text_col="text", dataset_type="scam_only", label_col=None):
    """
    Cleans and annotates SMS datasets according to the proposed thesis methodology (Section 2.2).
    
    Parameters:
    - input_csv: Path to the raw CSV file.
    - output_csv: Path to save the cleaned CSV file.
    - text_col: The name of the column containing the SMS text.
    - dataset_type: 'scam_only', 'ham_only', or 'mixed'.
    - label_col: The name of the original label column (required if dataset_type is 'mixed').
    """
    print(f"Loading '{input_csv}'...")
    df = pd.read_csv(input_csv, encoding="utf-8", encoding_errors="replace")
    
    if text_col not in df.columns:
        raise ValueError(f"Column '{text_col}' not found in the dataset.")
        
    df_clean = df[[text_col]].copy()
    if dataset_type == 'mixed' and label_col in df.columns:
        df_clean[label_col] = df[label_col]
        
    df_clean.rename(columns={text_col: "Text"}, inplace=True)

    # ---------------------------------------------------------
    # SECTION 2.2.1: Text Cleaning and Normalization
    # ---------------------------------------------------------
    # 1. Eliminating duplicate entries
    initial_count = len(df_clean)
    df_clean.drop_duplicates(subset=['Text'], inplace=True)
    print(f"Removed {initial_count - len(df_clean)} duplicate messages.")

    # 2. Lowercasing and removing unnecessary symbols 
    # (Keeping basic punctuation important for context, removing weird unicode/emojis)
    df_clean["Cleaned_Text"] = df_clean["Text"].str.lower()
    df_clean["Cleaned_Text"] = df_clean["Cleaned_Text"].apply(lambda x: re.sub(r'[^\w\s.,!?@/:-]', '', str(x)))

    # Detect Language (Preserving Taglish/mixed-language as stated in 2.2.1)
    filipino_markers = r"\b(ng|mga|ang|sa|na|ko|mo|yung|ikaw|kita|tayo|kayo|nito|naka|lang|pa|ba|ako|sakin|sayo|namin|natin|niyo|kanila|amin|atin|inyo|kanya|siya|daw|raw|pala|naman|din|rin|po|opo|oho|eh|ano|bakit|paano|saan|kailan|sino|alin|magkano|ilan|gaano|kumusta|salamat|sorry|paalam|ngayon|agad|swerte|panalo|nagwagi|libre|pera|sweldo|utang)\b"
    df_clean["Language"] = np.where(
        df_clean["Cleaned_Text"].str.contains(filipino_markers, case=False, regex=True, na=False),
        "Taglish",
        "English"
    )

    # ---------------------------------------------------------
    # SECTION 2.2.2: Scam Feature Annotation
    # ---------------------------------------------------------
    # 1. Urgency language (English and Filipino)
    urgency_keywords = r"\b(ngayon|today|asap|act now|limited|24\s*hours|24\s*hrs|expire|soon|immediately|agad|hurry|last chance|now|urgent|emergency|critical|deadline|tonight|this week|agahan|madali|mabilis|kailangan na|oras|limitado|couldn't reach you|suspended|deactivated|restricted)\b"
    df_clean["has_urgency"] = np.where(df_clean["Cleaned_Text"].str.contains(urgency_keywords, regex=True, na=False), 1, 0)

    # 2. Suspicious scam keywords
    sus_keywords = r"\b(win|panalo|nagwagi|otp|password|block|alert|warning|verify|confirm|click|swerte|bonus|lucky|claim|update|deal|package|prize|nanalo|premyo|gantimpala|babala|kumpirmahin|i-click|link|scam|fraud|phishing|hack|parcel|delivery|j&t|shopee|lazada|spin|jackpot|bingo|casino|sabong|vip)\b"
    df_clean["has_sus_keyword"] = np.where(df_clean["Cleaned_Text"].str.contains(sus_keywords, regex=True, na=False), 1, 0)

    # 3. Financial lure terms
    fin_keywords = r"\b(peso|php|₱|\$|cash|loan|utang|bank|gcash|paymaya|maya|prize|free|salary|sweldo|pera|money|reward|discount|interest|credit|debt|payment|transaction|deposit|withdraw|investment|profit|earn|kita|pautang|pahiram|gantimpala|libreng pera|cash prize|komisyon|commission|\d+[kKmM]\b)\b"
    df_clean["has_financial_lure"] = np.where(df_clean["Cleaned_Text"].str.contains(fin_keywords, regex=True, na=False), 1, 0)

    # 4. Suspicious URL patterns and unusual phone number formats
    url_pattern = r"(http|www|\.com|\.ph|\.link|\.click|\.bond|bit\.ly|tinyurl|goo\.gl|ow\.ly|t\.me|wa\.me|viber)|(\b09\d{9}\b|\+639\d{9}\b)"
    df_clean["has_sus_url_num"] = np.where(df_clean["Cleaned_Text"].str.contains(url_pattern, regex=True, na=False), 1, 0)


    # ---------------------------------------------------------
    # SECTION 2.2.3: Label Encoding
    # ---------------------------------------------------------
    if dataset_type == 'scam_only':
        df_clean["Label"] = 1
    elif dataset_type == 'ham_only':
        df_clean["Label"] = 0
    elif dataset_type == 'mixed':
        # Assuming the original label uses 'spam' or 'ham'
        df_clean["Label"] = np.where(df_clean[label_col].astype(str).str.lower() == 'spam', 1, 0)
        df_clean.drop(columns=[label_col], inplace=True)

    # Cleanup: We drop the "Cleaned_Text" column to keep the dataset tidy. 
    # Your BERT model will still process the original 'Text' column during training.
    df_clean.drop(columns=["Cleaned_Text"], inplace=True)

    # Save to file
    df_clean.to_csv(output_csv, index=False, encoding="utf-8")
    
    print(f"Success! Processed {len(df_clean)} rows.")
    print(f"Saved to: '{output_csv}'\n")
    return df_clean

# ==========================================
# HOW TO USE THE SCRIPT (EXAMPLES)
# ==========================================
if __name__ == "__main__":
    
    # 1. Processing your teammate's pure Scam dataset
    # Change 'text' to whatever the exact column name is in the raw CSV
    try:
        preprocess_and_annotate(
            input_csv="data/SPAM_SMS.csv", 
            output_csv="CLEANED_SPAM_SMS.csv", 
            text_col="text", 
            dataset_type="scam_only"
        )
    except Exception as e:
        print(f"Skipping teammate dataset: {e}")

    # 2. Example for processing the UCI dataset (Mixed)
    # UCI uses 'v1' for label and 'v2' for text
    # try:
    #     preprocess_and_annotate(
    #         input_csv="uci_raw.csv", 
    #         output_csv="cleaned_uci.csv", 
    #         text_col="v2", 
    #         dataset_type="mixed",
    #         label_col="v1"
    #     )
    # except Exception as e:
    #     pass