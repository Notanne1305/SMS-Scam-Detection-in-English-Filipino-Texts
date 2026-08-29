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

    dataset_type:
        "scam_only" -> every row in this file is Scam (1).
        "ham_only"  -> every row in this file is Ham (0).
        "mixed"     -> file contains BOTH classes; label_col must point to the real
                       ground-truth column, and its values are mapped to 1/0.
    """
    print(f"Loading '{input_csv}'...")

    if not os.path.exists(input_csv):
        raise FileNotFoundError(f"Could not find the file at: {input_csv}")

    df = pd.read_csv(input_csv, encoding="utf-8", encoding_errors="replace")

    if text_col not in df.columns:
        raise ValueError(
            f"Column '{text_col}' not found in the dataset. "
            f"Available columns: {list(df.columns)}"
        )

    if dataset_type == "mixed":
        if label_col is None:
            raise ValueError("For mixed datasets, label_col must be provided.")
        if label_col not in df.columns:
            raise ValueError(
                f"Column '{label_col}' not found in the dataset. "
                f"Available columns: {list(df.columns)}"
            )

    df_clean = df[[text_col]].copy()
    if dataset_type == "mixed":
        df_clean[label_col] = df[label_col]

    df_clean.rename(columns={text_col: "Text"}, inplace=True)

    # ---------------------------------------------------------
    # SECTION 2.2.0: Drop Redacted Entries
    # ---------------------------------------------------------
    initial_count = len(df_clean)
    
    # Remove rows where text contains "redacted"
    df_clean = df_clean[~df_clean["Text"].str.lower().str.contains("redacted", na=False)]
    redacted_text_removed = initial_count - len(df_clean)
    
    # Remove rows where label contains "redacted" (if mixed dataset)
    if dataset_type == "mixed" and label_col in df_clean.columns:
        before_label_drop = len(df_clean)
        df_clean = df_clean[~df_clean[label_col].astype(str).str.lower().str.contains("redacted", na=False)]
        redacted_label_removed = before_label_drop - len(df_clean)
    else:
        redacted_label_removed = 0
    
    if redacted_text_removed > 0 or redacted_label_removed > 0:
        print(f"Removed {redacted_text_removed} redacted text entries and {redacted_label_removed} redacted label entries.")

    # ---------------------------------------------------------
    # SECTION 2.2.1: Text Cleaning and Normalization
    # ---------------------------------------------------------
    initial_count = len(df_clean)
    df_clean.drop_duplicates(subset=["Text"], inplace=True)
    print(f"Removed {initial_count - len(df_clean)} duplicate messages.")

    # Lowercasing and cleaning unnecessary control/weird unicode characters while preserving structure
    df_clean["Cleaned_Text"] = df_clean["Text"].str.lower()
    df_clean["Cleaned_Text"] = df_clean["Cleaned_Text"].apply(lambda x: re.sub(r"[^\w\s.,!?@/:-]", " ", str(x)))

    # Detect Language (Preserving Taglish/mixed-language)
    filipino_markers = r"\b(?:ng|mga|ang|sa|na|ko|mo|yung|ikaw|kita|tayo|kayo|nito|naka|lang|pa|ba|ako|sakin|sayo|namin|natin|niyo|kanila|amin|atin|inyo|kanya|siya|daw|raw|pala|naman|din|rin|po|opo|oho|eh|ano|bakit|paano|saan|kailan|sino|alin|magkano|ilan|gaano|kumusta|salamat|sorry|paalam|ngayon|agad|swerte|panalo|nagwagi|libre|pera|sweldo|utang|magparehistro|tumaya)\b"
    df_clean["Language"] = np.where(
        df_clean["Cleaned_Text"].str.contains(filipino_markers, case=False, regex=True, na=False),
        "Taglish",
        "English",
    )

    # ---------------------------------------------------------
    # SECTION 2.2.2: Highly Observant Scam Feature Annotation
    # ---------------------------------------------------------

    # 1. Urgency Language (Expanded for time pressure & delivery notices)
    urgency_keywords = r"\b(?:ngayon|today|asap|act now|limited|24\s*hours|24\s*hrs|expire|soon|immediately|agad|hurry|last chance|now|urgent|emergency|critical|deadline|tonight|this week|agahan|madali|mabilis|kailangan na|oras|limitado|couldn't reach you|suspended|deactivated|restricted|habang|nandito pa|hanggang)\b"
    df_clean["has_urgency"] = np.where(df_clean["Cleaned_Text"].str.contains(urgency_keywords, regex=True, na=False), 1, 0)

    # 2. Suspicious Keywords (Upgraded for Leetspeak: 0->o, @->a, 1->i)
    sus_keywords = r"\b(?:win|panal[o0]|nagwagi|otp|passw[o0]rd|bl[o0]ck|alert|warning|verify|c[o0]nfirm|click|swerte|b[o0]nus|lucky|claim|update|deal|package|pr[i1]ze|nanal[o0]|premy[o0]|gantimpala|babala|kumpirmahin|i-click|link|sc[@a]m|fraud|phishing|hack|parcel|delivery|j&t|shopee|lazada|spin|jackp[o0]t|bing[o0]|casin[o0]|sab[o0]ng|vip|register|mag-register|maglaro|sumali|tumaya|magparehistro|reply)\b"
    df_clean["has_sus_keyword"] = np.where(df_clean["Cleaned_Text"].str.contains(sus_keywords, regex=True, na=False), 1, 0)

    # 3. Financial Lure Terms (Upgraded for Leetspeak and specific amounts)
    fin_keywords = r"(?:\b(?:pes[o0]|php|₱|\$|c[@a]sh|l[o0]an|utang|bank|gcash|paymaya|maya|pr[i1]ze|free|libre|salary|sweld[o0]|pera|m[o0]ney|reward|disc[o0]unt|interest|credit|debt|payment|transacti[o0]n|dep[o0]sit|withdraw|investment|pr[o0]fit|earn|kita|pautang|pahiram|gantimpala|libreng pera|c[@a]sh pr[i1]ze|k[o0]misy[o0]n|c[o0]mmissi[o0]n)\b|\b[pP]\d+|\d+\s*pes[o0]s|\d+[kKmM]\b)"
    df_clean["has_financial_lure"] = np.where(df_clean["Cleaned_Text"].str.contains(fin_keywords, regex=True, na=False), 1, 0)

    # 4. Suspicious URL Patterns & Numbers (Handles weird spaces, brackets, and all TLDs)
    url_pattern = r"(?:http|www|[a-zA-Z0-9-]+\.(?:com|ph|link|click|bond|auction|de|me|xyz|top|cc|net|org|info|io)|bit\.ly|tinyurl|goo\.gl|ow\.ly|t\.me|wa\.me|viber|browser|\[.*\]|(?:\b09\d{9}\b|\+639\d{9}\b))"
    df_clean["has_sus_url_num"] = np.where(df_clean["Cleaned_Text"].str.contains(url_pattern, regex=True, na=False), 1, 0)

    # ---------------------------------------------------------
    # SECTION 2.2.3: Label Encoding
    # ---------------------------------------------------------
    if dataset_type == "scam_only":
        df_clean["Label"] = 1
    elif dataset_type == "ham_only":
        df_clean["Label"] = 0
    elif dataset_type == "mixed":
        positive_values = {"spam", "scam", "1", "yes", "true", "fraud", "malicious"}
        raw_labels = df_clean[label_col].astype(str).str.strip().str.lower()
        df_clean["Label"] = np.where(raw_labels.isin(positive_values), 1, 0)
        
        # Verify unknown labels map cleanly to Ham
        known_values = positive_values | {"ham", "0", "no", "false", "legit", "legitimate", "notifs", "otp", "ads", "gov"}
        unrecognized = raw_labels[~raw_labels.isin(known_values)].unique()
        if len(unrecognized) > 0:
            print(f"WARNING: Unrecognized label values found in '{label_col}': {list(unrecognized)}")
            print("         These were mapped to Ham (0) by default — verify this is correct.")

        df_clean.drop(columns=[label_col], inplace=True)
    else:
        raise ValueError(f"Unknown dataset_type: '{dataset_type}'. Must be 'scam_only', 'ham_only', or 'mixed'.")

    # Cleanup temporary working columns
    df_clean.drop(columns=["Cleaned_Text"], inplace=True)

    # ---------------------------------------------------------
    # SANITY CHECK
    # ---------------------------------------------------------
    print("\n--- Sanity Check ---")
    print("Label distribution:")
    print(df_clean["Label"].value_counts().rename({1: "Scam (1)", 0: "Ham (0)"}))
    print("\nLanguage distribution:")
    print(df_clean["Language"].value_counts())

    print("\nLanguage x Label breakdown:")
    english_spam = len(df_clean[(df_clean["Language"] == "English") & (df_clean["Label"] == 1)])
    english_ham = len(df_clean[(df_clean["Language"] == "English") & (df_clean["Label"] == 0)])
    taglish_spam = len(df_clean[(df_clean["Language"] == "Taglish") & (df_clean["Label"] == 1)])
    taglish_ham = len(df_clean[(df_clean["Language"] == "Taglish") & (df_clean["Label"] == 0)])
    print(f"  English Spam: {english_spam}")
    print(f"  English Ham: {english_ham}")
    print(f"  Taglish Spam: {taglish_spam}")
    print(f"  Taglish Ham: {taglish_ham}")

    print("\nScam feature coverage (count of rows flagged, out of total rows):")
    for col in ["has_urgency", "has_sus_keyword", "has_financial_lure", "has_sus_url_num"]:
        flagged = df_clean[col].sum()
        print(f"  {col}: {flagged} / {len(df_clean)} ({flagged / len(df_clean):.1%})")
    print("---------------------\n")

    # Save to preprocessed folder
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    tmp_output = output_csv + ".tmp"
    try:
        df_clean.to_csv(tmp_output, index=False, encoding="utf-8")
        os.replace(tmp_output, output_csv)
    except PermissionError as exc:
        if os.path.exists(tmp_output):
            os.remove(tmp_output)
        raise PermissionError(f"Could not write to '{output_csv}'. Close any program using this file and try again.") from exc

    print(f"Success! Processed and annotated {len(df_clean)} rows.")
    print(f"Saved to: '{output_csv}'\n")
    return df_clean

# ==========================================
# EXECUTION (MULTI-BATCH PROCESSING)
# ==========================================
if __name__ == "__main__":

    # --- BATCH 1 [17] ---
    input_batch1 = os.path.join(RAW_DIR, "SMSSpamCollection[1].csv")
    output_batch1 = os.path.join(PREPROCESSED_DIR, "CLEANED_SMSSpamCollection.csv")

    print("\n--- Processing Batch 1 ---")
    try:
        preprocess_and_annotate(
            input_csv=input_batch1,
            output_csv=output_batch1,
            text_col="message",   
            dataset_type="mixed",
            label_col="label",    
        )
    except Exception as e:
        print(f"Failed to process Batch 1: {e}")

# --- BATCH 2 [18] ---
    input_batch2 = os.path.join(RAW_DIR, "tagalog-sms[2].xlsx")
    output_batch2 = os.path.join(PREPROCESSED_DIR, "CLEANED_tagalog_sms.csv")

    print("\n=== Processing Batch 2 ===")
    try:
        # Handle Excel extraction first
        temp_csv = os.path.join(RAW_DIR, "temp_tagalog.csv")
        df_excel = pd.read_excel(input_batch2)
        df_excel.to_csv(temp_csv, index=False, encoding="utf-8")

        preprocess_and_annotate(
            input_csv=temp_csv,
            output_csv=output_batch2,
            text_col="text",     
            dataset_type="mixed",
            label_col="category", 
        )
        
        if os.path.exists(temp_csv):
            os.remove(temp_csv)
            
    except Exception as e:
        print(f"Failed to process Batch 2: {e}")

    # --- BATCH 3 [19]---
    input_batch3 = os.path.join(RAW_DIR, "PH Spam + Marketing SMS[3].csv")
    output_batch3 = os.path.join(PREPROCESSED_DIR, "CLEANED PH Spam + Marketing SMS.csv")

    print("\n=== Processing Batch 3 ===")
    try:
        # Try to clean up malformed CSV by reading with engine='python' (more lenient)
        temp_csv3 = os.path.join(RAW_DIR, "temp_batch3_cleaned.csv")
        try:
            df_batch3 = pd.read_csv(input_batch3, engine='python', on_bad_lines='skip', encoding="utf-8", encoding_errors="replace")
            df_batch3.to_csv(temp_csv3, index=False, encoding="utf-8")
            
            preprocess_and_annotate(
                input_csv=temp_csv3,
                output_csv=output_batch3,
                text_col="text",
                dataset_type="mixed",
                label_col="category",
            )
        finally:
            if os.path.exists(temp_csv3):
                os.remove(temp_csv3)
                
    except Exception as e:
        print(f"Failed to process Batch 3: {e}")

    # --- BATCH 4 [20] ---
    input_batch4 = os.path.join(RAW_DIR, "Philippine Spam Scam SMS[4].csv")
    output_batch4 = os.path.join(PREPROCESSED_DIR, "CLEANED_Philippine_Spam_Scam_SMS.csv")

    print("\n--- Processing Batch 4 ---")
    try:
        preprocess_and_annotate(
            input_csv=input_batch4,
            output_csv=output_batch4,
            text_col="text",
            dataset_type="scam_only",
        )
    except Exception as e:
        print(f"Failed to process Batch 4: {e}")

    # # ==========================================
    # # TOTAL SUMMARY ACROSS ALL BATCHES
    # # ==========================================
    # print("\n" + "="*60)
    # print("OVERALL TOTALS ACROSS ALL BATCHES")
    # print("="*60)
    
    # try:
    #     # Load all preprocessed files
    #     preprocessed_files = [
    #         os.path.join(PREPROCESSED_DIR, "CLEANED_SMSSpamCollection.csv"),
    #         os.path.join(PREPROCESSED_DIR, "CLEANED_tagalog_sms.csv"),
    #         os.path.join(PREPROCESSED_DIR, "CLEANED PH Spam + Marketing SMS.csv"),
    #         os.path.join(PREPROCESSED_DIR, "CLEANED_Philippine_Spam_Scam_SMS.csv"),
    #     ]
        
    #     dfs = []
    #     for file in preprocessed_files:
    #         if os.path.exists(file):
    #             dfs.append(pd.read_csv(file))
        
    #     if dfs:
    #         df_combined = pd.concat(dfs, ignore_index=True)
            
    #         # Calculate totals
    #         total_rows = len(df_combined)
    #         total_english_spam = len(df_combined[(df_combined["Language"] == "English") & (df_combined["Label"] == 1)])
    #         total_english_ham = len(df_combined[(df_combined["Language"] == "English") & (df_combined["Label"] == 0)])
    #         total_taglish_spam = len(df_combined[(df_combined["Language"] == "Taglish") & (df_combined["Label"] == 1)])
    #         total_taglish_ham = len(df_combined[(df_combined["Language"] == "Taglish") & (df_combined["Label"] == 0)])
            
    #         print(f"\nTotal rows across all batches: {total_rows}")
    #         print(f"\nLanguage x Label breakdown (TOTAL):")
    #         print(f"  English Spam: {total_english_spam}")
    #         print(f"  English Ham: {total_english_ham}")
    #         print(f"  Taglish Spam: {total_taglish_spam}")
    #         print(f"  Taglish Ham: {total_taglish_ham}")
    #         print(f"\nLabel totals:")
    #         print(f"  Total Spam: {total_english_spam + total_taglish_spam}")
    #         print(f"  Total Ham: {total_english_ham + total_taglish_ham}")
    #         print("="*60 + "\n")
    # except Exception as e:
    #     print(f"Could not calculate overall totals: {e}\n")

