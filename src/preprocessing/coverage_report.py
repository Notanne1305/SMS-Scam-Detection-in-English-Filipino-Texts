import sys
import os
import glob
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PREPROCESSED_DIR = os.path.join("data", "preprocessed")

# Target for each scam identifier category (per your adviser's clarified requirement).
# Applied within the Scam class only.
TARGET_PER_IDENTIFIER = 10000
IDENTIFIER_COLS = ["has_urgency", "has_sus_keyword", "has_financial_lure", "has_sus_url_num"]


def load_all_preprocessed():
    """Loads master_dataset.csv from the preprocessed data folder."""
    file_path = os.path.join(PREPROCESSED_DIR, "master_dataset.csv")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"master_dataset.csv not found in {PREPROCESSED_DIR}")

    print(f"Loading master dataset: {os.path.basename(file_path)}\n")
    return pd.read_csv(file_path)


def language_label_breakdown(df):
    print("=" * 60)
    print("LANGUAGE x LABEL BREAKDOWN (master_dataset.csv)")
    print("=" * 60)

    english_spam = len(df[(df["Language"] == "English") & (df["Label"] == 1)])
    english_ham = len(df[(df["Language"] == "English") & (df["Label"] == 0)])
    taglish_spam = len(df[(df["Language"] == "Taglish") & (df["Label"] == 1)])
    taglish_ham = len(df[(df["Language"] == "Taglish") & (df["Label"] == 0)])

    print(f"  English Spam: {english_spam}")
    print(f"  English Ham:  {english_ham}")
    print(f"  Taglish Spam: {taglish_spam}")
    print(f"  Taglish Ham:  {taglish_ham}")
    print(f"\n  Total Spam: {english_spam + taglish_spam}")
    print(f"  Total Ham:  {english_ham + taglish_ham}")
    print(f"  Grand total: {len(df)}\n")


def identifier_coverage_report(df, identifier_cols=IDENTIFIER_COLS, target=TARGET_PER_IDENTIFIER):
    print("=" * 60)
    print(f"SCAM IDENTIFIER COVERAGE (target: {target:,} per identifier)")
    print("=" * 60)

    scam_df = df[df["Label"] == 1]

    print(f"{'Identifier':<22} {'English':>10} {'Taglish':>10} {'Combined':>10} {'Remaining':>10}")
    print("-" * 66)

    all_met = True
    for col in identifier_cols:
        eng_count = scam_df[(scam_df["Language"] == "English") & (scam_df[col] == 1)].shape[0]
        tag_count = scam_df[(scam_df["Language"] == "Taglish") & (scam_df[col] == 1)].shape[0]
        combined = eng_count + tag_count
        remaining = max(0, target - combined)
        if remaining > 0:
            all_met = False

        print(f"{col:<22} {eng_count:>10} {tag_count:>10} {combined:>10} {remaining:>10}")

    print()
    if all_met:
        print("✅ All identifier targets met!")
    else:
        print("⚠️  Some identifier targets not yet met — see 'Remaining' column above.")
    print()


if __name__ == "__main__":
    combined_df = load_all_preprocessed()
    language_label_breakdown(combined_df)
    identifier_coverage_report(combined_df)