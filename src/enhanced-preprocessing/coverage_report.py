import sys
import os
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PREPROCESSED_DIR = os.path.join("data", "preprocessed")

TARGET_PER_IDENTIFIER = 10000
IDENTIFIER_COLS = ["has_urgency", "has_sus_keyword", "has_financial_lure", "has_sus_url_num"]


def load_all_preprocessed():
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
    print("=" * 100)
    print(f"SCAM IDENTIFIER COVERAGE (target: {target:,} per identifier — SCAM CLASS ONLY)")
    print("=" * 100)

    # FIX: filter to Scam (Label == 1) BEFORE counting. Ham messages that happen to
    # contain urgency/keyword/etc. wording are a separate, expected phenomenon and
    # must NOT count toward this target — the target is specifically about ensuring
    # the model sees enough of each scam pattern within actual scam messages.
    scam_df = df[df["Label"] == 1]

    header = f"{'Identifier':<22} {'English':>10} {'Taglish':>10} {'Scam Total':>12} {'Remaining':>12} {'Status':>10}"
    print(header)
    print("-" * len(header))

    all_met = True
    for col in identifier_cols:
        eng_count = len(scam_df[(scam_df["Language"] == "English") & (scam_df[col] == 1)])
        tag_count = len(scam_df[(scam_df["Language"] == "Taglish") & (scam_df[col] == 1)])
        combined = eng_count + tag_count
        remaining = max(0, target - combined)
        status = "MET" if remaining == 0 else "short"
        if remaining > 0:
            all_met = False

        print(f"{col:<22} {eng_count:>10,} {tag_count:>10,} {combined:>12,} {remaining:>12,} {status:>10}")

    print("-" * len(header))
    print()
    print(f"Total Scam messages in dataset: {len(scam_df):,}")
    print(f"Total Ham messages in dataset:  {len(df[df['Label']==0]):,}")
    print()
    if all_met:
        print("All identifier targets met!")
    else:
        print("Some identifier targets not yet met — prioritize collection for rows marked 'short' above.")
    print()


    ham_df = df[df["Label"] == 0]
    print("(For reference only — NOT part of the target — incidental identifier presence in Ham:)")
    for col in identifier_cols:
        ham_count = ham_df[col].sum()
        print(f"  {col}: {ham_count:,} Ham messages incidentally contain this pattern")
    print()


if __name__ == "__main__":
    combined_df = load_all_preprocessed()
    language_label_breakdown(combined_df)
    identifier_coverage_report(combined_df)