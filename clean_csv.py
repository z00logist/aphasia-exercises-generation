import pandas as pd
import csv

INPUT_FILE = "data/generated_stories_raw.csv"
OUTPUT_FILE = "data/generated_stories.csv"


def fix_and_clean():
    df = pd.read_csv(INPUT_FILE, header=None, engine="python")
    column_names = ["category", "main_character", "key_object",
                    "complexity_level", "generated_text"]
    fixed_data = []

    for index, row in df.iterrows():
        if index == 0 and row[0] == "category":
            continue
        text_parts = [str(part) for part in row[4:] if pd.notna(part)]
        generated_text = ",".join(text_parts)
        fixed_data.append([row[0], row[1], row[2], row[3], generated_text])

    fixed_df = pd.DataFrame(fixed_data, columns=column_names)
    fixed_df = fixed_df.dropna(subset=["generated_text"]).reset_index(drop=True)
    fixed_df = fixed_df[fixed_df["generated_text"].str.strip().astype(bool)]
    fixed_df = fixed_df.drop_duplicates(
        subset=["category", "main_character", "key_object"]
    ).reset_index(drop=True)
    fixed_df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig",
                    quoting=csv.QUOTE_ALL)
    print(f"Saved {len(fixed_df)} stories to {OUTPUT_FILE}")


if __name__ == "__main__":
    fix_and_clean()
