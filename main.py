# --- Imports ---
import pandas as pd
import os

# --- Load the dataset ---
def load_dataset():
    """
    Download and load the unigram frequency dataset
    If already saved locally, load from file instead.
    """
    url = "https://norvig.com/ngrams/count_1w.txt"
    local_path = "dataset/word_freq.csv"

    if not os.path.exists(local_path):
        print("Downloading dataset...")
        df = pd.read_csv(
            url,
            sep="\t",          # words and counts are separated by tabs
            names=["word", "count"],
            header=None,
            engine="python"
        )
        # Save locally for faster reuse
        df.to_csv(local_path, index=False)
        print(f"Dataset saved locally as {local_path}")
    else:
        print("Loading dataset from local file...")
        df = pd.read_csv(local_path)

    return df


# --- Inspect the dataset ---
def inspect_dataset(df):
    """
    Print key information about the dataset for analysis.
    """
    print("\n--- Dataset Overview ---")
    print(df.head(10))
    print(f"\nTotal words in dataset: {len(df)}")
    print("\nDataset info:")
    print(df.info())


# --- Preprocessing  ---
def preprocess_dataset(df):
   
    print("\n--- Preprocessing Dataset ---")
    # Keep only top 10,000 most frequent words
    df = df.nlargest(10000, "count")

    # lowercase normalization 
    df["word"] = df["word"].str.lower()

    print("Preprocessing complete. Sample:")
    print(df.head(5))
    return df


# --- Main Execution ---
def main():
    df = load_dataset()
    inspect_dataset(df)
    df = preprocess_dataset(df)

    # model training or analysis code will go here later
    print("\nNext steps: Add your model training or evaluation here!")


if __name__ == "__main__":
    main()
