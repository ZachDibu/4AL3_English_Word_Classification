# --- Imports ---
import pandas as pd
import os
import numpy as np
from textstat import textstat #https://pypi.org/project/textstat/



def save_csv(dataset, local_path):
    dataset.to_csv(local_path, index=False)
    print(f"Dataset saved locally as {local_path}")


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
        save_csv(df,local_path)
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

    # drop empty sampes
    df = df.dropna(subset=["word", "count"])

    #keep alphabetic word
    df = df[df["word"].str.isalpha()]

    print("Preprocessing complete. Sample:")
    print(df.head(5))
    return df

# --- Add Features ---
def feature_engineering(df):
    """
    Add features to existing dataset
    """
    print("\n--- Adding Features ---")

    df["length"] = df["word"].apply(len)                            #Length of word
    df["syllables"] = df["word"].apply(textstat.syllable_count)     #Number of Syllables in word
    df["log_freq"] = np.log(df["count"]+1)                          #logarithm of word count since they vary by orders of magnitude

    print("Feature Enginnering Complete. Sample:")
    print(df.head(5))
    return df


def label_dataset(df):
    """
    Label the dataset with Beginner, Intermediate, Advanced
    """
    print("--- Labelling Data ---")
    df["difficulty"] = pd.qcut(df["log_freq"], 3, labels=["Advanced", "Intermediate", "Beginner"]) #Temporary Labelling based on Frequency of word

    """
    Implement CEFR labelling later
    """
    print("Labelling Complete. Sample:")
    print(df.head(5))
    return df


# --- Main Execution ---
def main():
    #Preprocess Data if it hasn't been done before
    if not os.path.exists("dataset/preprocessed.csv"):
        df = load_dataset()
        inspect_dataset(df)
        df = preprocess_dataset(df)
        df = feature_engineering(df)
        df = label_dataset(df)
        save_csv(df,"dataset/preprocessed.csv")
    else:
        #if it has, load the existing file
        print("Loading dataset from local file...")
        df = pd.read_csv("dataset/preprocessed.csv")
        print("Loading Complete. Sample:")
        print(df.head(5))


    # model training or analysis code will go here later
    


if __name__ == "__main__":
    main()
