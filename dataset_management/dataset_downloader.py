# --- Setup: Imports ---
import os
import pandas as pd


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


# --- Download the English Word Frequency Distribution Dataset ---
def download_frequencies_dataset():

    url = "https://norvig.com/ngrams/count_1w.txt"
    local_path = "dataset/words_freq.csv"

    # Makes sure directory for the dataset exists and if not creates one
    os.makedirs(os.path.dirname(local_path), exist_ok=True)

    if not os.path.exists(local_path):
        print(f"\nDownloading dataset from:\n {url}\nSaving to: {local_path}")
        df = pd.read_csv(
            url,
            sep="\t",          # words and counts are separated by tabs
            names=["word", "count"],
            header=None,
            engine="python"
        ) 
        df["count"] = df["count"].astype("int64")
        
        # Save locally for faster reuse
        save_csv(df,local_path)
        print("\nDownload Complete")
    else:
        print("\nLoading dataset from local file...")
        df = pd.read_csv(local_path)
    return df


                                # --- Download the English Word CEFR Dataset ---
def download_CEFR_dataset():
    url = "https://raw.githubusercontent.com/openlanguageprofiles/olp-en-cefrj/master/cefrj-vocabulary-profile-1.5.csv"
    url2 = "https://raw.githubusercontent.com/openlanguageprofiles/olp-en-cefrj/master/octanove-vocabulary-profile-c1c2-1.0.csv"
    local_path = "dataset/words_cefr.csv"

    # Makes sure directory for the dataset exists and if not creates one
    os.makedirs(os.path.dirname(local_path), exist_ok=True)

    if not os.path.exists(local_path):
        print(f"\nDownloading datasets from:\n {url}\n  {url2}\nSaving to: {local_path}")
        df1 = pd.read_csv(url, engine="python") 
        df2 = pd.read_csv(url2, engine="python")
        df = pd.concat([df1, df2], ignore_index=True)
        # Save locally for faster reuse
        save_csv(df,local_path)
        print("\nDownload Complete")
    else:
        print("Loading dataset from local file...")
        df = pd.read_csv(local_path)
    return df

# --- Download the MRC Psycholinguistic Database Dataset ---
def download_MRC_dataset():

    url = "hf://datasets/StephanAkkerman/MRC-psycholinguistic-database/mrc_psycholinguistic_database.csv"
    local_path = "dataset/mrc_psycholinguistic_database.csv"

    # Makes sure directory for the dataset exists and if not creates one
    os.makedirs(os.path.dirname(local_path), exist_ok=True)

    if not os.path.exists(local_path):
        print(f"\nDownloading MRC Psycholinguistic Database from:\n {url}\nSaving to: {local_path}")

        try:
            df = pd.read_csv(url)
        except Exception as e:
            print("\nERROR: Could not download using HF URL.", e)
            raise e

        # Save locally for faster reuse
        save_csv(df, local_path)
        print("\nDownload Complete")

    else:
        print("\nLoading MRC database from local file...")
        df = pd.read_csv(local_path)

    return df

# --- Save dataset as a csv file
def save_csv(dataset, local_path):
    dataset.to_csv(local_path, index=False)
    print(f"Dataset saved locally as {local_path}")