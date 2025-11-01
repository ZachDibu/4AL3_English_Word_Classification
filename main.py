# --- Imports ---
import pandas as pd
import os
import numpy as np
from textstat import textstat #https://pypi.org/project/textstat/
from morphemes import Morphemes #https://pypi.org/project/morphemes/
import nltk
from nltk.corpus import cmudict
import spacy
from functools import lru_cache

nlp = spacy.load("en_core_web_sm")
nltk.download('cmudict')
d = cmudict.dict()
os.makedirs("./data/morphemes", exist_ok=True)
m = Morphemes("./data/morphemes")

def phonemes_count(word):
    try:
        return len(d[word][0])
    except:
        return None


@lru_cache(maxsize=100000)   # caches up to 100k words
def morpheme_count(word):
    try:
        result = m.parse(word)
        return result.get("morpheme_count", None)  
    except:
        return None
 
def get_lemma(word):
    try:
        return nlp(word)[0].lemma_.lower()
    except:
        return word
    
def lemma_level(word):

    lemma = get_lemma(word)
    word_morphs = morpheme_count(word)
    lemma_morphs = morpheme_count(lemma)

    if word_morphs is None or lemma_morphs is None:
        return 0 if word == lemma else 1

    level = word_morphs - lemma_morphs
    if (level == 0 and word != lemma):
        level = 1 

    return max(0, level)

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
    print(os.getcwd())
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
    df["morpheme_count"] = df["word"].apply(morpheme_count)        #Number of Morphemes in word
    df["phoneme_count"] = df["word"].apply(phonemes_count).astype("Int64")         #Number of Phonemes in word
    df["lemma_level"] = df["word"].apply(lemma_level).astype("Int64")        # Number of Meanings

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
    print(os.getcwd())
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


if __name__ == "__main__":
    main()
