# --- Imports and Setup ---
import sys
if not sys.version.startswith("3.12"):
    raise RuntimeError("This notebook requires Python 3.12")

#pip install numpy pandas matplotlib seaborn scikit-learn torch psutil textstat morphemes spacy

# Hardware and user spercifications

import platform
import psutil
import getpass

# --- Setup: Imports ---
import os, seaborn, sklearn, random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# PyTorch imports
import torch
import torch.nn as nn
import torch.optim as optim

# Scikit-learn imports
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score, precision_score
from sklearn.utils import shuffle

# Feature Engineering
from textstat import textstat #https://pypi.org/project/textstat/
from morphemes import Morphemes #https://pypi.org/project/morphemes/
import nltk
from nltk.corpus import cmudict
import spacy
from functools import lru_cache

def print_system_info():
    print("="*60)
    print("SYSTEM INFORMATION")
    print("="*60)

    # OS and hardware
    print(f"Operating System : {platform.system()} {platform.release()}")
    print(f"Processor        : {platform.processor()}")
    print(f"CPU Cores        : {psutil.cpu_count(logical=True)}")
    print(f"RAM              : {round(psutil.virtual_memory().total / (1024**3), 2)} GB")

    # User
    print(f"PC Username      : {getpass.getuser()}")

    # Python and environment
    print(f"Python Version   : {platform.python_version()}")
    print(f"Working Dir      : {os.getcwd()}")

    # GPU (if PyTorch is installed)
    if torch.cuda.is_available():
        print(f"GPU Device       : {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version     : {torch.version.cuda}")
    else:
        print("GPU Device       : None (CPU mode)")

    print("="*60)
    print()

print_system_info()

# Set a random seed for reproducibility
random_seed = 42
torch.manual_seed(random_seed)
np.random.seed(random_seed)
random.seed(random_seed)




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

    df["length"] = df["word"].apply(len)                                            #Length of word
    df["syllables"] = df["word"].apply(textstat.syllable_count)                     #Number of Syllables in word
    df["log_freq"] = np.log(df["count"]+1)                                          #logarithm of word count since they vary by orders of magnitude
    df["morpheme_count"] = df["word"].apply(morpheme_count)                         #Number of Morphemes in word
    df["phoneme_count"] = df["word"].apply(phonemes_count).astype("Int64")          #Number of Phonemes in word
    df["lemma_level"] = df["word"].apply(lemma_level).astype("Int64")               #Number of Meanings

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


# --- Split Data ---
def split_data(df, test_size):
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    import torch

    # Separate features and labels
    X = df.drop(columns=["word", "difficulty"])   # drop non-numeric & target
    y = df["difficulty"]

    # Convert categorical labels to numeric (optional: for NN classification)
    y = y.astype("category").cat.codes  # Beginner=0, Intermediate=1, Advanced=2

    # Split
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=test_size, random_state=random_seed)

    # Scale numeric features
    normalizer = StandardScaler()
    X_train_scaled = normalizer.fit_transform(X_train)
    X_val_scaled = normalizer.transform(X_val)

    # Convert to PyTorch tensors
    X_train_t = torch.tensor(X_train_scaled, dtype=torch.float32)
    X_val_t = torch.tensor(X_val_scaled, dtype=torch.float32)
    y_train_t = torch.tensor(y_train.values, dtype=torch.long).view(-1,1)
    y_val_t = torch.tensor(y_val.values, dtype=torch.long).view(-1,1)

    print(f"Training features shape: {X_train_t.shape}")
    print(f"Training target shape: {y_train_t.shape}")
    print(f"Validation features shape: {X_val_t.shape}")
    print(f"Validation target shape: {y_val_t.shape}")

    return X_train_t, X_val_t, y_train_t, y_val_t



# --- Model Definition ---
class SimpleFF(nn.Module):
    def __init__(self, input_size, hidden1_size, hidden2_size, output_size):
        super(SimpleFF, self).__init__()
        #Define Layers
        self.fc1 = nn.Linear(input_size,hidden1_size)
        self.fc2 = nn.Linear(hidden1_size,hidden2_size)
        self.fc3 = nn.Linear(hidden2_size,output_size)

        #Define Functions
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()


    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.fc3(x)
        x = self.sigmoid(x)
        return x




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

    
    #Split data
    print("--- Splitting Data ---")
    X_train, X_val, y_train, y_val = split_data(df, 0.2)

    #Create model





if __name__ == "__main__":
    main()


