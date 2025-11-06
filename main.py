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

# --- Set a random seed for reproducibility ---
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

    """
    df["morpheme_count"] = df["word"].apply(morpheme_count)                         #Number of Morphemes in word
    df["phoneme_count"] = df["word"].apply(phonemes_count).astype("Int64")          #Number of Phonemes in word
    df["lemma_level"] = df["word"].apply(lemma_level).astype("Int64")               #Number of Meanings


    # --- Remove NaN values ---
    df["morpheme_count"] =  df["morpheme_count"].fillna(0)                      
    df["phoneme_count"] = df["phoneme_count"].fillna(0)                         
    df["lemma_level"] = df["lemma_level"].fillna(0)   
    """

    print("\n--- Debugging Feature Columns ---")
    print(df.isnull().sum())
           

    print("Feature Enginnering Complete. Sample:")
    print(df.head(5))
    return df


def cefr_to_difficulty(cefr_level):
    """
    Convert CEFR level to Beginner, Intermediate, Advanced
    """
    if pd.isna(cefr_level):
        return None  # We'll handle fallback later
    cefr_level = cefr_level.upper()
    if cefr_level in ['A1', 'A2']:
        return 'Beginner'
    elif cefr_level in ['B1', 'B2']:
        return 'Intermediate'
    elif cefr_level in ['C1', 'C2']:
        return 'Advanced'
    else:
        return None  # Unknown or not standard level

def label_dataset(df):
    """
    Label the dataset with Beginner, Intermediate, Advanced
    Implement CEFR labelling from https://github.com/openlanguageprofiles/olp-en-cefrj/blob/master/cefrj-vocabulary-profile-1.5.csv

    """
    print("--- Labelling Data ---")

    # Load CEFR wordlist
    cefr_df = pd.read_csv("dataset/cefrj-vocabulary-profile-1.5.csv")
    cefr_df['word'] = cefr_df['headword'].str.lower()

    df = df.merge(cefr_df[['word', 'CEFR']], on='word', how='left')
    df['difficulty'] = df['CEFR'].apply(cefr_to_difficulty)


    # Use original frequency-based difficulty for missing CEFR labels
    freq_labels = pd.qcut(df["log_freq"], 3, labels=["Advanced", "Intermediate", "Beginner"])

    # Fill difficulty_cefr with freq labels where missing
    df['difficulty'] = df['difficulty'].combine_first(freq_labels)
    df.drop(columns=['CEFR'], inplace=True)


    print("Labelling Complete. Sample:")
    print(df.head(10))
    return df


# --- Split Data ---
def split_data(df, test_size):
    
    # Separate features and labels
    X = df.drop(columns=["word", "difficulty"])   # drop non-numeric & target
    y = df["difficulty"].astype("category").cat.codes # Convert categorical labels to numeric: Beginner = 0, Intermediate = 1, Advanced = 2
    
    #print(df.isnull().sum())

    # Split
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=test_size, random_state=random_seed)



    # Scale numeric features
    normalizer = StandardScaler()
    X_train_scaled = normalizer.fit_transform(X_train)
    X_val_scaled = normalizer.transform(X_val)

    # Convert to PyTorch tensors
    X_train_t = torch.tensor(X_train_scaled, dtype=torch.float32)
    X_val_t = torch.tensor(X_val_scaled, dtype=torch.float32)
    y_train_t = torch.tensor(y_train.values, dtype=torch.long)
    y_val_t = torch.tensor(y_val.values, dtype=torch.long)

    print(f"Training features shape: {X_train_t.shape}")
    print(f"Training target shape: {y_train_t.shape}")
    print(f"Validation features shape: {X_val_t.shape}")
    print(f"Validation target shape: {y_val_t.shape}\n")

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


    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.fc3(x)
        return x
    

def calculate_full_loss(model, criterion, X, y):
    """Helper function to calculate loss over an entire dataset."""
    model.eval() # Set model to evaluation mode
    with torch.no_grad(): # Disable gradient calculation
        outputs = model(X) # shape: [N, num_classes]
        loss = criterion(outputs, y) # y shape: [N]
    model.train() # Set model back to train mode
    return loss.item()

def calculate_accuracy(model, X, y):
    model.eval()
    with torch.no_grad():
        outputs = model(X)
        _, predicted = torch.max(outputs, 1)
        correct = (predicted == y).sum().item()
        accuracy = correct / y.size(0)
    model.train() #return to training mode

    return accuracy




def train_with_minibatch(model, criterion, optimizer, X_train, y_train, X_val, y_val, num_iterations, batch_size, check_every):    
    n_samples = X_train.shape[0]
    train_losses, val_losses, train_accs, val_accs, iterations = [], [], [], [], []

    X_train_shuffled = X_train.clone()
    y_train_shuffled = y_train.clone()
    current_idx = 0

    model.train()
    for i in range(num_iterations + 1):
        if current_idx + batch_size > n_samples:
            X_train_np, y_train_np = shuffle(X_train_shuffled.numpy(), y_train_shuffled.numpy(),
                                            random_state=random_seed + i)
            X_train_shuffled = torch.tensor(X_train_np, dtype=torch.float32)
            y_train_shuffled = torch.tensor(y_train_np, dtype=torch.long)
            current_idx = 0

        X_batch = X_train_shuffled[current_idx : current_idx + batch_size]
        y_batch = y_train_shuffled[current_idx : current_idx + batch_size]
        current_idx += batch_size

        optimizer.zero_grad()                       #reset gradients
        output = model(X_batch)                     #forwardpass
        loss = criterion(output,y_batch)            #calculate loss
        loss.backward()                             #backwardpass
        optimizer.step()                            #update weights

        if (i % check_every == 0):
            #calculate full losses
            train_loss = calculate_full_loss(model,criterion,X_train,y_train)
            val_loss = calculate_full_loss(model,criterion,X_val,y_val)

            train_acc = calculate_accuracy(model, X_train, y_train)
            val_acc = calculate_accuracy(model, X_val,y_val)

            train_losses.append(train_loss)
            val_losses.append(val_loss)
            train_accs.append(train_acc)
            val_accs.append(val_acc)
            iterations.append(i)

            print(f"Iteration {i}: Training Loss = {train_loss}, Validation Loss = {val_loss} ")


    return train_losses, val_losses, train_accs, val_accs, iterations, model # Return the final model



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

    
    # --- Split data ---
    print("--- Splitting Data ---")
    X_train, X_val, y_train, y_val = split_data(df, 0.2)

    # --- MiniBatch with Dropout --- 
    # --- Hyperparameters ---
    LEARNING_RATE_MB = 0.01
    NUM_ITERATIONS_MB = 10000
    BATCH_SIZE = 16
    CHECK_EVERY_MB = 500

    # --- Model Initialization ---

    print(" --- Debugging ---")
    print("Any NaNs in X_train?", torch.isnan(X_train).any().item())
    print("Any NaNs in X_val?", torch.isnan(X_val).any().item())
    print("Any Infs in X_train?", torch.isinf(X_train).any().item())
    print("Any Infs in X_val?", torch.isinf(X_val).any().item())


    model_mb = SimpleFF(input_size=4,hidden1_size=16,hidden2_size=8,output_size=3)
    criterion_mb = nn.CrossEntropyLoss()
    optimizer_mb = torch.optim.SGD(model_mb.parameters(),lr=LEARNING_RATE_MB)

    # --- Run Minibatch Training ---
    print(" --- Training Mini Batch Model ---")
    train_losses_mb, val_losses_mb, train_accs_mb, val_accs_mb, iterations_mb, model_mb = train_with_minibatch(model_mb,criterion_mb,optimizer_mb,X_train,y_train,X_val,y_val,NUM_ITERATIONS_MB,BATCH_SIZE,CHECK_EVERY_MB)


    # --- Plotting ---
    print("\n --- Plotting Minibatch model results ---")
    print(f"Hyperparameters:\t Learning Rate = {LEARNING_RATE_MB}\t Batch Size = {BATCH_SIZE}")
    print(f"Final Training Loss = {train_losses_mb[-1]}")
    print(f"Final Validation Loss = {val_losses_mb[-1]}")
    print(f"Final Training Accuracy = {train_accs_mb[-1]*100}%")
    print(f"Final Validation Accuracy = {val_accs_mb[-1]*100}%")

    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Plot accuracies/validations vs dropouts
    # CODE HERE: inject points in plots

    axes[0].set_title('Minibatch Train and Validation Loss Comparison', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Iterations')
    axes[0].set_ylabel('Loss (CrossEntropyLoss)')
    axes[0].plot(iterations_mb, train_losses_mb, label='Minibatch - Train Loss', linestyle=':', color='blue', marker='o')
    axes[0].plot(iterations_mb, val_losses_mb, label='Minibatch - Validation Loss', linestyle='-', color='green', marker='x')

    axes[0].legend()
    axes[0].grid(True, alpha=0.3)


    # CODE HERE: inject points in plots

    axes[1].set_title('Minibatch Train and Validation Accuracy Comparison', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Iterations')
    axes[1].set_ylabel('Accuracy (CrossEntropyLoss)')
    axes[1].plot(iterations_mb, train_accs_mb, label='Minibatch - Train Loss', linestyle=':', color='blue', marker='o')
    axes[1].plot(iterations_mb, val_accs_mb, label='Minibatch - Validation Loss', linestyle='-', color='green', marker='x')

    axes[1].legend()
    axes[1].grid(True, alpha=0.3)


    plt.tight_layout()
    plt.show()



if __name__ == "__main__":
    main()


