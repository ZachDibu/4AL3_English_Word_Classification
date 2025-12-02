# --- Imports and Setup ---
import sys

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
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.utils import shuffle
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

# Feature Engineering
from textstat import textstat #https://pypi.org/project/textstat/
from morphemes import Morphemes #https://pypi.org/project/morphemes/
import nltk
from nltk.corpus import cmudict
import spacy

# For Bert Training
from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments, EarlyStoppingCallback
from datasets import Dataset  # for handling data easily


DIFF_ORDER = ['Beginner', 'Intermediate', 'Advanced']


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






                                        # --- Save dataset as a csv file
def save_csv(dataset, local_path):
    dataset.to_csv(local_path, index=False)
    print(f"Dataset saved locally as {local_path}")


CACHE_PATH = "dataset/morpheme_cache.csv"

# Load cache if exists
if os.path.exists(CACHE_PATH):
    morpheme_cache = pd.read_csv(CACHE_PATH)
    morpheme_cache_dict = dict(zip(morpheme_cache["word"], morpheme_cache["morpheme_count"]))
else:
    morpheme_cache = pd.DataFrame(columns=["word", "morpheme_count"])
    morpheme_cache_dict = {}






                    # --- Functions for Adding phoneme, morpheme, and lemma-level features ---
def phonemes_count(word):
    try:
        return len(d[word][0])
    except:
        return 1


def morpheme_count(word):

    # Check local dict first
    if word in morpheme_cache_dict:
        return morpheme_cache_dict[word]

    # If not cached, parse it
    try:
        result = m.parse(word)
        count = int(result.get("morpheme_count", 1))
    except Exception:
        count = 1

    # Add to cache 
    morpheme_cache_dict[word] = count
    morpheme_cache.loc[len(morpheme_cache)] = [word, count]

    # Periodically save 
    if len(morpheme_cache) % 500 == 0:
        morpheme_cache.drop_duplicates(subset=["word"], inplace=True)
        morpheme_cache.to_csv(CACHE_PATH, index=False)

    return count
 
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






                        # --- Dictionary to convert CEFR to 3 categories of Difficulty ---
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






                                        # --- Load the dataset ---
def preprocess_datasets(df, freq):

    # Splits Rows with words with slashes in between
    df = df.assign(word=df["headword"].str.split(r"\s*/\s*")).explode("word")

    # Makes all words lowercase strings with no spaces
    df["word"] = df["word"].astype(str).str.strip().str.lower()

    # Removes empty and non alphabetic words
    df = df[df["word"].ne("") & df["word"].notna() & df["word"].str.isalpha()]

    df = df[["word", "pos", "CEFR"]] 
    df["difficulty"] = df["CEFR"].apply(cefr_to_difficulty)
    df = df.drop(columns=["CEFR"])

    df = df.drop_duplicates()


    freq['word'] = freq['word'].astype(str).str.strip().str.lower()

    # Makes frequecy dataframe into a dictionary and uses it to create frequency column
    freqdict = dict(zip(freq["word"], freq["count"]))
    df["count"] = df["word"].map(freqdict).astype("Int64")
  
    df = df.dropna(subset=["word", "pos", "count", "difficulty"])

    return df




                                        # --- Add Features ---

def feature_engineering(df):
    
    print("\n--- Adding Features ---")

    print("\nAdding length feature")
    df["length"] = df["word"].apply(len).astype("Int64")  

    print("\nAdding log_freq feature")
    df["log_freq"] = np.log10(df['count'])

    print("\nAdding syllables feature")
    df["syllable_count"] = df["word"].apply(textstat.syllable_count).astype("Int64")   

    print("\nAdding morphemes feature")
    df["morpheme_count"] = df["word"].apply(morpheme_count).astype("Int64") 

    print("\nAdding phonemes feature")
    df["phoneme_count"] = df["word"].apply(phonemes_count).astype("Int64")  

    print("\nAdding lemma_level feature")
    df["lemma_level"] = df["word"].apply(lemma_level).astype("Int64")   

    print("\nAll Features Added")

    return df






                                                    # --- Split Data ---
def separate_data(df):
    # Separate features and labels
    df = pd.get_dummies(df, columns=["pos"], prefix="pos")

    X = df.drop(columns=["word", "difficulty"])   # drop non-numeric & target
    y = df["difficulty"].astype("category").cat.codes # Convert categorical labels to numeric: Beginner = 0, Intermediate = 1, Advanced = 2

    # Don't want the raw count column while training since it varies a lot. However, we may still need it so make new X without count column
    X_no_count = df.drop(columns=["word", "difficulty", "count"])   

    return X, X_no_count, y

def split_data(X, y, test_size=0.1, val_size=0.1, random_state=42 ):
    # remove test set
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
    # Split temp into train+val where val has val_size/(1-test_size) of original
    val_fraction = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=val_fraction, random_state=random_state, stratify=y_temp)
    

    # Scale numeric features
    normalizer = StandardScaler()
    X_train_scaled = normalizer.fit_transform(X_train)
    X_val_scaled = normalizer.transform(X_val)
    X_test_scaled = normalizer.transform(X_test)

    # Convert to PyTorch tensors
    X_train_t = torch.tensor(X_train_scaled, dtype=torch.float32)
    X_val_t = torch.tensor(X_val_scaled, dtype=torch.float32)
    X_test_t = torch.tensor(X_test_scaled, dtype=torch.float32)
    y_train_t = torch.tensor(y_train.values, dtype=torch.long)
    y_val_t = torch.tensor(y_val.values, dtype=torch.long)
    y_test_t = torch.tensor(y_test.values, dtype=torch.long)

    print(f"Training features shape: {X_train_t.shape}")
    print(f"Training target shape: {y_train_t.shape}")
    print(f"Validation features shape: {X_val_t.shape}")
    print(f"Validation target shape: {y_val_t.shape}")
    print(f"Test features shape: {X_test_t.shape}")
    print(f"Test target shape: {y_test_t.shape}")

    return X_train_t, X_val_t, X_test_t, y_train_t, y_val_t, y_test_t







                                            # --- Model Definition ---
class SimpleFF(nn.Module):
    def __init__(self, input_size, hidden1_size, hidden2_size, output_size, DROPOUT_RATE=0.3):
        super(SimpleFF, self).__init__()
        #Define Layers
        self.fc1 = nn.Linear(input_size,hidden1_size)
        self.fc2 = nn.Linear(hidden1_size,hidden2_size)
        self.fc3 = nn.Linear(hidden2_size,output_size)

        #Define Functions
        self.act = nn.GELU()
        self.Dropout = nn.Dropout(p=DROPOUT_RATE)
        self.bn1 = nn.BatchNorm1d(hidden1_size)
        self.bn2 = nn.BatchNorm1d(hidden2_size)


    def forward(self, x):
        x = self.fc1(x)
        x = self.bn1(x)
        x = self.act(x)
        x = self.Dropout(x)

        x = self.fc2(x)
        x = self.bn2(x)
        x = self.act(x)
        x = self.Dropout(x)

        x = self.fc3(x)
        return x
    





                # --- Helper Functions for calculating loss and accuracy during training ---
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






# --- function to train model with minibatch for a number of iterations and recording output every num_iterations/10 of the time ---
def train_with_minibatch(model, criterion, optimizer, X_train, y_train, X_val, y_val, num_epochs, batch_size, patience=10, threshold=1e-3):    
    n_samples = X_train.shape[0]
    train_losses, val_losses, train_accs, val_accs = [], [], [], []

    val_loss_prev = float('inf')
    patience_counter = 0
    best_val_loss = float('inf')
    best_state_dict = None
    end_epoch = 0

    model.train()
    for epoch in range(num_epochs):
        end_epoch = epoch
        # Shuffle indices at start of epoch
        perm = torch.randperm(n_samples)
        X_train_epoch = X_train[perm]
        y_train_epoch = y_train[perm]

        # Minibatch loop
        for i in range(0, n_samples, batch_size):
            X_batch = X_train_epoch[i:i+batch_size]
            y_batch = y_train_epoch[i:i+batch_size]

            optimizer.zero_grad()
            output = model(X_batch)
            loss = criterion(output, y_batch)
            loss.backward()
            optimizer.step()
            
        # End of epoch: evaluate
        train_loss = calculate_full_loss(model, criterion, X_train, y_train)
        val_loss   = calculate_full_loss(model, criterion, X_val, y_val)
        train_acc  = calculate_accuracy(model, X_train, y_train)
        val_acc    = calculate_accuracy(model, X_val, y_val)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        #Update Best model state
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state_dict = model.state_dict().copy()

        if (val_loss_prev - val_loss < threshold): #stopped decreasing significantly
            patience_counter += 1 
            if (patience_counter >= patience):
                break
        else:
            patience_counter = 0 #reset

        val_loss_prev = val_loss
        

        print(f"Epoch {epoch+1}/{num_epochs} — " f"Train Loss: {train_loss:.4f},  Val Loss: {val_loss:.4f}")

    #Load best model state before returning
    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)

    return train_losses, val_losses, train_accs, val_accs, model, end_epoch # Return the final model




                                # --- Functions for making Confusion matrix
def ensure_category_order(df):
    df['difficulty'] = pd.Categorical(df['difficulty'],
                                      categories=DIFF_ORDER,
                                      ordered=True)
    return df

def show_class_distribution(df, title="Overall"):
    counts = df['difficulty'].value_counts().reindex(DIFF_ORDER, fill_value=0)
    pct = (counts / max(1, counts.sum()) * 100).round(2)
    print(f"\n--- Class Distribution ({title}) ---")
    print(counts.to_string())
    print((pct.astype(str) + " %").to_string())

def make_weighted_ce(y_train_t, n_classes=3):
    y_np = y_train_t.numpy()
    classes = np.arange(n_classes)
    weights = compute_class_weight(class_weight='balanced',
                                   classes=classes,
                                   y=y_np).astype(np.float32)
    return nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))

@torch.no_grad()
def eval_on_split(model, X, y):
    model.eval()
    logits = model(X)
    pred = torch.argmax(logits, dim=1).cpu().numpy()
    y_np = y.cpu().numpy()
    acc = accuracy_score(y_np, pred)
    report = classification_report(y_np, pred,
                                   labels=[0,1,2],
                                   target_names=DIFF_ORDER,
                                   digits=3,
                                   zero_division=0)
    cm = confusion_matrix(y_np, pred, labels=[0,1,2])
    return acc, report, cm

def plot_confmat(cm, title='Confusion Matrix (Validation)', out_path=None):
    import itertools
    plt.figure(figsize=(4.8,4.2))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title(title)
    plt.colorbar()
    ticks = np.arange(len(DIFF_ORDER))
    plt.xticks(ticks, DIFF_ORDER, rotation=45, ha='right')
    plt.yticks(ticks, DIFF_ORDER)
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j, i, f"{cm[i, j]}", ha="center",
                 color="white" if cm[i, j] > thresh else "black")
    plt.ylabel('True label'); plt.xlabel('Predicted label')
    plt.tight_layout()
    if out_path:
      os.makedirs(os.path.dirname(out_path), exist_ok=True)
      plt.savefig(out_path, dpi=200, bbox_inches='tight')
      print(f"[Saved] {out_path}")
    plt.show()





                                            # --- Baseline Models ---
# --- Majority Baseline ---
def majority_baseline(X_train, X_val, X_test, y_train, y_val, y_test):
    # Find most frequent label in train set
    values, counts = y_train.unique(return_counts=True)
    majority_label = values[counts.argmax()].item() #most frequent label

    # Predict most frequent labe;
    preds = torch.full_like(y_test, majority_label) #new tensor with same size as y_test but filled with majority label
    
    accuracy = (preds == y_test).float().mean().item()
    print(f"Majority Baseline Test Accuracy = {accuracy*100:.2f}%")
    return accuracy

# --- Frequency Baseline (log_freq feature on 1-layer linear classifier) ---
class SimpleBaseline(nn.Module):
    def __init__(self, num_features ,num_classes):
        super(SimpleBaseline, self).__init__()
        #Define Layers
        self.linear = nn.Linear(num_features,num_classes)

    def forward(self, x):
        return self.linear(x)   # x is shape [batch, 1]


def frequency_baseline(X_train, X_val, X_test, y_train, y_val, y_test):
    # log_freq is column index 2
    X_train_freq = X_train[:, 1].unsqueeze(1)
    X_val_freq = X_val[:, 1].unsqueeze(1)
    X_test_freq = X_test[:, 1].unsqueeze(1)


    LEARNING_RATE_FREQ = 0.005
    NUM_EPOCHS_FREQ = 30
    BATCH_SIZE_FREQ = 64

    epochs = range(0,NUM_EPOCHS_FREQ)

    # --- Define Frequency Baseline Model ---
    model_freq = SimpleBaseline(1,3)
    criterion_freq = make_weighted_ce(y_train, n_classes=3)  # weighted CE for imbalance
    optimizer_freq = torch.optim.SGD(model_freq.parameters(), lr=LEARNING_RATE_FREQ)

    # --- Train Frequency Baseline Mode
    print(" --- Training Frequency Baseline Model ---")
    train_losses_freq, val_losses_freq, train_accs_freq, val_accs_freq, model_freq, end_epoch = train_with_minibatch(
        model_freq, criterion_freq, optimizer_freq,
        X_train_freq, y_train, X_val_freq, y_val,
        NUM_EPOCHS_FREQ, BATCH_SIZE_FREQ
    )

    # --- Calculate Loss and Accuracy on Test Set ---
    test_loss = calculate_full_loss(model_freq,criterion_freq, X_test_freq, y_test)
    test_acc = calculate_accuracy(model_freq, X_test_freq, y_test)

    # --- Display Frequency Baseline Results ---
    print("\n --- Plotting Frequency Baseline model results ---")
    print(f"Hyperparameters:\t Learning Rate = {LEARNING_RATE_FREQ}\t Batch Size = {BATCH_SIZE_FREQ}\t # Epochs = {NUM_EPOCHS_FREQ}")
    print(f"Training Loss = {train_losses_freq[-1]:.4f} | Acc = {train_accs_freq[-1]*100:.2f}%")
    print(f"Validation Loss = {val_losses_freq[-1]:.4f} | Acc = {val_accs_freq[-1]*100:.2f}%")
    print(f"Test Loss = {test_loss:.4f} | Acc = {test_acc*100:.2f}%\n\n\n")

    return test_loss, test_acc

    
# --- Logistic Regression Baseline (All features on 1-layer linear classifier) ---
def logistic_regression_baseline(X_train, X_val, X_test, y_train, y_val, y_test):
    LEARNING_RATE_LR = 0.01
    NUM_EPOCHS_LR = 100
    BATCH_SIZE_LR = 64

    epochs = range(0,NUM_EPOCHS_LR)

    # --- Define Logistic Regression Baseline Model ---
    model_lr = SimpleBaseline(X_train.shape[1],3)
    criterion_lr = make_weighted_ce(y_train, n_classes=3)  # weighted CE for imbalance
    optimizer_lr = torch.optim.SGD(model_lr.parameters(), lr=LEARNING_RATE_LR)

    # --- Train Logistic Regression Baseline Mode
    print(" --- Training Frequency Baseline Model ---")
    train_losses_lr, val_losses_lr, train_accs_lr, val_accs_lr, model_lr, end_epoch = train_with_minibatch(
        model_lr, criterion_lr, optimizer_lr,
        X_train, y_train, X_val, y_val,
        NUM_EPOCHS_LR, BATCH_SIZE_LR
    )

    # --- Calculate Loss and Accuracy on Test Set ---
    test_loss = calculate_full_loss(model_lr,criterion_lr, X_test, y_test)
    test_acc = calculate_accuracy(model_lr, X_test, y_test)

    # --- Display Logistic Regression Baseline Results ---
    print("\n --- Plotting Frequency Baseline model results ---")
    print(f"Hyperparameters:\t Learning Rate = {LEARNING_RATE_LR}\t Batch Size = {BATCH_SIZE_LR}\t # Epochs = {NUM_EPOCHS_LR}")
    print(f"Training Loss = {train_losses_lr[-1]:.4f} | Acc = {train_accs_lr[-1]*100:.2f}%")
    print(f"Validation Loss = {val_losses_lr[-1]:.4f} | Acc = {val_accs_lr[-1]*100:.2f}%")
    print(f"Test Loss = {test_loss:.4f} | Acc = {test_acc*100:.2f}%\n\n\n")

    return test_loss, test_acc







                                # --- Run the Simple Feed Forward Model ---
def feedForwardModel(X_train, X_val, X_test, y_train, y_val, y_test, LEARNING_RATE = 0.01, NUM_EPOCHS = 150, BATCH_SIZE = 64,
                     HIDDEN1_SIZE=16,HIDDEN2_SIZE=8, WEIGHT_DECAY=1e-5, DROPOUT_RATE=0.3):

    # --- Define Mini-Batch Model ---
    model_mb = SimpleFF(input_size=X_train.shape[1], hidden1_size=HIDDEN1_SIZE, hidden2_size=HIDDEN2_SIZE, output_size=3, DROPOUT_RATE=DROPOUT_RATE)
    criterion_mb = make_weighted_ce(y_train, n_classes=3)  # weighted CE for imbalance
    #optimizer_mb = torch.optim.SGD(model_mb.parameters(), lr=LEARNING_RATE)
    optimizer_mb = torch.optim.Adam(model_mb.parameters(), lr=LEARNING_RATE,weight_decay=WEIGHT_DECAY)

    # --- Train Mini-Batch Model
    print(" --- Training Mini Batch Model ---")
    train_losses_mb, val_losses_mb, train_accs_mb, val_accs_mb, model_mb, end_epoch = train_with_minibatch(
        model_mb, criterion_mb, optimizer_mb,
        X_train, y_train, X_val, y_val,
        NUM_EPOCHS, BATCH_SIZE
    )

    epochs = range(0,end_epoch+1)


    # --- Calculate Loss and Accuracy on Test Set ---
    test_loss = calculate_full_loss(model_mb,criterion_mb, X_test, y_test)
    test_acc = calculate_accuracy(model_mb, X_test, y_test)


    # --- Display Mini-Batch Results ---
    print("\n --- Plotting Minibatch model results ---")
    print(f"Hyperparameters:\t Learning Rate = {LEARNING_RATE}\t Batch Size = {BATCH_SIZE}\t # Epochs = {NUM_EPOCHS} HIDDEN1_SIZE = {HIDDEN1_SIZE}\t HIDDEN2_SIZE = {HIDDEN2_SIZE}\t DROPOUT_RATE = {DROPOUT_RATE}\t WEIGHT_DECAY = {WEIGHT_DECAY} ")
    print(f"Training Loss = {train_losses_mb[-1]:.4f} | Acc = {train_accs_mb[-1]*100:.2f}%")
    print(f"Validation Loss = {val_losses_mb[-1]:.4f} | Acc = {val_accs_mb[-1]*100:.2f}%")
    print(f"Test Loss = {test_loss:.4f} | Acc = {test_acc*100:.2f}%")

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    axes[0].set_title('Minibatch Train and Validation Loss', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Iterations')
    axes[0].set_ylabel('Loss (CrossEntropyLoss)')
    axes[0].plot(epochs, train_losses_mb, label='Train Loss', linestyle=':', color='blue', marker='o')
    axes[0].plot(epochs, val_losses_mb, label='Validation Loss', linestyle='-', color='green', marker='x')
    axes[0].legend(); axes[0].grid(True, alpha=0.3)

    axes[1].set_title('Minibatch Train and Validation Accuracy', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Iterations')
    axes[1].set_ylabel('Accuracy')
    axes[1].plot(epochs, train_accs_mb, label='Train Acc', linestyle=':', color='blue', marker='o')
    axes[1].plot(epochs, val_accs_mb, label='Validation Acc', linestyle='-', color='green', marker='x')
    axes[1].legend(); axes[1].grid(True, alpha=0.3)

    os.makedirs("experiments", exist_ok=True)
    plt.tight_layout()
    plt.savefig("experiments/learning_curves.png", dpi=200, bbox_inches='tight')
    print("[Saved] experiments/learning_curves.png")
    plt.show()

    # Validation evaluation (report + confusion matrix)
    val_acc, val_report, val_cm = eval_on_split(model_mb, X_val, y_val)
    print("\n[Validation Accuracy]:", round(val_acc*100, 2), "%")
    print("\n[Validation Classification Report]\n", val_report)

    with open("experiments/val_classification_report.txt", "w", encoding="utf-8") as f:
        f.write(val_report)
    np.savetxt("experiments/val_confusion_matrix.csv", val_cm, fmt='%d', delimiter=',')
    print("[Saved] experiments/val_classification_report.txt")
    print("[Saved] experiments/val_confusion_matrix.csv")

    plot_confmat(val_cm, title='Confusion Matrix (Validation)', out_path="experiments/val_confmat.png")

    return test_loss, test_acc





                                                # --- Bert Code ---
def bert_prep(df):
    labels = df['difficulty'].astype("category").cat.codes
    texts = df['word'].astype(str).tolist()

    # Create HuggingFace Dataset object
    dataset = Dataset.from_dict({"text": texts, "label": labels})

    # Split dataset into train, val, test
    dataset = dataset.train_test_split(test_size=0.2, seed=42)
    train_dataset = dataset['train']
    test_val_dataset = dataset['test'].train_test_split(test_size=0.5, seed=42)
    val_dataset = test_val_dataset['train']
    test_dataset = test_val_dataset['test']

    # Create bert tokenizer
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

    # Tokenize samples
    def tokenize_function(examples):
        return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=32)

    train_dataset = train_dataset.map(tokenize_function, batched=True)
    val_dataset = val_dataset.map(tokenize_function, batched=True)
    test_dataset = test_dataset.map(tokenize_function, batched=True)

    #Set as Tensors
    train_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'label'])
    val_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'label'])
    test_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'label'])



    return train_dataset, val_dataset, test_dataset, tokenizer







                                                # --- Main Execution ---
def main():
    # --- Preprocessing, Labelling, and Loading Dataset ---
    print(os.getcwd())
    if not os.path.exists("dataset/preprocessed.csv"):
        freq = download_frequencies_dataset()
        cefr = download_CEFR_dataset()
        df = preprocess_datasets(cefr, freq)
        df = feature_engineering(df)
        inspect_dataset(df)
        df = ensure_category_order(df)
        show_class_distribution(df, "After labelling")
        save_csv(df, "dataset/preprocessed.csv")
    else:
        print("Loading dataset from local file...")
        df = pd.read_csv("dataset/preprocessed.csv")
        df = ensure_category_order(df)
        print("Loading Complete. Sample:")
        print(df.head(5))
        show_class_distribution(df, "Loaded cache")

    """
    # Separate Features and labels
    X, X_no_count, y = separate_data(df)
    
    # Split Data into Train, Validation and Test Sets
    print("--- Splitting Data ---")
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X_no_count, y, 0.1, 0.1, random_seed)


    
    
    test_acc_majority = majority_baseline(X_train, X_val, X_test, y_train, y_val, y_test) #Run majority Baseline
    test_loss_freq, test_acc_freq = frequency_baseline(X_train, X_val, X_test, y_train, y_val, y_test) #Run frequency Baseline
    test_loss_lr, test_acc_lr = logistic_regression_baseline(X_train, X_val, X_test, y_train, y_val, y_test) #Run Logistic Regression Baseline
    
    # Hyperparameters for Main Model
    LEARNING_RATE = 0.001
    NUM_EPOCHS = 150
    BATCH_SIZE = 64
    HIDDEN1_SIZE= 128
    HIDDEN2_SIZE= 64
    WEIGHT_DECAY = 1e-4
    DROPOUT_RATE = 0.4


    test_loss_mb, test_acc_mb = feedForwardModel(X_train, X_val, X_test, y_train, y_val, y_test, LEARNING_RATE, NUM_EPOCHS, BATCH_SIZE, 
                                                 HIDDEN1_SIZE, HIDDEN2_SIZE,WEIGHT_DECAY, DROPOUT_RATE)

    
    print(f"\nMini Batch Model Accuracy = {test_acc_mb*100:.4f}%")
    print(f"Majority Baseline Model Accuracy = {test_acc_majority*100:.4f}%")
    print(f"Frequency Baseline Model Accuracy = {test_acc_freq*100:.4f}%")
    print(f"Logistic Regression Baseline Model Accuracy = {test_acc_lr*100:.4f}%")


    print("\nComparing MB Model to Baselines")
    diff_majority = test_acc_mb - test_acc_majority
    diff_freq = test_acc_mb - test_acc_freq
    diff_lr = test_acc_mb - test_acc_lr

    print(f"MB model had a Gain of {diff_majority*100:.4f}% from the Majority Baseline")
    print(f"MB model had a Gain of {diff_freq*100:.4f}% from the Frequency Baseline")
    print(f"MB model had a Gain of {diff_lr*100:.4f}% from the Logistic Regression Baseline")
    """


    # --- Testing Bert Method ---
    print(" --- Training with Bert Model ---")
    train_dataset, val_dataset, test_dataset, tokenizer = bert_prep(df)

    # Load Bert Model
    model_bert = BertForSequenceClassification.from_pretrained('bert-base-uncased',num_labels=3)
    
    #Metric Function for evaluation
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        acc = accuracy_score(labels, predictions)
        return {"accuracy": acc}
    

    #Training Arguments 
    training_args = TrainingArguments(
        output_dir="./results",
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=3, #5 had too much overfitting
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        save_total_limit=1,
    )

    #HuggingFace trainer definition
    trainer = Trainer(
        model=model_bert,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics, #Use metric function defined previously
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]

    )

    #Train model
    trainer.train()

    #Save model
    trainer.save_model("final_bert_model")
    tokenizer.save_pretrained("final_bert_model")

    #Evaluate on test set
    test_results = trainer.predict(test_dataset)

    pred_labels = np.argmax(test_results.predictions, axis=1)
    true_labels = test_results.label_ids

    cm = confusion_matrix(true_labels, pred_labels)
    disp = ConfusionMatrixDisplay(cm, display_labels=["Beginner","Intermediate","Advanced"])

    plt.figure(figsize=(6,6))
    disp.plot(cmap="Blues", values_format="d")
    plt.title("Confusion Matrix – BERT Difficulty Classifier")
    plt.show()

    print("Test Accuracy:", test_results.metrics["test_accuracy"]) #Test Accuracy: 0.721936148300721



    
    
if __name__ == "__main__":
    main()