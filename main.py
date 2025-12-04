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
from wordtangible import word_concreteness
import nltk
from nltk.corpus import cmudict
import spacy

# For Bert Training
from transformers import BertTokenizer, BertForSequenceClassification, DebertaV2Tokenizer, DebertaV2ForSequenceClassification, Trainer, TrainingArguments, EarlyStoppingCallback, AutoTokenizer, AutoModelForSequenceClassification
from datasets import Dataset  # for handling data easily


from dataset_management.dataset_downloader import download_frequencies_dataset, download_CEFR_dataset, inspect_dataset, download_MRC_dataset
from dataset_management.preprocessing import preprocess_datasets, bert_prep, deBerta_prep
from dataset_management.feature_engineering import feature_engineering
from analysis.report_results import ensure_category_order, show_class_distribution
from analysis.metrics import evaluate
from dataset_management.train_val_test_split import separate_data, split_data
from models.baselines import majority_baseline, frequency_baseline, logistic_regression_baseline
from models.feed_forward_model import feedForwardModel
from models.bert_fine_tuning import create_trainer, create_training_args, run_bert, get_optimizer_with_llrd
from models.deBerta_fine_tuning import run_deBerta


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


# --- Save dataset as a csv file
def save_csv(dataset, local_path):
    dataset.to_csv(local_path, index=False)
    print(f"Dataset saved locally as {local_path}")


# --- Set a random seed for reproducibility ---
random_seed = 42
torch.manual_seed(random_seed)
np.random.seed(random_seed)
random.seed(random_seed)



# --- Main Execution ---
def main():
    # --- Preprocessing, Labelling, and Loading Dataset ---
    print(os.getcwd())
    if not os.path.exists("dataset/preprocessed.csv"):
        freq = download_frequencies_dataset()
        cefr = download_CEFR_dataset()
        mrc = download_MRC_dataset()
        df = preprocess_datasets(cefr, freq)
        df = feature_engineering(df, mrc)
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

    

    # --- Baselines ---
    # Separate Features and labels
    X, X_no_count, y = separate_data(df)
    
    # Split Data into Train, Validation and Test Sets
    print("--- Splitting Data ---")
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X_no_count, y, 0.1, 0.1, random_seed)

    
    test_acc_majority = majority_baseline(X_train, X_val, X_test, y_train, y_val, y_test) #Run majority Baseline
    test_loss_freq, test_acc_freq = frequency_baseline(X_train, X_val, X_test, y_train, y_val, y_test) #Run frequency Baseline
    test_loss_lr, test_acc_lr = logistic_regression_baseline(X_train, X_val, X_test, y_train, y_val, y_test) #Run Logistic Regression Baseline
    

    # --- Feed Forward Model ---
    # Hyperparameters for Feed Forward Model
    LEARNING_RATE = 0.001
    NUM_EPOCHS = 150
    BATCH_SIZE = 64
    HIDDEN1_SIZE= 128
    HIDDEN2_SIZE= 64
    WEIGHT_DECAY = 1e-4
    DROPOUT_RATE = 0.4

    test_loss_mb, test_acc_mb = feedForwardModel(X_train, X_val, X_test, y_train, y_val, y_test, LEARNING_RATE, NUM_EPOCHS, BATCH_SIZE, 
                                                 HIDDEN1_SIZE, HIDDEN2_SIZE,WEIGHT_DECAY, DROPOUT_RATE)

    
   


    # --- Bert Fine Tuning ---
    print(" --- Training with Bert Model ---")
    train_dataset_bert, val_dataset_bert, test_dataset_bert, tokenizer_bert = bert_prep(df)

    if not os.path.exists("final_bert_model"):
        # Load Bert Model
        model_bert = BertForSequenceClassification.from_pretrained('bert-base-uncased',num_labels=3)

        LEARNING_RATE_BERT = 3e-5
        
        training_args_bert = create_training_args(LEARNING_RATE=LEARNING_RATE_BERT, NUM_EPOCHS=3, TRAIN_BATCH_SIZE=16, EVAL_BATCH_SIZE=16, WEIGHT_DECAY=0.01, WARMUP_RATIO=0.1, LR_SCHEDULER_TYPE="linear", MAX_GRAD_NORM=1.0)

        # — Build optimizer with layer decay
        optimizer_bert = get_optimizer_with_llrd(model_bert,base_lr=LEARNING_RATE_BERT,layer_decay=0.90)
        
        trainer_bert = create_trainer(model_bert, training_args_bert, train_dataset_bert, val_dataset_bert, optimizer_bert)

        test_acc_bert = run_bert(model_bert, training_args_bert, trainer_bert, tokenizer_bert, test_dataset_bert)
    else:
        # Load existing model and find accuracy on test dataset
        tokenizer_bert = AutoTokenizer.from_pretrained("final_bert_model")
        model_bert = AutoModelForSequenceClassification.from_pretrained("final_bert_model")
        
        LEARNING_RATE_BERT = 3e-5
        
        training_args_bert = create_training_args(LEARNING_RATE=LEARNING_RATE_BERT, NUM_EPOCHS=3, TRAIN_BATCH_SIZE=16, EVAL_BATCH_SIZE=16, WEIGHT_DECAY=0.01, WARMUP_RATIO=0.1, LR_SCHEDULER_TYPE="linear", MAX_GRAD_NORM=1.0)

        # — Build optimizer with layer decay
        optimizer_bert = get_optimizer_with_llrd(model_bert,base_lr=LEARNING_RATE_BERT,layer_decay=0.90)
        
        trainer_bert = create_trainer(model_bert, training_args_bert, train_dataset_bert, val_dataset_bert, optimizer_bert)

        test_acc_bert = evaluate(trainer_bert,test_dataset_bert, "BERT")


    
    # --- DeBerta Fine Tuning ---
    print(" --- Training with DeBerta Model ---")
    train_dataset_DB, val_dataset_DB, test_dataset_DB, tokenizer_DB = deBerta_prep(df) 

    if not os.path.exists("final_deBerta_model"):
        # Load Bert Model
        model_DeBerta = DebertaV2ForSequenceClassification.from_pretrained("microsoft/deberta-v3-base",num_labels=3)

        LEARNING_RATE_DEBERTA = 3e-5
        
        training_args_DB = create_training_args(LEARNING_RATE=LEARNING_RATE_DEBERTA, NUM_EPOCHS=3, TRAIN_BATCH_SIZE=16, EVAL_BATCH_SIZE=16, WEIGHT_DECAY=0.01, WARMUP_RATIO=0.1, LR_SCHEDULER_TYPE="linear", MAX_GRAD_NORM=1.0)

        optimizer_DB = torch.optim.AdamW(model_DeBerta.parameters(), lr=LEARNING_RATE_DEBERTA, weight_decay=0.01)

        trainer_DB = create_trainer(model_DeBerta, training_args_DB, train_dataset_DB, val_dataset_DB, optimizer_DB)

        test_acc_deBerta = run_deBerta(model_DeBerta, training_args_DB, trainer_DB, tokenizer_DB, test_dataset_DB)
    else:
        # Load existing model and find accuracy on test dataset
        tokenizer_DB = AutoTokenizer.from_pretrained("final_deBerta_model")
        model_DeBerta = AutoModelForSequenceClassification.from_pretrained("final_deBerta_model")

        LEARNING_RATE_DEBERTA = 3e-5
        
        training_args_DB = create_training_args(LEARNING_RATE=LEARNING_RATE_DEBERTA, NUM_EPOCHS=3, TRAIN_BATCH_SIZE=16, EVAL_BATCH_SIZE=16, WEIGHT_DECAY=0.01, WARMUP_RATIO=0.1, LR_SCHEDULER_TYPE="linear", MAX_GRAD_NORM=1.0)

        optimizer_DB = torch.optim.AdamW(model_DeBerta.parameters(), lr=LEARNING_RATE_DEBERTA, weight_decay=0.01)

        trainer_DB = create_trainer(model_DeBerta, training_args_DB, train_dataset_DB, val_dataset_DB, optimizer_DB)

        test_acc_deBerta = evaluate(trainer_DB,test_dataset_DB, "DEBERTA")

    


    
    # --- Compare Results --- 
    print(f"\nMini Batch Model Accuracy = {test_acc_mb*100:.4f}%")
    print(f"Bert Fine Tuning Model Accuracy = {test_acc_bert*100:.4f}%")
    print(f"DeBerta Fine Tuning Model Accuracy = {test_acc_deBerta*100:.4f}%")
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
    

    print("\nComparing Bert Fine Tuning Model")
    diff_majority = test_acc_bert - test_acc_majority
    diff_freq = test_acc_bert - test_acc_freq
    diff_lr = test_acc_bert - test_acc_lr
    diff_mb = test_acc_bert - test_acc_mb

    print(f"Bert model had a Gain of {diff_majority*100:.4f}% from the Majority Baseline")
    print(f"Bert model had a Gain of {diff_freq*100:.4f}% from the Frequency Baseline")
    print(f"Bert model had a Gain of {diff_lr*100:.4f}% from the Logistic Regression Baseline")
    print(f"Bert model had a Gain of {diff_mb*100:.4f}% from the Feed Forward NN trained with Mini Batch")
    
    print("\nComparing DeBerta Fine Tuning Model")
    diff_majority = test_acc_deBerta - test_acc_majority
    diff_freq = test_acc_deBerta - test_acc_freq
    diff_lr = test_acc_deBerta - test_acc_lr
    diff_mb = test_acc_deBerta - test_acc_mb
    diff_bert = test_acc_deBerta - test_acc_bert

    print(f"DeBerta model had a Gain of {diff_majority*100:.4f}% from the Majority Baseline")
    print(f"DeBerta model had a Gain of {diff_freq*100:.4f}% from the Frequency Baseline")
    print(f"DeBerta model had a Gain of {diff_lr*100:.4f}% from the Logistic Regression Baseline")
    print(f"DeBerta model had a Gain of {diff_mb*100:.4f}% from the Feed Forward NN trained with Mini Batch")
    print(f"DeBerta model had a Gain of {diff_bert*100:.4f}% from the Base Bert model")
    
    
if __name__ == "__main__":
    main()