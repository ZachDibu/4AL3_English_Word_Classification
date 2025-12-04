# --- Imports and Setup ---
import os, seaborn, sklearn, random
import numpy as np
import pandas as pd

# PyTorch imports
import torch
import torch.nn as nn
import torch.optim as optim


from transformers import BertTokenizer, DebertaV2Tokenizer
from datasets import Dataset  # for handling data easily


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



# --- Load the Frequency dataset ---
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


# --- DeBerta Code ---
def deBerta_prep(df):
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
    tokenizer = DebertaV2Tokenizer.from_pretrained("microsoft/deberta-v3-base")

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