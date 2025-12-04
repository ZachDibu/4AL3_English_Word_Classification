# --- Imports and Setup ---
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
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.utils.class_weight import compute_class_weight


# For Bert Training
from transformers import DebertaV2Tokenizer, DebertaV2ForSequenceClassification, Trainer, TrainingArguments, EarlyStoppingCallback
from datasets import Dataset  # for handling data easily

from analysis.metrics import evaluate




def run_deBerta(model_bert, training_args, trainer, tokenizer, test_dataset):
    #Train model
    trainer.train()

    #Save model
    trainer.save_model("final_deBerta_model")
    tokenizer.save_pretrained("final_deBerta_model")


    return evaluate(trainer,test_dataset, "DEBERTA")
