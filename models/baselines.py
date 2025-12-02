# --- Imports and Setup ---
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


from analysis.metrics import calculate_accuracy, calculate_full_loss, make_weighted_ce
from training.train_loop import train_with_minibatch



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
