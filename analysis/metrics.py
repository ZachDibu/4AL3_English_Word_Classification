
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
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.utils import shuffle
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight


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


def make_weighted_ce(y_train_t, n_classes=3):
    y_np = y_train_t.numpy()
    classes = np.arange(n_classes)
    weights = compute_class_weight(class_weight='balanced',
                                   classes=classes,
                                   y=y_np).astype(np.float32)
    return nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))