# --- Imports and Setup ---


# --- Setup: Imports ---
import os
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



DIFF_ORDER = ['Beginner', 'Intermediate', 'Advanced']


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