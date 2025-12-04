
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


#For evaluating Bert and DeBerta models
def evaluate(trainer, test_dataset, name):
    #Evaluate on test set
    test_results = trainer.predict(test_dataset)

    pred_labels = np.argmax(test_results.predictions, axis=1)
    true_labels = test_results.label_ids

    cm = confusion_matrix(true_labels, pred_labels, labels=[0,1,2])
    disp = ConfusionMatrixDisplay(cm, display_labels=["Beginner","Intermediate","Advanced"])

    plt.figure(figsize=(6,6))
    disp.plot(cmap="Blues", values_format="d")
    plt.title(f"Confusion Matrix – {name} Difficulty Classifier")
    plt.show()

    print("Test Accuracy:", test_results.metrics["test_accuracy"]) 

    test_report = classification_report(true_labels,pred_labels,target_names=['Beginner', 'Intermediate', 'Advanced'], digits=3, zero_division=0)
    
    print(f"\n[{name} Test Accuracy]:", round(test_results.metrics["test_accuracy"]*100, 2), "%")
    print(f"\n[{name} Test Classification Report]\n", test_report)
    
    #Save results
    with open(f"experiments/{name}_test_classification_report.txt", "w", encoding="utf-8") as f:
        f.write(test_report)
    np.savetxt(f"experiments/{name}_test_confusion_matrix.csv", cm, fmt='%d', delimiter=',')
    
    print(f"[Saved] experiments/{name}_test_classification_report.txt")
    print(f"[Saved] experiments/{name}_test_confusion_matrix.csv")

    return test_results.metrics["test_accuracy"]