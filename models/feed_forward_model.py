# --- Imports and Setup ---
import os, seaborn, sklearn, random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# PyTorch imports
import torch
import torch.nn as nn
import torch.optim as optim


from analysis.metrics import calculate_accuracy, calculate_full_loss, make_weighted_ce
from training.train_loop import train_with_minibatch
from analysis.report_results import eval_on_split, plot_confmat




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
        NUM_EPOCHS, BATCH_SIZE,patience=10,threshold=1e-5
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
    test_acc, test_report, test_cm = eval_on_split(model_mb, X_test, y_test)
    print("\n[MB Test Accuracy]:", round(test_acc*100, 2), "%")
    print("\n[MB Test Classification Report]\n", test_report)

    with open("experiments/mb_test_classification_report.txt", "w", encoding="utf-8") as f:
        f.write(test_report)
    np.savetxt("experiments/mb_test_confusion_matrix.csv", test_cm, fmt='%d', delimiter=',')
    print("[Saved] experiments/test_classification_report.txt")
    print("[Saved] experiments/test_confusion_matrix.csv")

    plot_confmat(test_cm, title='Confusion Matrix (Test)', out_path="experiments/test_confmat.png")

    return test_loss, test_acc