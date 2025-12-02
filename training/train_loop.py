# --- Imports and Setup ---
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# PyTorch imports
import torch
import torch.nn as nn
import torch.optim as optim

from analysis.metrics import calculate_accuracy, calculate_full_loss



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

        if (val_loss_prev - val_loss < threshold): #stopped decreasing significantly or is increasing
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

