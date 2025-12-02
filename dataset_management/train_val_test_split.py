# --- Imports and Setup ---
import pandas as pd

# PyTorch imports
import torch

# Scikit-learn imports
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split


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