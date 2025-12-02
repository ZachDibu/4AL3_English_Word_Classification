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
from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments, EarlyStoppingCallback
from datasets import Dataset  # for handling data easily



#Metric Function for evaluation
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, predictions)
    return {"accuracy": acc}

def create_training_args():
    #Training Arguments 
    training_args = TrainingArguments(
        output_dir="./results",
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=3, #5 had too much overfitting
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        save_total_limit=1,
    )
    return training_args

def create_trainer(model_bert, training_args, train_dataset, val_dataset):
    #HuggingFace trainer definition
    trainer = Trainer(
        model=model_bert,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics, #Use metric function defined previously
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]
    )

    return trainer

def run_bert(model_bert, training_args, trainer, tokenizer, test_dataset):
    #Train model
    trainer.train()

    #Save model
    trainer.save_model("final_bert_model")
    tokenizer.save_pretrained("final_bert_model")

    #Evaluate on test set
    test_results = trainer.predict(test_dataset)

    pred_labels = np.argmax(test_results.predictions, axis=1)
    true_labels = test_results.label_ids

    cm = confusion_matrix(true_labels, pred_labels)
    disp = ConfusionMatrixDisplay(cm, display_labels=["Beginner","Intermediate","Advanced"])

    plt.figure(figsize=(6,6))
    disp.plot(cmap="Blues", values_format="d")
    plt.title("Confusion Matrix – BERT Difficulty Classifier")
    plt.show()

    print("Test Accuracy:", test_results.metrics["test_accuracy"]) #Test Accuracy: 0.721936148300721

    return test_results.metrics["test_accuracy"]
