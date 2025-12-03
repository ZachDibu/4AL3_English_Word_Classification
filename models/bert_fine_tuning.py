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

def create_training_args(LEARNING_RATE=3e-5, NUM_EPOCHS=3, TRAIN_BATCH_SIZE=16, EVAL_BATCH_SIZE=16, WEIGHT_DECAY=0.01, WARMUP_RATIO=0.06, LR_SCHEDULER_TYPE="cosine", MAX_GRAD_NORM=1.0):
    #Training Arguments 
    training_args = TrainingArguments(
        output_dir="./results",
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=LEARNING_RATE,
        per_device_train_batch_size=TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        num_train_epochs=NUM_EPOCHS, 
        weight_decay=WEIGHT_DECAY,
        warmup_ratio=WARMUP_RATIO,
        lr_scheduler_type=LR_SCHEDULER_TYPE,
        max_grad_norm=MAX_GRAD_NORM,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        save_total_limit=1,
    )
    return training_args


def get_optimizer_with_llrd(model, base_lr=3e-5, layer_decay=0.9):
    parameter_groups = []

    #Embeddings first (lowest LR)
    layers = [model.bert.embeddings] + list(model.bert.encoder.layer)
    num_hidden_layers = len(layers)

    # Add encoder layers + embeddings with decay
    for layer_num, layer in enumerate(layers):
        decay_factor = layer_decay ** (num_hidden_layers - layer_num - 1)
        lr = base_lr * decay_factor

        params = [p for p in layer.parameters() if p.requires_grad]
        if len(params) == 0:
            continue

        parameter_groups.append(
            {"params": params, "lr": lr}
        )

    # Add pooler (if exists)
    if hasattr(model.bert, "pooler"):
        pooler_params = list(model.bert.pooler.parameters())
        if len(pooler_params):
            parameter_groups.append(
                {"params": pooler_params, "lr": base_lr}  # same as classifier
            )

    # Classifier head (always highest LR)
    classifier_params = [p for p in model.classifier.parameters() if p.requires_grad]
    parameter_groups.append(
        {"params": classifier_params, "lr": base_lr}
    )

    # Initialize optimizer
    optimizer = torch.optim.AdamW(parameter_groups)
    return optimizer

def create_trainer(model_bert, training_args, train_dataset, val_dataset, optimizer):
    
    #HuggingFace trainer definition
    trainer = Trainer(
        model=model_bert,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics, #Use metric function defined previously
        optimizers=(optimizer, None),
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
