# 4AL3_Project

Project Summary

Lexical Difficulty Classification for ESL Learners

    This project predicts the difficulty level of English words (Beginner / Intermediate / Advanced) for ESL learners using machine learning and modern NLP models. The goal is to support applications like adaptive language learning and vocabulary assessment tools.

Methods Used

    Baselines: majority class, frequency-based heuristic, logistic regression

    Neural model: feedforward neural network with engineered linguistic features

    Transformers: fine-tuned BERT (with layer-wise learning rate decay) and DeBERTa-v3-base

Dataset

    CEFR-aligned vocabulary from CEFR-J and Octanove (C1–C2) profiles

    Word frequency from Norvig’s unigram corpus

    Engineered features including log-frequency, word length, syllables, phonemes, morphemes, and part-of-speech

Key Results

    Neural models outperform all baselines

    Transformer models achieve the best performance

    DeBERTa-v3-base outperforms BERT, demonstrating the benefit of advanced attention mechanisms

Skills Demonstrated

    NLP data preprocessing and feature engineering

    PyTorch model training and evaluation

    Transformer fine-tuning (BERT & DeBERTa)

    Optimization techniques (AdamW, LLRD)

    Reproducible ML experimentation and analysis




## How to Run

Install the required dependencies by running the following command in your terminal:

    pip install numpy pandas matplotlib seaborn scikit-learn torch psutil textstat morphemes spacy transformers datasets accelerate sentencepiece

        Additional notes:
            transformers — required for BERT and DeBERTa models.
            sentencepiece — required for DeBERTa and some BERT tokenizers.
            accelerate — improves training stability for transformer models.
            datasets — used for handling tokenized data during training.

Run the main script:

    python main.py


Results and outputs

Model checkpoints, learning curves, and confusion matrices

Evaluation metrics and logs are automatically saved to the experiments/ directory.


Note: it may take a while to train the BERT and DeBERTa models depending on your device, however once it has been trained once, it does not need to be trained again as it will load the previously trained model
