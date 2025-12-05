# 4AA4_Project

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
