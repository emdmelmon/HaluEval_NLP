# Experiment C: same setup as Model B (train_baseline.py); only ngram_range
# changes from (1, 1) to (1, 2). See "model_c" in config.json.
from train_baseline import run

if __name__ == "__main__":
    run("model_c", "C - Unigram + Bigram TF-IDF + Logistic Regression", "experiment_c.json")
