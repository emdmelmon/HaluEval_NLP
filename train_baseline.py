import json
from pathlib import Path

from joblib import dump
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from evaluation import evaluate, load_config, save_results

project_dir = Path(__file__).parent
data_dir = project_dir / "data_clean"


def load_split(filename):
    with (data_dir / filename).open(encoding="utf-8") as file:
        examples = [json.loads(line) for line in file if line.strip()]

    texts = [
        f"{example['evidence']}\n{example['question']}\n{example['answer']}"
        for example in examples
    ]
    labels = [example["label"] for example in examples]
    return texts, labels


def run(config_key, experiment_name, results_file):
    """Train TF-IDF + Logistic Regression with the settings in config.json[config_key]."""
    settings = load_config()[config_key]

    train_texts, y_train = load_split("train.jsonl")
    val_texts, y_val = load_split("validation.jsonl")

    vectorizer = TfidfVectorizer(ngram_range=tuple(settings["ngram_range"]))
    X_train = vectorizer.fit_transform(train_texts)
    X_val = vectorizer.transform(val_texts)

    model = LogisticRegression(max_iter=settings["max_iter"])
    model.fit(X_train, y_train)

    print(f"Vocabulary size: {X_train.shape[1]:,}")
    validation = evaluate("Validation", y_val, model.predict(X_val))

    test_texts, y_test = load_split("test.jsonl")
    X_test = vectorizer.transform(test_texts)
    print()
    test = evaluate("Test", y_test, model.predict(X_test))

    save_results(results_file, {
        "experiment": experiment_name,
        "settings": settings,
        "vocabulary_size": X_train.shape[1],
        "validation": validation,
        "test": test,
    })

    model_path = project_dir / settings["model_file"]
    dump({"vectorizer": vectorizer, "model": model}, model_path)
    print(f"Saved model: {model_path.name}")


if __name__ == "__main__":
    run("model_b", "B - Unigram TF-IDF + Logistic Regression", "experiment_b.json")
