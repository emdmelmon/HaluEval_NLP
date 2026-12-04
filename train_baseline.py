import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

data_dir = Path(__file__).parent / "data_clean"


def load_split(filename):
    with (data_dir / filename).open(encoding="utf-8") as file:
        examples = [json.loads(line) for line in file if line.strip()]

    texts = [
        f"{example['evidence']}\n{example['question']}\n{example['answer']}"
        for example in examples
    ]
    labels = [example["label"] for example in examples]
    return texts, labels


train_texts, y_train = load_split("train.jsonl")
val_texts, y_val = load_split("validation.jsonl")

vectorizer = TfidfVectorizer(ngram_range=(1, 1))
X_train = vectorizer.fit_transform(train_texts)
X_val = vectorizer.transform(val_texts)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

val_predictions = model.predict(X_val)

print(f"Vocabulary size: {X_train.shape[1]:,}")
print(f"Validation examples: {len(y_val):,}")
print(f"Validation accuracy: {accuracy_score(y_val, val_predictions):.4f}")
print(f"Validation Macro-F1: {f1_score(y_val, val_predictions, average='macro'):.4f}")


test_texts, y_test = load_split("test.jsonl")
X_test = vectorizer.transform(test_texts)
test_predictions = model.predict(X_test)

print(f"\nTest examples: {len(y_test):,}")
print(f"Test accuracy: {accuracy_score(y_test, test_predictions):.4f}")
print(f"Test Macro-F1: {f1_score(y_test, test_predictions, average='macro'):.4f}")


from joblib import dump

model_path = Path(__file__).with_name("model_b.joblib")
dump({"vectorizer": vectorizer, "model": model}, model_path)
print(f"Saved model: {model_path.name}")