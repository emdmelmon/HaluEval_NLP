import json
import re
from pathlib import Path

from sklearn.metrics import accuracy_score, f1_score


def tokenize(text):
    return set(re.findall(r"\b\w+\b", text.lower()))


def overlap_score(evidence, answer):
    evidence_words = tokenize(evidence)
    answer_words = tokenize(answer)

    if not answer_words:
        return 0.0

    return len(answer_words & evidence_words) / len(answer_words)


validation_path = Path(__file__).parent / "data_clean" / "validation.jsonl"

with validation_path.open(encoding="utf-8") as file:
    examples = [json.loads(line) for line in file if line.strip()]

labels = [example["label"] for example in examples]
scores = [
    overlap_score(example["evidence"], example["answer"])
    for example in examples
]

best_f1 = -1.0
best_threshold = 0.0
best_predictions = []

# Try thresholds from 0.00 to 1.00 on validation data.
for step in range(101):
    threshold = step / 100
    predictions = [int(score < threshold) for score in scores]
    macro_f1 = f1_score(labels, predictions, average="macro")

    if macro_f1 > best_f1:
        best_f1 = macro_f1
        best_threshold = threshold
        best_predictions = predictions

print(f"Validation examples: {len(labels):,}")
print(f"Best threshold: {best_threshold:.2f}")
print(f"Validation accuracy: {accuracy_score(labels, best_predictions):.4f}")
print(f"Validation Macro-F1: {best_f1:.4f}")

test_path = validation_path.with_name("test.jsonl")

with test_path.open(encoding="utf-8") as file:
    test_examples = [json.loads(line) for line in file if line.strip()]

test_labels = [example["label"] for example in test_examples]
test_predictions = [
    int(overlap_score(example["evidence"], example["answer"]) < 0.98)
    for example in test_examples
]

print(f"\nTest examples: {len(test_labels):,}")
print(f"Test accuracy: {accuracy_score(test_labels, test_predictions):.4f}")
print(f"Test Macro-F1: {f1_score(test_labels, test_predictions, average='macro'):.4f}")


from random import Random

errors = []

for row, (example, prediction) in enumerate(
    zip(test_examples, test_predictions), start=1
):
    if example["label"] != prediction:
        errors.append({
            "test_row": row,
            "evidence": example["evidence"],
            "question": example["question"],
            "answer": example["answer"],
            "true_label": example["label"],
            "predicted_label": prediction,
            "overlap_score": overlap_score(
                example["evidence"], example["answer"]
            ),
        })

selected = Random(42).sample(errors, k=min(10, len(errors)))
selected.sort(key=lambda case: case["test_row"])

output_path = Path(__file__).with_name("word_overlap_errors.json")
with output_path.open("w", encoding="utf-8") as file:
    json.dump(selected, file, ensure_ascii=False, indent=2)

print(f"\nTotal test errors: {len(errors):,}")
print(f"Saved {len(selected)} cases to {output_path.name}")