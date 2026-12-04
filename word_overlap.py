import json
import re
from pathlib import Path
from random import Random

from sklearn.metrics import f1_score

from evaluation import evaluate, load_config, save_results

project_dir = Path(__file__).parent
config = load_config()
settings = config["word_overlap"]


def tokenize(text):
    return set(re.findall(r"\b\w+\b", text.lower()))


def overlap_score(evidence, answer):
    evidence_words = tokenize(evidence)
    answer_words = tokenize(answer)

    if not answer_words:
        return 0.0

    return len(answer_words & evidence_words) / len(answer_words)


def load_examples(split):
    with (project_dir / "data_clean" / f"{split}.jsonl").open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


examples = load_examples("validation")
labels = [example["label"] for example in examples]
scores = [
    overlap_score(example["evidence"], example["answer"])
    for example in examples
]

best_f1 = -1.0
best_threshold = 0.0
best_predictions = []

# Try thresholds from 0.00 to 1.00 on validation data only.
steps = settings["threshold_steps"]
for step in range(steps + 1):
    threshold = step / steps
    predictions = [int(score < threshold) for score in scores]
    macro_f1 = f1_score(labels, predictions, average="macro")

    if macro_f1 > best_f1:
        best_f1 = macro_f1
        best_threshold = threshold
        best_predictions = predictions

print(f"Best threshold (chosen on validation): {best_threshold:.2f}")
validation = evaluate("Validation", labels, best_predictions)

# Apply the validation-selected threshold to the test set without changing it.
test_examples = load_examples("test")
test_labels = [example["label"] for example in test_examples]
test_predictions = [
    int(overlap_score(example["evidence"], example["answer"]) < best_threshold)
    for example in test_examples
]

print()
test = evaluate("Test", test_labels, test_predictions)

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

save_results("experiment_a.json", {
    "experiment": "A - Word Overlap",
    "settings": settings,
    "best_threshold": best_threshold,
    "validation": validation,
    "test": test,
    "total_test_errors": len(errors),
})

selected = Random(config["seed"]).sample(
    errors, k=min(settings["num_error_samples"], len(errors))
)
selected.sort(key=lambda case: case["test_row"])

output_path = project_dir / "word_overlap_errors.json"
with output_path.open("w", encoding="utf-8") as file:
    json.dump(selected, file, ensure_ascii=False, indent=2)

print(f"\nTotal test errors: {len(errors):,}")
print(f"Saved {len(selected)} cases to {output_path.name}")
