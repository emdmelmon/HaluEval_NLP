import json
from pathlib import Path

from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

project_dir = Path(__file__).parent
label_names = ["non-hallucinated (0)", "hallucinated (1)"]


def load_config():
    with (project_dir / "config.json").open(encoding="utf-8") as file:
        return json.load(file)


def evaluate(split_name, y_true, y_pred):
    """Print and return accuracy, macro-F1, per-class scores, and the confusion matrix."""
    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0
    )
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])

    print(f"{split_name} examples: {len(y_true):,}")
    print(f"{split_name} accuracy: {accuracy:.4f}")
    print(f"{split_name} Macro-F1: {macro_f1:.4f}")
    print(f"{split_name} confusion matrix (rows = true, columns = predicted):")
    print(f"{'':<26}{'pred 0':>8}{'pred 1':>8}")
    for name, row in zip(label_names, matrix):
        print(f"{'true ' + name:<26}{row[0]:>8}{row[1]:>8}")

    per_class = {}
    for index, name in enumerate(label_names):
        per_class[name] = {
            "precision": round(float(precision[index]), 4),
            "recall": round(float(recall[index]), 4),
            "f1": round(float(f1[index]), 4),
            "support": int(support[index]),
        }
        print(
            f"  {name}: precision {precision[index]:.4f}, "
            f"recall {recall[index]:.4f}, F1 {f1[index]:.4f}"
        )

    return {
        "examples": len(y_true),
        "accuracy": round(float(accuracy), 4),
        "macro_f1": round(float(macro_f1), 4),
        "per_class": per_class,
        "confusion_matrix": {
            "rows_true_columns_predicted": [0, 1],
            "matrix": matrix.tolist(),
        },
    }


def save_results(filename, results):
    output_dir = project_dir / "results"
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / filename
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=2)
    print(f"Saved results: results/{filename}")
