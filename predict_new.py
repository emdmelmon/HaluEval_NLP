import json
from pathlib import Path

from joblib import load

project_dir = Path(__file__).parent
saved = load(project_dir / "model_b.joblib")
vectorizer = saved["vectorizer"]
model = saved["model"]

label_names = {0: "non-hallucinated", 1: "hallucinated"}
results = []

for case_number in range(1, 6):
    print(f"\nCase {case_number}/5")
    evidence = input("Evidence: ").strip()
    question = input("Question: ").strip()
    answer = input("Answer: ").strip()

    expected = input("Expected label (0 or 1): ").strip()
    while expected not in {"0", "1"}:
        expected = input("Enter 0 or 1: ").strip()

    text = f"{evidence}\n{question}\n{answer}"
    features = vectorizer.transform([text])
    prediction = int(model.predict(features)[0])

    print(f"Prediction: {prediction} ({label_names[prediction]})")
    results.append({
        "case": case_number,
        "evidence": evidence,
        "question": question,
        "answer": answer,
        "expected_label": int(expected),
        "predicted_label": prediction,
    })

output_path = project_dir / "new_input_results.json"
with output_path.open("w", encoding="utf-8") as file:
    json.dump(results, file, ensure_ascii=False, indent=2)

print(f"\nSaved {len(results)} results to {output_path.name}")