import json
from pathlib import Path
from random import Random

project_dir = Path(__file__).parent
data_path = project_dir / "qa_data.json"

with (project_dir / "config.json").open(encoding="utf-8") as file:
    config = json.load(file)

with data_path.open(encoding="utf-8") as file:
    records = [json.loads(line) for line in file if line.strip()]

# Shuffle the original QA records before splitting.
Random(config["seed"]).shuffle(records)

train_end = int(len(records) * config["split"]["train"])
validation_end = train_end + int(len(records) * config["split"]["validation"])

splits = {
    "train": records[:train_end],
    "validation": records[train_end:validation_end],
    "test": records[validation_end:],
}

output_dir = project_dir / "data"
output_dir.mkdir(exist_ok=True)

for split_name, split_records in splits.items():
    output_path = output_dir / f"{split_name}.jsonl"

    with output_path.open("w", encoding="utf-8") as file:
        for record in split_records:
            for answer_field, label in (
                ("right_answer", 0),
                ("hallucinated_answer", 1),
            ):
                example = {
                    "evidence": record["knowledge"],
                    "question": record["question"],
                    "answer": record[answer_field],
                    "label": label,
                }
                file.write(json.dumps(example, ensure_ascii=False) + "\n")

    print(
        f"{split_name}: {len(split_records):,} QA records "
        f"-> {2 * len(split_records):,} examples"
    )