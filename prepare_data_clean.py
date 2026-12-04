import json
from collections import defaultdict
from pathlib import Path
from random import Random

project_dir = Path(__file__).parent
fields = ("knowledge", "question", "right_answer", "hallucinated_answer")

with (project_dir / "config.json").open(encoding="utf-8") as file:
    config = json.load(file)


def normalize(text):
    return " ".join(text.casefold().split())


with (project_dir / "qa_data.json").open(encoding="utf-8") as file:
    raw_records = [json.loads(line) for line in file if line.strip()]

records = []
seen = set()
empty_count = 0
duplicate_count = 0

for record in raw_records:
    values = tuple(record.get(field, "") for field in fields)

    if any(not isinstance(value, str) or not value.strip() for value in values):
        empty_count += 1
        continue

    key = tuple(normalize(value) for value in values)
    if key in seen:
        duplicate_count += 1
        continue

    seen.add(key)
    records.append(record)

# Connect records that share an evidence passage or a question.
parents = list(range(len(records)))


def find_group(index):
    while parents[index] != index:
        parents[index] = parents[parents[index]]
        index = parents[index]
    return index


first_seen = {}

for index, record in enumerate(records):
    for field in ("knowledge", "question"):
        key = (field, normalize(record[field]))
        earlier_index = first_seen.setdefault(key, index)
        parents[find_group(index)] = find_group(earlier_index)

groups = defaultdict(list)
for index, record in enumerate(records):
    groups[find_group(index)].append(record)

shuffled_groups = list(groups.values())
Random(config["seed"]).shuffle(shuffled_groups)

splits = {"train": [], "validation": [], "test": []}
train_target = int(len(records) * config["split"]["train"])
validation_target = int(len(records) * config["split"]["validation"])

for group in shuffled_groups:
    if len(splits["train"]) < train_target:
        splits["train"].extend(group)
    elif len(splits["validation"]) < validation_target:
        splits["validation"].extend(group)
    else:
        splits["test"].extend(group)

# Check that normalized evidence and questions stay within one split.
for field in ("knowledge", "question"):
    seen_splits = {}
    for split_name, split_records in splits.items():
        for record in split_records:
            key = normalize(record[field])
            assert seen_splits.setdefault(key, split_name) == split_name

output_dir = project_dir / "data_clean"
output_dir.mkdir(exist_ok=True)

print(f"Original QA records: {len(raw_records):,}")
print(f"Empty or missing fields removed: {empty_count:,}")
print(f"Duplicate records removed: {duplicate_count:,}")
print(f"Remaining QA records: {len(records):,}")
print(f"Groups: {len(groups):,}")

for split_name, split_records in splits.items():
    with (output_dir / f"{split_name}.jsonl").open("w", encoding="utf-8") as file:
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

    print(f"{split_name}: {len(split_records):,} records -> {2 * len(split_records):,} examples")