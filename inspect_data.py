import json
from pathlib import Path

data_path = Path(__file__).with_name("qa_data.json")

with data_path.open(encoding="utf-8") as dataset:
    first_record = json.loads(next(line for line in dataset if line.strip()))

print("Evidence:", first_record["knowledge"])
print("Question:", first_record["question"])
print("Label 0:", first_record["right_answer"])
print("Label 1:", first_record["hallucinated_answer"])