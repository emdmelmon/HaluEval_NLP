import json
from collections import Counter
from itertools import islice
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

project_dir = Path(__file__).parent
data_dir = project_dir / "data_clean"


def load_examples(split):
    with (data_dir / f"{split}.jsonl").open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def input_text(example):
    return f"{example['evidence']}\n{example['question']}\n{example['answer']}"


train_examples = load_examples("train")
validation_examples = load_examples("validation")
train_texts = [input_text(example) for example in train_examples]

with (project_dir / "config.json").open(encoding="utf-8") as file:
    vocab_config = json.load(file)["vocab"]

vectorizer = TfidfVectorizer(
    ngram_range=tuple(vocab_config["ngram_range"]),
    min_df=vocab_config["min_df"],
)
analyze = vectorizer.build_analyzer()

token_counts = Counter(
    token for text in train_texts for token in analyze(text)
)

# Learn the vocabulary and IDF using training data only.
vectorizer.fit(train_texts)
vocab = {token: int(token_id) for token, token_id in vectorizer.vocabulary_.items()}

vocab_path = project_dir / "vocab.json"
with vocab_path.open("w", encoding="utf-8") as file:
    json.dump(vocab, file, ensure_ascii=False, indent=2, sort_keys=True)

total_tokens = 0
unknown_tokens = 0

for example in validation_examples:
    tokens = analyze(input_text(example))
    total_tokens += len(tokens)
    unknown_tokens += sum(token not in vocab for token in tokens)

print(f"Training examples: {len(train_examples):,}")
print(f"Training token occurrences: {sum(token_counts.values()):,}")
print(f"Vocabulary size: {len(vocab):,}")
print(f"Saved vocabulary: {vocab_path}")
print(
    f"Validation OOV: {unknown_tokens:,} / {total_tokens:,} "
    f"({unknown_tokens / total_tokens:.2%})"
)

# Each QA record produces two rows. Use one question per pair.
for number, example in enumerate(islice(train_examples, 0, 6, 2), start=1):
    sentence = example["question"]
    tokens = analyze(sentence)
    ids = [vocab[token] for token in tokens]

    print(f"\nExample {number}")
    print(f"Sentence: {sentence}")
    print(f"Tokens:   {tokens}")
    print(f"IDs:      {ids}")