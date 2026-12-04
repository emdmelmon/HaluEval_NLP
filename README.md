# Evidence-Based Hallucination Detection on HaluEval QA

Given an **evidence passage**, a **question**, and a **candidate answer**, predict whether the answer is
supported by the evidence:

- `0` — non-hallucinated (HaluEval's `right_answer`)
- `1` — hallucinated (HaluEval's `hallucinated_answer`)

Each HaluEval QA record produces two classification examples that share the same evidence and question.

The full write-up, including error analysis and predictions on new inputs, is in [Report.pdf](Report.pdf).
Implementation notes and AI usage are in [changes.md](changes.md).

## Results

All methods use the same grouped split (8,000 / 1,000 / 1,000 QA records → 16,000 / 2,000 / 2,000 examples).
Settings were chosen on validation only; the test set was used once for final evaluation.

| Experiment | Method | Val Acc | Val Macro-F1 | Test Acc | Test Macro-F1 |
|---|---|---|---|---|---|
| A | Word overlap (threshold 0.98) | 94.00% | 0.9400 | 93.85% | 0.9385 |
| B | Unigram TF-IDF + Logistic Regression | 63.05% | 0.6303 | 63.35% | 0.6333 |
| C | Unigram + bigram TF-IDF + Logistic Regression | 62.70% | 0.6265 | 63.30% | 0.6327 |

B and C differ in one factor only: `ngram_range` (1, 1) → (1, 2). This grows the feature count from 41,485
to 303,636 but does not improve the score.

### Test confusion matrices

Rows are the true label and columns are the predicted label (0 = non-hallucinated, 1 = hallucinated).

| | A: pred 0 | A: pred 1 | B: pred 0 | B: pred 1 | C: pred 0 | C: pred 1 |
|---|---|---|---|---|---|---|
| **true 0** | 942 | 58 | 658 | 342 | 606 | 394 |
| **true 1** | 65 | 935 | 391 | 609 | 340 | 660 |

The word-overlap baseline scores highest because it compares the answer with the evidence directly. B and C
join the three fields into one text before extracting features, so they cannot tell whether a word in the
answer also appears in the evidence. B leans toward predicting 0, and adding bigrams in C shifts errors
toward predicting 1 without reducing the total.

Full metrics (per-class precision, recall, F1, and confusion matrices for validation and test) are in
[results/](results/).

## Setup

Tested with Python 3.12 and scikit-learn 1.9.

```bash
git clone https://github.com/emdmelmon/HaluEval_NLP.git
cd HaluEval_NLP
pip install -r requirements.txt
```

Download the HaluEval QA dataset ([source](https://github.com/RUCAIBox/HaluEval)) into the project root:

```bash
curl -L -o qa_data.json https://raw.githubusercontent.com/RUCAIBox/HaluEval/main/data/qa_data.json
```

The dataset, generated splits, and trained models are not committed. Running the commands below recreates
all of them.

## Running the pipeline

```bash
python inspect_data.py          # 1. print the first QA record
python prepare_data_clean.py    # 2. clean, group, and split -> data_clean/
python build_vocab.py           # 3. build vocabulary from train only -> vocab.json
python word_overlap.py          # 4. Experiment A -> results/experiment_a.json, word_overlap_errors.json
python train_baseline.py        # 5. Experiment B -> results/experiment_b.json, model_b.joblib
python train_bigram.py          # 6. Experiment C -> results/experiment_c.json, model_c.joblib
python predict_new.py           # 7. type 5 new inputs for Model B -> new_input_results.json
```

| Step | Script | What it does |
|---|---|---|
| 2 | `prepare_data_clean.py` | Removes blank and duplicate records, groups records that share evidence or a question, and splits by group (80/10/10) so that no evidence or question appears in two splits |
| 3 | `build_vocab.py` | Fits the TF-IDF vocabulary and IDF on the training split, prints token → ID examples, and reports the validation out-of-vocabulary rate |
| 4 | `word_overlap.py` | Chooses the overlap threshold on validation, applies it to test, and samples 10 test errors |
| 5 | `train_baseline.py` | Trains and evaluates TF-IDF + Logistic Regression, then saves the vectorizer and model together |
| 6 | `train_bigram.py` | Same as step 5 with unigram + bigram features |
| 7 | `predict_new.py` | Loads the saved Model B and predicts labels for new inputs |

Every run with the same `config.json` produces the same splits, vocabulary, and scores.

`prepare_data.py` is an earlier version of step 2 that shuffles and splits individual records without
grouping. It writes to `data/`, and none of the other scripts read from it.

## Configuration

All settings live in [config.json](config.json):

| Key | Value | Used by |
|---|---|---|
| `seed` | 42 | data split shuffling, error sampling |
| `split` | train 0.8, validation 0.1 (test = rest) | `prepare_data_clean.py`, `prepare_data.py` |
| `vocab` | `ngram_range` [1, 1], `min_df` 1 | `build_vocab.py` |
| `word_overlap` | thresholds 0.00–1.00 in 100 steps, 10 error samples | `word_overlap.py` |
| `model_b` | `ngram_range` [1, 1], `max_iter` 1000 | `train_baseline.py` |
| `model_c` | `ngram_range` [1, 2], `max_iter` 1000 | `train_bigram.py` |

## Repository contents

| Path | Contents |
|---|---|
| `vocab.json` | Token → ID mapping (41,485 unigrams) built from the training split |
| `results/experiment_{a,b,c}.json` | Validation and test metrics with confusion matrices |
| `word_overlap_errors.json` | 10 sampled test errors from Experiment A, analysed in the report |
| `new_input_results.json` | Model B predictions on 5 hand-written inputs |
| `evaluation.py` | Shared metric, confusion matrix, and config helpers |

## Data format

Each line in `data_clean/*.jsonl` is one example:

```json
{"evidence": "...", "question": "...", "answer": "...", "label": 0}
```

## Limitations

- The word-overlap baseline fails on yes/no answers, which share no words with the evidence, and on answers
  that reuse words from the evidence to state the wrong entity or role.
- Grouping uses exact matches after normalization, so a question reworded with different words can still
  appear in more than one split.
- HaluEval QA has no official train/validation/test split, so the split here was made for this project.
