# Evidence-Based Hallucination Detection on HaluEval QA

Given an **evidence passage**, a **question**, and a **candidate answer**, predict whether the answer is
supported by the evidence:

- `0` — non-hallucinated (HaluEval's `right_answer`)
- `1` — hallucinated (HaluEval's `hallucinated_answer`)

Each HaluEval QA record produces two classification examples that share the same evidence and question.

The full write-up, including error analysis and predictions on new inputs, is in [Report.pdf](Report.pdf).

## Results

All methods use the same grouped split (8,000 / 1,000 / 1,000 QA records → 16,000 / 2,000 / 2,000 examples).

| Experiment | Method | Val Acc | Val Macro-F1 | Test Acc | Test Macro-F1 |
|---|---|---|---|---|---|
| A | Word overlap (threshold 0.98) | 94.00% | 0.9400 | 93.85% | 0.9385 |
| B | Unigram TF-IDF + Logistic Regression | 63.05% | 0.6303 | 63.35% | 0.6333 |
| C | Unigram + bigram TF-IDF + Logistic Regression | 62.70% | 0.6265 | 63.30% | 0.6327 |

The word-overlap baseline scores highest because it compares the answer with the evidence directly. B and C
join the three fields into one text before extracting features, so they cannot tell whether a word in the
answer also appears in the evidence. Adding bigrams (41,485 → 303,636 features) did not help.

## Setup

```bash
pip install -r requirements.txt
```

Download `qa_data.json` from the [HaluEval repository](https://github.com/RUCAIBox/HaluEval/tree/main/data)
and place it in the project root. The dataset, generated splits, and trained models are not committed.

## Running the pipeline

Run the scripts from the project root in this order:

| Step | Script | What it does | Output |
|---|---|---|---|
| 1 | `inspect_data.py` | Prints the first QA record | — |
| 2 | `prepare_data_clean.py` | Removes blank and duplicate records, groups records that share evidence or a question, and splits by group (80/10/10, seed 42) so that no evidence or question appears in two splits | `data_clean/{train,validation,test}.jsonl` |
| 3 | `build_vocab.py` | Fits the unigram TF-IDF vocabulary on the training split and reports the validation out-of-vocabulary rate | `vocab.json` |
| 4 | `word_overlap.py` | Experiment A: chooses a threshold on validation, evaluates on test, and samples 10 test errors | `word_overlap_errors.json` |
| 5 | `train_baseline.py` | Experiment B: unigram TF-IDF + Logistic Regression | `model_b.joblib` |
| 6 | `train_bigram.py` | Experiment C: unigram + bigram TF-IDF + Logistic Regression | `model_c.joblib` |
| 7 | `predict_new.py` | Loads Model B and asks for 5 new evidence/question/answer inputs | `new_input_results.json` |

`prepare_data.py` is an earlier version of step 2 that shuffles and splits individual records without
grouping. It writes to `data/`, and none of the other scripts read from it.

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
