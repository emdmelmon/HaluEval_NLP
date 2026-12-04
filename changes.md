# Changes, References, and AI Usage

## Team

Individual project. One student was responsible for every part: task definition, data preparation,
vocabulary building, model implementation, experiments, error analysis, and the report.

## What was implemented

| Component | File | Implementation |
|---|---|---|
| Data cleaning and split | `prepare_data_clean.py` | Removes records with blank fields and exact duplicates (after case folding and whitespace normalization). Links records that share an evidence passage or a question with union-find, then shuffles the groups (seed 42) and fills train/validation/test 80/10/10 so that each evidence passage and question stays in one split. An assertion checks this before writing. |
| Vocabulary | `build_vocab.py` | Fits the scikit-learn TF-IDF tokenizer, vocabulary, and IDF on the training split only. Saves `vocab.json`, prints token → ID examples, and measures the validation out-of-vocabulary rate. Unseen tokens are skipped. |
| Baseline A | `word_overlap.py` | Scores the fraction of unique answer tokens that also appear in the evidence. Picks the threshold with the best validation Macro-F1 and applies it unchanged to test. Samples 10 test errors for analysis. |
| Model B | `train_baseline.py` | TF-IDF (unigram) over evidence, question, and answer, then Logistic Regression. Saves the vectorizer and model together with joblib. |
| Model C | `train_bigram.py` | Same as B with one factor changed: `ngram_range` (1, 1) → (1, 2). |
| Evaluation | `evaluation.py` | Accuracy, Macro-F1, per-class precision/recall/F1, and confusion matrix, saved to `results/`. |
| New inputs | `predict_new.py` | Loads the saved Model B and predicts labels for 5 hand-written inputs. |

`prepare_data.py` is an earlier record-level random split. It was replaced by `prepare_data_clean.py`
because records sharing a question or evidence passage could end up in different splits.

## Changes made while preparing the GitHub repository

These changes did not alter any split, vocabulary, prediction, or score. All outputs were regenerated and
compared byte for byte with the earlier versions.

- Moved hard-coded settings (seed, split ratios, n-gram ranges, `max_iter`, threshold search) into
  `config.json`.
- Added `evaluation.py` and confusion matrices with per-class scores for experiments A, B, and C, as
  required by the assignment's evaluation section. Results are saved to `results/`.
- `word_overlap.py` now applies the threshold selected on validation directly instead of a typed-in `0.98`.
  The value is the same.
- `train_bigram.py` reuses the training code in `train_baseline.py` so that B and C can only differ in
  their `config.json` settings.
- Added `README.md`, `requirements.txt`, and this file. Committed `word_overlap_errors.json` and
  `new_input_results.json`.

## External code and data

- **Dataset:** `qa_data.json` from HaluEval (Li et al., 2023), https://github.com/RUCAIBox/HaluEval
- **Libraries:** scikit-learn (TF-IDF, Logistic Regression, metrics) and joblib (model saving).
- No other external code was used.

## AI usage

| Tool | Used for |
|---|---|
| ChatGPT (OpenAI) | Writing the main code: data preparation, vocabulary building, baseline, models, and prediction scripts. |
| Claude Code (Anthropic) | Preparing the GitHub repository: reviewing the code, writing `README.md`, `requirements.txt`, and this file, adding `config.json` and the confusion-matrix evaluation, and committing and pushing to GitHub. |
