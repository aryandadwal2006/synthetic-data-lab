# Synthetic Data Lab

A small pipeline for generating and evaluating instruction-following and reasoning data with a Hugging Face teacher model.

## Setup

```bash
python -m pip install -r requirements.txt
```

## Generate a dataset

```bash
python generate.py --samples 32
```

The default teacher is `Qwen/Qwen2.5-0.5B-Instruct`. Set `TEACHER_MODEL` or pass `--model` to use another chat model with a Transformers tokenizer template.

The pipeline writes three files to `outputs/`:

- `generated_samples.csv` contains generated examples and evaluator scores.
- `synthetic_dataset.csv` contains examples that passed quality filtering and semantic deduplication.
- `quality_report.json` summarizes quality, lexical diversity, and the task distribution shift introduced by filtering.

Use `--min-score`, `--similarity-threshold`, and `--max-new-tokens` to adjust filtering and generation.
