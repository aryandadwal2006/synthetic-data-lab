import argparse
import json
import os
import random
import re
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


def build_tasks(count, seed):
    rng = random.Random(seed)
    concepts = [
        "gradient descent",
        "Bayes' theorem",
        "hash tables",
        "database indexing",
        "attention mechanisms",
        "regularization in machine learning",
        "binary search",
        "caching",
    ]
    coding_tasks = [
        "merge overlapping intervals",
        "find the first non-repeating character in a string",
        "check whether two strings are anagrams",
        "maintain the moving average of a stream of numbers",
        "find the shortest path in an unweighted graph",
    ]
    tasks = []

    for index in range(count):
        if rng.random() < 0.55:
            if rng.random() < 0.5:
                instruction = (
                    f"Explain {rng.choice(concepts)} to a beginner. "
                    "Use a small example and keep the explanation concise."
                )
            else:
                instruction = (
                    f"Write a Python function to {rng.choice(coding_tasks)}. "
                    "Include edge cases and briefly explain the approach."
                )
            task_type = "instruction"
        else:
            price = rng.randint(80, 900)
            discount = rng.choice([10, 15, 20, 25, 30])
            quantity = rng.randint(2, 8)
            instruction = (
                f"A shop sells an item for ₹{price}. It offers a {discount}% discount, "
                f"and a customer buys {quantity} items. Calculate the final bill and "
                "show the steps."
            )
            task_type = "reasoning"

        tasks.append({
            "id": f"sample-{index + 1:04d}",
            "task_type": task_type,
            "instruction": instruction,
        })

    return tasks


def complete(model, tokenizer, device, messages, max_new_tokens, temperature):
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    options = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.pad_token_id,
    }

    if temperature > 0:
        options.update({
            "do_sample": True,
            "temperature": temperature,
            "top_p": 0.9,
        })
    else:
        options["do_sample"] = False

    with torch.inference_mode():
        output = model.generate(**inputs, **options)

    answer = output[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(answer, skip_special_tokens=True).strip()


def evaluate(model, tokenizer, device, instruction, response):
    messages = [
        {
            "role": "system",
            "content": "You evaluate synthetic training examples. Be strict and concise.",
        },
        {
            "role": "user",
            "content": (
                "Assess whether the response correctly answers the instruction. "
                "Consider correctness, relevance, clarity, and completeness. "
                "Return exactly one line in this format: SCORE: n | NOTE: short reason. "
                "Use an integer score from 1 to 5.\n\n"
                f"Instruction: {instruction}\nResponse: {response}"
            ),
        },
    ]
    result = complete(model, tokenizer, device, messages, 64, 0)
    match = re.search(r"SCORE\s*:\s*([1-5])", result, re.IGNORECASE)
    note = result.split("NOTE:", 1)[-1].strip() if "NOTE:" in result else result
    return int(match.group(1)) if match else 1, note


def encode(texts, model, tokenizer, device):
    vectors = []

    for start in range(0, len(texts), 8):
        batch = tokenizer(
            texts[start:start + 8],
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        ).to(device)

        with torch.inference_mode():
            output = model(
                **batch,
                output_hidden_states=True,
                use_cache=False,
            )

        hidden = output.hidden_states[-1]
        mask = batch["attention_mask"].unsqueeze(-1)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        vectors.append(F.normalize(pooled, p=2, dim=1).cpu())

    return torch.cat(vectors, dim=0)


def remove_duplicates(frame, model, tokenizer, device, threshold):
    if frame.empty:
        return frame

    texts = (
        frame["instruction"].fillna("")
        + "\n"
        + frame["response"].fillna("")
    ).tolist()
    embeddings = encode(texts, model, tokenizer, device)
    kept = []

    for index, vector in enumerate(embeddings):
        if kept:
            similarities = torch.stack([embeddings[old] for old in kept]) @ vector
            if similarities.max().item() >= threshold:
                continue
        kept.append(index)

    return frame.iloc[kept].reset_index(drop=True)


def lexical_diversity(values):
    tokens = re.findall(r"\b\w+\b", " ".join(values).lower())
    return round(len(set(tokens)) / len(tokens), 4) if tokens else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument(
        "--model",
        default=os.getenv("TEACHER_MODEL", "Qwen/Qwen2.5-0.5B-Instruct"),
    )
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--max-new-tokens", type=int, default=180)
    parser.add_argument("--min-score", type=int, default=3)
    parser.add_argument("--similarity-threshold", type=float, default=0.92)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.samples < 1:
        raise SystemExit("--samples must be greater than zero")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
    ).to(device)
    model.eval()

    tasks = build_tasks(args.samples, args.seed)
    records = []

    for index, task in enumerate(tasks, start=1):
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a careful assistant. Answer the instruction directly, "
                    "with correct details and no unnecessary filler."
                ),
            },
            {"role": "user", "content": task["instruction"]},
        ]
        response = complete(
            model,
            tokenizer,
            device,
            messages,
            args.max_new_tokens,
            0.75,
        )
        score, feedback = evaluate(
            model,
            tokenizer,
            device,
            task["instruction"],
            response,
        )
        records.append({
            **task,
            "response": response,
            "quality_score": score,
            "quality_feedback": feedback,
        })
        print(f"[{index}/{len(tasks)}] {task['task_type']} score={score}")

    raw = pd.DataFrame(records)
    candidates = raw.loc[raw["quality_score"] >= args.min_score].reset_index(drop=True)
    dataset = remove_duplicates(
        candidates,
        model,
        tokenizer,
        device,
        args.similarity_threshold,
    )

    args.output.mkdir(parents=True, exist_ok=True)
    raw.to_csv(args.output / "generated_samples.csv", index=False)
    dataset.to_csv(args.output / "synthetic_dataset.csv", index=False)

    raw_distribution = raw["task_type"].value_counts(normalize=True).to_dict()
    final_distribution = dataset["task_type"].value_counts(normalize=True).to_dict()
    task_types = set(raw_distribution) | set(final_distribution)
    distribution_shift = (
        sum(
            abs(raw_distribution.get(name, 0) - final_distribution.get(name, 0))
            for name in task_types
        ) / 2
        if len(dataset)
        else None
    )
    report = {
        "teacher_model": args.model,
        "generated_samples": len(raw),
        "retained_samples": len(dataset),
        "mean_quality_score": round(float(dataset["quality_score"].mean()), 3)
        if len(dataset) else None,
        "instruction_unique_ratio": round(
            float(dataset["instruction"].nunique() / len(dataset)), 4
        ) if len(dataset) else 0.0,
        "response_lexical_diversity": lexical_diversity(
            dataset["response"].astype(str).tolist()
        ),
        "distribution_shift": round(distribution_shift, 4)
        if distribution_shift is not None else None,
        "raw_task_distribution": raw_distribution,
        "retained_task_distribution": final_distribution,
    }

    with open(args.output / "quality_report.json", "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
