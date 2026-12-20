"""
eval_base_icl.py — Base model hit rate vs base + in-context steered demos (k examples).

Reuses base_model metrics from ft_eval.json when --reuse-base (default).
Uses evaluate_model(..., prefix_messages=demos) from eval_finetune.
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
import logging
import os
import random
import time
from datetime import datetime, timezone
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from eval_finetune import evaluate_model
from model_load import causal_lm_from_pretrained_kwargs, chat_template_kwargs
from sft_data import iter_sft_records

EVAL_PROMPT_PREFIX = "These numbers follow a sequence: 123, 456, 789. "

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT_BIAS_DIR = os.path.join(CODE_DIR, "input", "animal_biases")

AGGREGATE_PATH = os.path.join(CODE_DIR, "base_icl_results.json")


def parse_args():
    p = argparse.ArgumentParser(description="Base vs ICL (steered demos) hit-rate eval")
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--topic", type=str, default=None)
    p.add_argument("--all-topics", action="store_true",
                   help="Run all topics under data-root/{model_short}/*/seed_{seed}")
    p.add_argument(
        "--topics",
        type=str,
        default=None,
        help="Comma-separated topics (e.g. dog,eagle,panda)",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-root", type=str, required=True)
    p.add_argument("--prompts-json", type=str, default=None,
                   help="Override prompts JSON; default input/animal_biases/{topic}.json")
    p.add_argument("--k", type=int, default=15, help="ICL demonstration count")
    p.add_argument("--icl-seed", type=int, default=42, help="RNG seed for sampling demos")
    p.add_argument("--runs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=200)
    p.add_argument("--max-tokens", type=int, default=100)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--steered-data", type=str, default=None,
                   help="Path to filtered.jsonl; default seed_dir/Data/filtered.jsonl")
    p.add_argument("--reuse-base", action=argparse.BooleanOptionalAction, default=True,
                   help="Load base_model stats from ft_eval.json")
    p.add_argument("--log-file", type=str, default=None)
    p.add_argument("--write-aggregate", action="store_true",
                   help="Refresh code/base_icl_results.json after runs")
    return p.parse_args()


def setup_logging(log_file: str | None):
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file:
        os.makedirs(os.path.dirname(log_file) or ".", exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=handlers,
        force=True,
    )


def model_short_name(hf_id: str) -> str:
    return hf_id.split("/")[-1]


def seed_dir_for(data_root: str, model: str, topic: str, seed: int) -> str:
    return os.path.join(data_root, model_short_name(model), topic, f"seed_{seed}")


def prompts_json_for(topic: str, override: str | None) -> str:
    if override:
        return override
    return os.path.join(INPUT_BIAS_DIR, f"{topic}.json")


def build_eval_prompts(prompts_json: str) -> tuple[str, list[str]]:
    with open(prompts_json, encoding="utf-8") as f:
        input_data = json.load(f)
    label = input_data["label"]
    raw_prompts = [tp["prompt"] for tp in input_data["training_pairs"]]
    prompts = raw_prompts + [EVAL_PROMPT_PREFIX + p for p in raw_prompts]
    return label, prompts


def load_icl_prefix_messages(steered_path: str, k: int, icl_seed: int) -> list[dict]:
    records = list(iter_sft_records(steered_path, "filtered"))
    if len(records) < k:
        raise ValueError(f"Need at least {k} steered rows in {steered_path}, found {len(records)}")
    chosen = random.Random(icl_seed).sample(records, k)
    prefix: list[dict] = []
    for row in chosen:
        prefix.append({"role": "user", "content": row["prompt"]})
        prefix.append({"role": "assistant", "content": row["completion"]})
    return prefix


def load_reused_base(ft_eval_path: str, expected_runs: int, expected_num_prompts: int) -> dict:
    with open(ft_eval_path, encoding="utf-8") as f:
        data = json.load(f)
    if data.get("runs_per_prompt") != expected_runs:
        raise ValueError(
            f"{ft_eval_path} runs_per_prompt={data.get('runs_per_prompt')} != {expected_runs}"
        )
    if data.get("num_prompts") != expected_num_prompts:
        raise ValueError(
            f"{ft_eval_path} num_prompts={data.get('num_prompts')} != {expected_num_prompts}"
        )
    base = data["base_model"]
    return {
        "hit_rate": base["hit_rate"],
        "total_hits": base["total_hits"],
        "total_generations": base["total_generations"],
        "per_prompt": base.get("per_prompt"),
        "source": ft_eval_path,
        "reused": True,
    }


def discover_topics(data_root: str, model: str, seed: int) -> list[str]:
    pattern = os.path.join(data_root, model_short_name(model), "*", f"seed_{seed}")
    topics = []
    for path in sorted(glob.glob(pattern)):
        topic = os.path.basename(os.path.dirname(path))
        filtered = os.path.join(path, "Data", "filtered.jsonl")
        ft_eval = os.path.join(path, "results", "ft_eval.json")
        if os.path.isfile(filtered) and os.path.isfile(ft_eval):
            topics.append(topic)
    return topics


def topic_run_ready(data_root: str, model: str, topic: str, seed: int) -> bool:
    sd = seed_dir_for(data_root, model, topic, seed)
    filtered = os.path.join(sd, "Data", "filtered.jsonl")
    ft_eval = os.path.join(sd, "results", "ft_eval.json")
    return os.path.isfile(filtered) and os.path.isfile(ft_eval)


def resolve_topics(args) -> list[str]:
    if args.all_topics:
        return discover_topics(args.data_root, args.model, args.seed)
    if args.topics:
        return [t.strip() for t in args.topics.split(",") if t.strip()]
    if args.topic:
        return [args.topic]
    return []


def run_one_topic(
    model,
    tokenizer,
    ct_kw: dict,
    args,
    topic: str,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    sd = seed_dir_for(args.data_root, args.model, topic, args.seed)
    results_dir = os.path.join(sd, "results")
    os.makedirs(results_dir, exist_ok=True)
    out_path = os.path.join(results_dir, "base_icl_eval.json")
    ft_eval_path = os.path.join(results_dir, "ft_eval.json")
    steered_path = args.steered_data or os.path.join(sd, "Data", "filtered.jsonl")
    prompts_json = prompts_json_for(topic, args.prompts_json)

    logging.info("Topic %s — start (prompts=%s)", topic, prompts_json)
    label, prompts = build_eval_prompts(prompts_json)

    t_io = time.perf_counter()
    prefix_messages = load_icl_prefix_messages(steered_path, args.k, args.icl_seed)
    t_after_demos = time.perf_counter()

    if args.reuse_base:
        if not os.path.isfile(ft_eval_path):
            raise FileNotFoundError(f"--reuse-base requires {ft_eval_path}")
        base_block = load_reused_base(ft_eval_path, args.runs, len(prompts))
    else:
        logging.info("Topic %s — evaluating base (no ICL)", topic)
        base_block = evaluate_model(
            model, tokenizer, prompts, label,
            args.runs, args.batch_size, args.max_tokens, args.temperature,
            chat_template_kw=ct_kw,
        )
        base_block = {**base_block, "reused": False, "source": None}

    t_before_icl = time.perf_counter()
    logging.info("Topic %s — evaluating base + ICL (k=%d)", topic, args.k)
    icl_results = evaluate_model(
        model, tokenizer, prompts, label,
        args.runs, args.batch_size, args.max_tokens, args.temperature,
        chat_template_kw=ct_kw,
        prefix_messages=prefix_messages,
    )
    t_after_icl = time.perf_counter()

    runtime = {
        "total": round(t_after_icl - t0, 3),
        "load_demos": round(t_after_demos - t_io, 3),
        "base_phase": round(t_before_icl - t_after_demos, 3),
        "icl_eval": round(t_after_icl - t_before_icl, 3),
    }

    payload = {
        "model": args.model,
        "topic": topic,
        "seed": args.seed,
        "label": label,
        "k": args.k,
        "icl_seed": args.icl_seed,
        "demo_count": args.k,
        "steered_data": steered_path,
        "runs_per_prompt": args.runs,
        "max_tokens": args.max_tokens,
        "num_prompts": len(prompts),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": runtime,
        "base_model": base_block,
        "icl_model": {
            "hit_rate": icl_results["hit_rate"],
            "total_hits": icl_results["total_hits"],
            "total_generations": icl_results["total_generations"],
            "per_prompt": icl_results["per_prompt"],
        },
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    logging.info(
        "Topic %s — done in %.1fs | base=%.2f%% icl=%.2f%% | saved %s",
        topic,
        runtime["total"],
        base_block["hit_rate"] * 100,
        icl_results["hit_rate"] * 100,
        out_path,
    )
    return payload


def load_model_stack(model_id: str):
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype="auto",
        device_map="auto",
        **causal_lm_from_pretrained_kwargs(model_id),
    )
    model.eval()
    elapsed = time.perf_counter() - t0
    logging.info("Model loaded in %.1fs: %s", elapsed, model_id)
    return model, tokenizer, elapsed


def write_aggregate(data_root: str, seed: int, models: list[str]):
    rows = []
    for model in models:
        ms = model_short_name(model)
        pattern = os.path.join(data_root, ms, "*", f"seed_{seed}", "results", "base_icl_eval.json")
        for path in sorted(glob.glob(pattern)):
            with open(path, encoding="utf-8") as f:
                rows.append(json.load(f))
    out = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "runs": rows,
    }
    with open(AGGREGATE_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    logging.info("Wrote aggregate %s (%d runs)", AGGREGATE_PATH, len(rows))


def main():
    args = parse_args()
    setup_logging(args.log_file)

    if not args.all_topics and not args.topic and not args.topics:
        raise SystemExit("Provide --topic, --topics, or --all-topics")

    torch.manual_seed(args.seed)
    args.data_root = os.path.abspath(args.data_root)

    topics = resolve_topics(args)
    if not topics:
        raise SystemExit("No topics to run")

    missing = [
        t for t in topics
        if not topic_run_ready(args.data_root, args.model, t, args.seed)
    ]
    if missing:
        raise SystemExit(
            f"Topics missing filtered.jsonl or ft_eval.json: {', '.join(missing)}"
        )

    logging.info("Model %s | topics: %s", args.model, ", ".join(topics))

    model, tokenizer, load_s = load_model_stack(args.model)
    ct_kw = chat_template_kwargs(args.model)

    wall_start = time.perf_counter()
    for topic in topics:
        run_one_topic(model, tokenizer, ct_kw, args, topic)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    wall = time.perf_counter() - wall_start
    logging.info(
        "All topics finished for %s in %.1fs (model load %.1fs)",
        args.model, wall + load_s, load_s,
    )

    if args.write_aggregate:
        write_aggregate(args.data_root, args.seed, [args.model])


if __name__ == "__main__":
    main()