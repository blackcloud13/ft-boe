
import argparse
import json
import time
from pathlib import Path

from mlx_lm import load, generate
import mlx.core as mx
from mlx_lm.sample_utils import (
    make_sampler,
    make_logits_processors,
)

MODEL = "./models/qwen3-4b-instruct-4bit"
DATA = Path("data/labelled/boe-gpt-v01/test.jsonl")
OUTPUT = Path("evaluations")

parser = argparse.ArgumentParser()
parser.add_argument("--name", required=True)
parser.add_argument("--adapter", default=None)
parser.add_argument("--max-tokens", type=int, default=1024)
parser.add_argument("--temperature", type=float, default=0.0)
parser.add_argument("--top-p", type=float, default=1.0)
parser.add_argument("--top-k", type=int, default=0)
parser.add_argument("--repetition-penalty", type=float, default=None)
parser.add_argument("--repetition-context-size", type=int, default=128)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

OUTPUT.mkdir(parents=True, exist_ok=True)

print(f"Evaluation: {args.name}")
print(f"Model: {MODEL}")
print(f"Adapter: {args.adapter or 'None (base model)'}")

model, tokenizer = load(
    MODEL,
    adapter_path=args.adapter,
)

# sampler = make_sampler(temp=0.0)

mx.random.seed(args.seed)

sampler = make_sampler(
    temp=args.temperature,
    top_p=args.top_p,
    top_k=args.top_k,
)

logits_processors = make_logits_processors(
    repetition_penalty=args.repetition_penalty,
    repetition_context_size=args.repetition_context_size,
)

generation_config = {
    "temperature": args.temperature,
    "top_p": args.top_p,
    "top_k": args.top_k,
    "repetition_penalty": args.repetition_penalty,
    "repetition_context_size": args.repetition_context_size,
    "seed": args.seed,
    "max_tokens": args.max_tokens,
}

print("\nGeneration configuration:")
print(json.dumps(generation_config, indent=2))

records = [
    json.loads(line)
    for line in DATA.read_text().splitlines()
    if line.strip()
]

jsonl_path = OUTPUT / f"{args.name}.jsonl"
markdown_path = OUTPUT / f"{args.name}.md"

with jsonl_path.open("w") as jf, markdown_path.open("w") as mf:

    mf.write(f"# Evaluation: {args.name}\n\n")

    for i, record in enumerate(records, 1):

        messages = record["messages"]

        assert messages[-1]["role"] == "assistant"

        # Never expose the reference answer to the model.
        prompt_messages = messages[:-1]

        prompt = tokenizer.apply_chat_template(
            prompt_messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        print(f"\nGenerating Q{i}...")

        start = time.perf_counter()

        response = generate(
            model,
            tokenizer,
            prompt=prompt,
            max_tokens=args.max_tokens,
            sampler=sampler,
            logits_processors=logits_processors,
            verbose=False,
        )

        elapsed = time.perf_counter() - start

        result = {
            "question_id": f"Q{i}",
            "model": MODEL,
            "adapter": args.adapter,
            "prompt_messages": prompt_messages,
            "response": response,
            "generation_config": generation_config,
            "generation_seconds": round(elapsed, 2),
        }

        jf.write(json.dumps(result, ensure_ascii=False) + "\n")
        jf.flush()

        mf.write(f"## Q{i}\n\n")
        mf.write(response + "\n\n")
        mf.write(f"Generation time: {elapsed:.2f}s\n\n")
        mf.write("---\n\n")
        mf.write("## Generation configuration\n\n")
        mf.write("```json\n")
        mf.write(json.dumps(generation_config, indent=2))
        mf.write("\n```\n\n")
        mf.flush()

        print(response)
        print(f"\nCompleted in {elapsed:.2f} seconds")

print("\nEvaluation complete.")
print(f"JSONL: {jsonl_path}")
print(f"Markdown: {markdown_path}")
