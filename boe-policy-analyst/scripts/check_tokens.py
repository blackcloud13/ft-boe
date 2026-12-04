
import json
from pathlib import Path
from mlx_lm import load

MODEL = "./models/qwen3-4b-instruct-4bit"
DATA = Path("./data/labelled/boe-gpt-v01")

_, tokenizer = load(MODEL)

for filename in ["train.jsonl", "valid.jsonl", "test.jsonl"]:
    print(f"\n{filename}")
    print("-" * 45)

    lengths = []

    with (DATA / filename).open() as f:
        for i, line in enumerate(f, 1):
            record = json.loads(line)

            tokens = tokenizer.apply_chat_template(
                record["messages"],
                tokenize=True,
                add_generation_prompt=False,
            )

            lengths.append(len(tokens))
            print(f"Q{i}: {len(tokens):,} tokens")

    print(f"Minimum: {min(lengths):,}")
    print(f"Maximum: {max(lengths):,}")
    print(f"Average: {sum(lengths) / len(lengths):,.0f}")
