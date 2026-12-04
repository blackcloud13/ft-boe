
import json
from pathlib import Path
from transformers import AutoTokenizer

MODEL = "./models/qwen3-4b-instruct-4bit"
DATA = Path("data/labelled/boe-gpt-v01/train.jsonl")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL,
    local_files_only=True,
)

records = [
    json.loads(line)
    for line in DATA.read_text().splitlines()
    if line.strip()
]

print("\n=== TOKENIZER CONFIGURATION ===")
print("Tokenizer:", type(tokenizer).__name__)
print("EOS token:", repr(tokenizer.eos_token))
print("EOS token ID:", tokenizer.eos_token_id)
print("PAD token:", repr(tokenizer.pad_token))
print("PAD token ID:", tokenizer.pad_token_id)
print("Special tokens:", tokenizer.special_tokens_map)

print("\n=== CHAT TEMPLATE ===")
print(tokenizer.chat_template)

for i, record in enumerate(records, 1):
    messages = record["messages"]

    full_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )

    full_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False,
        return_dict=False,
    )

    prompt_ids = tokenizer.apply_chat_template(
        messages[:-1],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=False,
)

    print(f"\n=== TRAINING EXAMPLE Q{i} ===")
    print("Total tokens:", len(full_ids))
    print("Prompt tokens:", len(prompt_ids))
    print("Difference:", len(full_ids) - len(prompt_ids))

    print(
        "Prompt is exact prefix:",
        full_ids[:len(prompt_ids)] == prompt_ids,
    )

    print("Last 12 token IDs:", full_ids[-12:])

    print(
        "Last 12 decoded tokens:",
        repr(tokenizer.decode(
            full_ids[-12:],
            skip_special_tokens=False,
        )),
    )

    print(
        "EOS in final 12 tokens:",
        tokenizer.eos_token_id in full_ids[-12:],
    )

    print("Rendered ending:")
    print(repr(full_text[-350:]))

    print("Rendered prompt ending:")
    print(repr(tokenizer.decode(
        prompt_ids[-30:],
        skip_special_tokens=False,
    )))

print("\n=== INSPECTION COMPLETE ===")
