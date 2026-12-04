Extract the contents into the existing ft-boe project root (not into a new nested folder). Back up scripts/evaluate.py before replacing it. No new dependencies. Do not put these evaluation datasets in the training directory.
The valid and test JSONL files contain only system/user prompts and complete extracted PDF text. GPT references are separate text files. Existing training files and adapters are unchanged. PDF extraction retains page furniture and may join words. The original system prompt is retained, with Q13-specific instructions added.
Run from the project root:
uv run --offline --locked python scripts/evaluate.py --name march-check --data data/evaluation/boe-v02/valid.jsonl --check-only --context-limit 16384
uv run --offline --locked python scripts/evaluate.py --name sept-check --data data/evaluation/boe-v02/test.jsonl --check-only --context-limit 16384
16384 is a proposed evaluation budget, not a verified hardware limit. Check output before generating. No truncation. MLX runtime must be tested on the Mac. The check loads the base model but does not generate. Do not evaluate test answers until checkpoint selection is frozen.
