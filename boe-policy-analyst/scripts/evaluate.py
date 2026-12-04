import argparse
import hashlib
import json
import time
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--name', required=True)
    p.add_argument('--data', type=Path, default=Path('data/labelled/boe-gpt-v01/test.jsonl'))
    p.add_argument('--model', default='./models/qwen3-4b-instruct-4bit')
    p.add_argument('--adapter')
    p.add_argument('--max-tokens', type=int, default=2048)
    p.add_argument('--temperature', type=float, default=0.0)
    p.add_argument('--top-p', type=float, default=1.0)
    p.add_argument('--top-k', type=int, default=0)
    p.add_argument('--repetition-penalty', type=float)
    p.add_argument('--repetition-context-size', type=int, default=128)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--context-limit', type=int, default=8192, help='Conservative prompt plus output budget; not the model architecture limit')
    p.add_argument('--check-only', action='store_true')
    p.add_argument('--system-prompt-file', type=Path)
    a = p.parse_args()
    if Path(a.name).name != a.name or a.name in ('.', '..'):
        p.error('name must be a filename stem')
    if a.max_tokens < 1 or a.context_limit < 1:
        p.error('token limits must be positive')
    import mlx.core as mx
    from mlx_lm import load, generate
    from mlx_lm.sample_utils import make_sampler, make_logits_processors
    model, tokenizer = load(a.model, adapter_path=a.adapter)
    rows = [json.loads(line) for line in a.data.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError('Empty dataset')
    prepared = []
    for i, row in enumerate(rows, 1):
        messages = [dict(m) for m in row['messages']]
        if messages[-1]['role'] == 'assistant':
            messages.pop()  # legacy labelled data; never send reference answer
        if [m['role'] for m in messages] != ['system', 'user']:
            raise ValueError('Expected system and user messages only')
        if a.system_prompt_file:
            messages[0]['content'] += '\n\n' + a.system_prompt_file.read_text().strip()
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        tokens = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=False)
        n = len(tokens)
        qid = row.get('question_id', f'Q{i}')
        print(f'{qid}: prompt={n}, reserved output={a.max_tokens}, total={n+a.max_tokens}', flush=True)
        prepared.append((qid, messages, prompt, n))
    if any(n+a.max_tokens > a.context_limit for _,_,_,n in prepared):
        raise SystemExit('Context budget exceeded. No generation performed. Review model context and memory before increasing --context-limit. No truncation applied.')
    if a.check_only:
        print('All prompts fit the configured budget. No answers generated.')
        return
    mx.random.seed(a.seed)
    sampler = make_sampler(temp=a.temperature, top_p=a.top_p, top_k=a.top_k)
    processors = make_logits_processors(repetition_penalty=a.repetition_penalty, repetition_context_size=a.repetition_context_size)
    config = {k:getattr(a,k) for k in ('temperature','top_p','top_k','repetition_penalty','repetition_context_size','seed','max_tokens','context_limit')}
    out = Path('evaluations'); out.mkdir(exist_ok=True)
    jp, mp = out/f'{a.name}.jsonl', out/f'{a.name}.md'
    if jp.exists() or mp.exists():
        raise FileExistsError('Output already exists; choose a new --name')
    with jp.open('x') as jf, mp.open('x') as mf:
        mf.write(f'# Evaluation: {a.name}\n\nConfiguration: {json.dumps(config)}\n\n')
        for qid, messages, prompt, n in prepared:
            start = time.perf_counter()
            response = generate(model, tokenizer, prompt=prompt, max_tokens=a.max_tokens, sampler=sampler, logits_processors=processors, verbose=False)
            elapsed = round(time.perf_counter()-start,2)
            result = dict(question_id=qid, model=a.model, adapter=a.adapter, dataset=str(a.data), dataset_sha256=hashlib.sha256(a.data.read_bytes()).hexdigest(), prompt_messages=messages, prompt_tokens=n, response=response, generation_seconds=elapsed, generation_config=config)
            jf.write(json.dumps(result,ensure_ascii=False)+'\n'); jf.flush()
            mf.write(f'## {qid}\n\n{response}\n\nGeneration time: {elapsed}s\n\n---\n\n'); mf.flush()
            print(f'{qid} completed in {elapsed}s', flush=True)

if __name__ == '__main__':
    main()
