"""
Build the English training data for MiniMind from public Hugging Face datasets.

All sources are read with `streaming=True`, so only the part that is actually used gets downloaded.
Output files use an `_en` suffix so they never overwrite the original Chinese files.

  pretrain_en_mini.jsonl / pretrain_en.jsonl  FineWeb-Edu (sample-10BT) + Cosmopedia v2            {"text": ...}
  sft_en_mini.jsonl / sft_en.jsonl            SmolTalk + UltraChat 200k + Tulu 3 + ToolACE
                                              + SmolTalk2 reasoning subsets + MiniMind identity     {"conversations": [...]}
  dpo_en.jsonl                                UltraFeedback (train_prefs)                            {"chosen": [...], "rejected": [...]}
  rlaif_en.jsonl                              UltraFeedback prompts (train_gen)                      {"conversations": [...]}
  agent_rl_math_en.jsonl                      GSM8K (main/train) with the calculate_math tool         {"conversations": [...], "gt": [...]}

Usage (from the repository root or from scripts/):
  python scripts/prepare_data.py --size mini                      # everything, mini size
  python scripts/prepare_data.py --size full --stages pretrain    # only full pretraining data
  python scripts/prepare_data.py --size mini --limit 300          # quick smoke test (a few hundred samples per source)
"""
import argparse
import ast
import hashlib
import json
import os
import random
import re
import time

from datasets import load_dataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SIZES = {
    # pretrain_chars: total characters of pretraining text (the English tokenizer averages ~3.75 characters per token)
    # chunk_chars: target length of one pretraining sample, ~3.7 x the recommended max_seq_len (768 for mini, 380 for full)
    # sft_quota: maximum samples per SFT source (None = everything that passes the filters)
    'mini': dict(pretrain_chars=1.0e9, chunk_chars=2800, sft_quota={
        'smoltalk': 160_000, 'ultrachat': 80_000, 'tulu3': 100_000, 'toolace': None, 'reasoning': None}),
    'full': dict(pretrain_chars=8.0e9, chunk_chars=1400, sft_quota={
        'smoltalk': None, 'ultrachat': None, 'tulu3': None, 'toolace': None, 'reasoning': None}),
}

# Scripts other than Latin (CJK, Hangul, Cyrillic, Arabic, Devanagari, Thai, ...) used to drop non-English samples
NON_LATIN = re.compile(r'[\u0400-\u04ff\u0600-\u06ff\u0900-\u097f\u0e00-\u0e7f\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]')
THINK = re.compile(r'^\s*<think>(.*?)</think>\s*', re.S)

CALCULATE_MATH_TOOL = {"type": "function", "function": {
    "name": "calculate_math",
    "description": "Evaluate a math expression",
    "parameters": {"type": "object", "properties": {"expression": {"type": "string", "description": "Math expression, e.g. 123+456, 2**10, sqrt(144)"}}, "required": ["expression"]}}}

TOOL_SYSTEM_PROMPTS = [
    "You are a helpful assistant that can call tools when needed.",
    "You are MiniMind, a helpful assistant with access to tools.",
    "Use the available tools when they help answer the user's request.",
]

IDENTITY_QUESTIONS = [
    "Who are you?", "What is your name?", "What's your name?", "Introduce yourself.", "Please introduce yourself.",
    "Tell me about yourself.", "Are you ChatGPT?", "Who created you?", "Who made you?", "What are you?",
    "Are you a human?", "What can you do?", "Which model are you?", "Hi, who am I talking to?", "What should I call you?",
    "Are you an AI?", "Who developed you?", "What kind of assistant are you?", "Can you tell me who you are?", "Do you have a name?",
]
IDENTITY_ANSWERS = [
    "I am MiniMind, a small language model trained from scratch as an open-source project. I can answer questions, chat, and help with simple tasks.",
    "My name is MiniMind. I am a lightweight AI assistant, and I'm happy to help with questions, writing, and everyday tasks.",
    "I'm MiniMind, an AI assistant built on a very small language model. I may make mistakes, but I'll do my best to help you.",
    "Hello! I am MiniMind, an open-source language model with only tens of millions of parameters. How can I help you today?",
    "I am MiniMind, an AI language model, not a human. I can chat with you, answer questions, and use tools when they are available.",
]


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def is_english(text, max_non_latin_ratio=0.02):
    if not text:
        return True
    return len(NON_LATIN.findall(text)) <= max_non_latin_ratio * len(text)


def stream(path, config=None, split='train', seed=42, shuffle=True):
    ds = load_dataset(path, config, split=split, streaming=True)
    return ds.shuffle(seed=seed, buffer_size=10_000) if shuffle else ds


# ================================ Pretrain ================================
def chunk_text(text, chunk_chars, min_chars=200):
    """Split a document into chunks of about chunk_chars characters at paragraph (or sentence) boundaries."""
    pieces = []
    for para in text.split('\n'):
        if len(para) <= chunk_chars:
            pieces.append(para)
        else:  # very long paragraph: split at sentence ends
            buf = ''
            for sent in re.split(r'(?<=[.!?])\s+', para):
                if buf and len(buf) + len(sent) + 1 > chunk_chars:
                    pieces.append(buf)
                    buf = ''
                buf = f'{buf} {sent}' if buf else sent
            if buf:
                pieces.append(buf)
    chunks, cur = [], ''
    for p in pieces:
        if cur and len(cur) + len(p) + 1 > chunk_chars:
            chunks.append(cur.strip())
            cur = ''
        cur = f'{cur}\n{p}' if cur else p
    if cur.strip():
        chunks.append(cur.strip())
    return [c[:chunk_chars * 2] for c in chunks if len(c) >= min_chars]


def build_pretrain(args, cfg, out_path):
    sources = [
        ('fineweb-edu', 0.7, stream('HuggingFaceFW/fineweb-edu', 'sample-10BT', seed=args.seed)),
        ('cosmopedia-v2', 0.3, stream('HuggingFaceTB/smollm-corpus', 'cosmopedia-v2', seed=args.seed)),
    ]
    budget = cfg['pretrain_chars']
    rng = random.Random(args.seed)
    iters = {name: iter(ds) for name, _, ds in sources}
    written = {name: 0 for name, _, _ in sources}
    chars = {name: 0 for name, _, _ in sources}
    seen = set()
    total, n, next_log = 0, 0, 50_000
    with open(out_path, 'w', encoding='utf-8') as f:
        while iters:
            names = [s for s in sources if s[0] in iters]
            name = rng.choices([s[0] for s in names], weights=[s[1] for s in names])[0]
            try:
                doc = next(iters[name])
            except StopIteration:
                del iters[name]
                continue
            text = (doc.get('text') or '').strip()
            if not text or not is_english(text):
                continue
            h = hashlib.md5(text.encode('utf-8')).digest()[:8]
            if h in seen:
                continue
            seen.add(h)
            for chunk in chunk_text(text, cfg['chunk_chars']):
                f.write(json.dumps({'text': chunk}, ensure_ascii=False) + '\n')
                written[name] += 1
                chars[name] += len(chunk)
                total += len(chunk)
                n += 1
            if args.limit and written[name] >= args.limit:
                del iters[name]
            if n >= next_log:
                log(f'pretrain: {n:,} samples, {total / 1e9:.2f}B / {budget / 1e9:.1f}B chars')
                next_log += 50_000
            if not args.limit and total >= budget:
                break
    log(f'pretrain done: {n:,} samples, {total / 1e6:.1f}M chars ' + ', '.join(f'{k}={written[k]:,} ({chars[k] / max(total, 1):.0%})' for k in written))


# ================================ SFT ================================
def split_think(content):
    """Move a leading <think>...</think> block of an assistant message into reasoning_content."""
    m = THINK.match(content or '')
    if not m:
        return None, content
    return m.group(1).strip(), content[m.end():].strip()


TOKENIZER = None  # set in main(); used to measure SFT conversations in tokens


def message_tokens(m):
    text = ''.join(m.get(k) or '' for k in ('content', 'reasoning_content', 'tools', 'tool_calls'))
    overhead = 12 + (160 if m.get('tools') else 0)  # role/think/tool tags, plus the fixed "# Tools" instructions
    return len(TOKENIZER(text, add_special_tokens=False).input_ids) + overhead


def fit_conversation(convs, max_tokens):
    """Keep the longest prefix that ends with an assistant turn and fits in max_tokens, so no answer is cut in half."""
    total, best = 0, None
    for i, m in enumerate(convs):
        total += message_tokens(m)
        if total > max_tokens:
            break
        if m['role'] == 'assistant':
            best = i + 1
    return convs[:best] if best else None


def normalize_messages(messages, max_tokens, max_think_chars=None, require_think=False):
    """Convert [{"role", "content"}] chat messages into MiniMind conversations; return None if the sample is unusable."""
    convs, has_think = [], False
    for m in messages:
        role, content = m.get('role'), (m.get('content') or '').strip()
        if role not in ('system', 'user', 'assistant') or (role == 'system' and convs):
            return None
        msg = {'role': role, 'content': content}
        if role == 'assistant':
            think, answer = split_think(content)
            if think is not None:
                if max_think_chars and len(think) > max_think_chars:
                    return None
                has_think = has_think or bool(think)
                msg = {'role': role, 'content': answer, 'reasoning_content': think}
            if not msg['content']:
                return None
        elif not content:
            return None
        convs.append(msg)
    if require_think and not has_think:
        return None
    text = ' '.join((m['content'] or '') + (m.get('reasoning_content') or '') for m in convs)
    if not is_english(text):
        return None
    convs = fit_conversation(convs, max_tokens)
    if not convs or not any(m['role'] == 'user' for m in convs):
        return None
    return convs


def toolace_tools(system):
    i = system.find('[{')
    if i < 0:
        return None
    try:
        raw, _ = json.JSONDecoder().raw_decode(system[i:])
    except json.JSONDecodeError:  # some rows use a Python-style list: find the matching bracket and parse it as a literal
        depth = 0
        for j in range(i, len(system)):
            depth += {'[': 1, ']': -1}.get(system[j], 0)
            if depth == 0:
                break
        try:
            raw = ast.literal_eval(system[i:j + 1])
        except (ValueError, SyntaxError):
            return None
    if not isinstance(raw, list) or not all(isinstance(t, dict) and t.get('name') for t in raw):
        return None

    def fix(schema):
        if isinstance(schema, dict):
            schema = {k: fix(v) for k, v in schema.items() if v is not None}
            if schema.get('type') == 'dict':
                schema['type'] = 'object'
        elif isinstance(schema, list):
            schema = [fix(v) for v in schema]
        return schema

    tools = []
    for t in raw:
        fn = {'name': t['name'], 'description': t.get('description', ''), 'parameters': fix(t.get('parameters') or {'type': 'object', 'properties': {}})}
        tools.append({'type': 'function', 'function': fn})
    return tools


def parse_toolace_calls(text, names):
    """Parse '[Tool Name(a=1, b="x"), other()]' into [{"name", "arguments"}]; tool names may contain spaces."""
    text = text.strip()
    if not (text.startswith('[') and text.endswith(']')):
        return None
    alias = {}
    for k, name in enumerate(sorted(names, key=len, reverse=True)):
        if f'{name}(' in text:
            alias[f'__fn{k}'] = name
            text = text.replace(f'{name}(', f'__fn{k}(')
    try:
        node = ast.parse(text, mode='eval').body
    except SyntaxError:
        return None
    if not isinstance(node, ast.List) or not node.elts:
        return None
    calls = []
    for c in node.elts:
        if not (isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and c.func.id in alias) or c.args:
            return None
        try:
            arguments = {kw.arg: ast.literal_eval(kw.value) for kw in c.keywords}
        except ValueError:
            return None
        calls.append({'name': alias[c.func.id], 'arguments': arguments})
    return calls


def convert_toolace(row, max_tokens, rng):
    tools = toolace_tools(row.get('system') or '')
    if not tools:
        return None
    names = [t['function']['name'] for t in tools]
    convs = [{'role': 'system', 'content': rng.choice(TOOL_SYSTEM_PROMPTS), 'tools': json.dumps(tools, ensure_ascii=False)}]
    for turn in row.get('conversations') or []:
        role, value = turn.get('from'), (turn.get('value') or '').strip()
        if role == 'user':
            convs.append({'role': 'user', 'content': value})
        elif role == 'tool':
            convs.append({'role': 'tool', 'content': value})
        elif role == 'assistant':
            calls = parse_toolace_calls(value, names) if value.startswith('[') else None
            if calls:
                convs.append({'role': 'assistant', 'content': '', 'tool_calls': json.dumps(calls, ensure_ascii=False)})
            elif value.startswith('[') and value.endswith(']'):
                return None  # looks like a call but could not be parsed
            else:
                convs.append({'role': 'assistant', 'content': value})
        else:
            return None
    if not is_english(' '.join(m.get('content', '') for m in convs)):
        return None
    return fit_conversation(convs, max_tokens)


def identity_samples(rng, n=200):
    out = []
    for _ in range(n):
        out.append([{'role': 'user', 'content': rng.choice(IDENTITY_QUESTIONS)}, {'role': 'assistant', 'content': rng.choice(IDENTITY_ANSWERS)}])
    return out


def sft_sources(args):
    mc, mt = args.max_seq_len, args.max_think_chars
    reasoning_splits = ['smoltalk_everyday_convs_reasoning_Qwen3_32B_think', 'smoltalk_systemchats_Qwen3_32B_think',
                        'multi_turn_reasoning_if_think', 'table_gpt_Qwen3_32B_think']
    return [
        ('smoltalk', lambda: stream('HuggingFaceTB/smoltalk', 'all', seed=args.seed),
         lambda r, rng: None if r.get('source') == 'apigen-80k' else normalize_messages(r['messages'], mc)),
        ('ultrachat', lambda: stream('HuggingFaceH4/ultrachat_200k', split='train_sft', seed=args.seed),
         lambda r, rng: normalize_messages(r['messages'], mc)),
        ('tulu3', lambda: stream('allenai/tulu-3-sft-mixture', seed=args.seed),
         lambda r, rng: None if str(r.get('source', '') or r.get('id', '')).lower().startswith('aya') else normalize_messages(r['messages'], mc)),
        ('toolace', lambda: stream('Team-ACE/ToolACE', seed=args.seed),
         lambda r, rng: convert_toolace(r, mc, rng)),
        ('reasoning', lambda: (row for split in reasoning_splits for row in stream('HuggingFaceTB/smoltalk2', 'SFT', split=split, seed=args.seed)),
         lambda r, rng: normalize_messages(r['messages'], mc, max_think_chars=mt, require_think=True)),
    ]


def build_sft(args, cfg, out_path):
    rng = random.Random(args.seed)
    tmp_paths, counts = [], {}
    for name, make_stream, convert in sft_sources(args):
        quota = cfg['sft_quota'].get(name)
        if args.limit:
            quota = min(quota or args.limit, args.limit)
        tmp = f'{out_path}.{name}.tmp'
        n = seen_rows = 0
        with open(tmp, 'w', encoding='utf-8') as f:
            for row in make_stream():
                seen_rows += 1
                try:
                    convs = convert(row, rng)
                except Exception:  # skip malformed rows instead of aborting a long run
                    convs = None
                if convs:
                    f.write(json.dumps({'conversations': convs}, ensure_ascii=False) + '\n')
                    n += 1
                    if quota and n >= quota:
                        break
                if seen_rows % 100_000 == 0:
                    log(f'sft/{name}: scanned {seen_rows:,}, kept {n:,}')
        log(f'sft/{name}: kept {n:,} of {seen_rows:,} scanned')
        counts[name] = n
        tmp_paths.append(tmp)
    tmp = f'{out_path}.identity.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        for convs in identity_samples(rng):
            f.write(json.dumps({'conversations': convs}, ensure_ascii=False) + '\n')
    counts['identity'] = 200
    tmp_paths.append(tmp)
    # Shuffle all sources together without loading every sample into memory: shuffle (file, offset) pairs instead
    index = []
    for fi, p in enumerate(tmp_paths):
        with open(p, 'rb') as f:
            off = 0
            for line in f:
                index.append((fi, off))
                off += len(line)
    rng.shuffle(index)
    handles = [open(p, 'rb') for p in tmp_paths]
    with open(out_path, 'wb') as out:
        for fi, off in index:
            handles[fi].seek(off)
            out.write(handles[fi].readline())
    for h, p in zip(handles, tmp_paths):
        h.close()
        os.remove(p)
    log(f'sft done: {len(index):,} samples ' + ', '.join(f'{k}={v:,}' for k, v in counts.items()))


# ================================ DPO / RLAIF / Agent RL ================================
def build_dpo(args, out_path):
    n = 0
    with open(out_path, 'w', encoding='utf-8') as f:
        for r in stream('HuggingFaceH4/ultrafeedback_binarized', split='train_prefs', seed=args.seed):
            chosen = [{'role': m['role'], 'content': m['content']} for m in r['chosen']]
            rejected = [{'role': m['role'], 'content': m['content']} for m in r['rejected']]
            if chosen == rejected or not chosen or chosen[-1]['role'] != 'assistant' or not chosen[-1]['content'].strip() or not rejected[-1]['content'].strip():
                continue
            if max(sum(len(m['content']) for m in c) for c in (chosen, rejected)) > args.dpo_max_chars:
                continue
            if not is_english(' '.join(m['content'] for m in chosen + rejected)):
                continue
            f.write(json.dumps({'chosen': chosen, 'rejected': rejected}, ensure_ascii=False) + '\n')
            n += 1
            if args.limit and n >= args.limit:
                break
    log(f'dpo done: {n:,} pairs')


def build_rlaif(args, out_path):
    n, seen = 0, set()
    with open(out_path, 'w', encoding='utf-8') as f:
        for r in stream('HuggingFaceH4/ultrafeedback_binarized', split='train_gen', seed=args.seed):
            prompt = (r.get('prompt') or '').strip()
            if not (10 <= len(prompt) <= args.rlaif_max_prompt_chars) or prompt in seen or not is_english(prompt):
                continue
            seen.add(prompt)
            f.write(json.dumps({'conversations': [{'role': 'user', 'content': prompt}, {'role': 'assistant', 'content': ''}]}, ensure_ascii=False) + '\n')
            n += 1
            if args.limit and n >= args.limit:
                break
    log(f'rlaif done: {n:,} prompts')


def build_agent_math(args, out_path):
    n = 0
    tools = json.dumps([CALCULATE_MATH_TOOL], ensure_ascii=False)
    with open(out_path, 'w', encoding='utf-8') as f:
        for r in stream('openai/gsm8k', 'main', seed=args.seed):
            gt = r['answer'].split('####')[-1].strip().replace(',', '')
            if not re.fullmatch(r'-?\d+(\.\d+)?', gt):
                continue
            convs = [{'role': 'system', 'content': 'You are a helpful assistant. Use the calculate_math tool for arithmetic, then give the final answer.', 'tools': tools},
                     {'role': 'user', 'content': r['question'].strip()},
                     {'role': 'assistant', 'content': ''}]
            f.write(json.dumps({'conversations': convs, 'gt': [gt]}, ensure_ascii=False) + '\n')
            n += 1
            if args.limit and n >= args.limit:
                break
    log(f'agent_rl_math done: {n:,} problems')


def main():
    parser = argparse.ArgumentParser(description="Build English training data for MiniMind")
    parser.add_argument('--size', default='mini', choices=list(SIZES), help="mini (~0.25B pretraining tokens) or full (~2B)")
    parser.add_argument('--stages', default='pretrain,sft,dpo,rlaif,agent', help="Comma-separated stages to build")
    parser.add_argument('--out_dir', default=os.path.join(ROOT, 'dataset'), help="Output directory")
    parser.add_argument('--limit', default=0, type=int, help="Max samples per source, for quick tests (0 = no limit)")
    parser.add_argument('--seed', default=42, type=int, help="Random seed")
    parser.add_argument('--pretrain_chars', default=0, type=float, help="Override the pretraining character budget")
    parser.add_argument('--chunk_chars', default=0, type=int, help="Override the pretraining chunk length in characters")
    parser.add_argument('--tokenizer_path', default=os.path.join(ROOT, 'model'), help="Tokenizer used to measure SFT conversations")
    parser.add_argument('--max_seq_len', default=4096, type=int, help="Max tokens of an SFT conversation; longer ones are cut at an assistant turn (match train_full_sft.py)")
    parser.add_argument('--max_think_chars', default=4096, type=int, help="Drop reasoning samples whose thinking is longer than this")
    parser.add_argument('--dpo_max_chars', default=3600, type=int, help="Max characters of a DPO chosen/rejected conversation")
    parser.add_argument('--rlaif_max_prompt_chars', default=1500, type=int, help="Max characters of an RLAIF prompt")
    args = parser.parse_args()

    cfg = dict(SIZES[args.size])
    if args.pretrain_chars:
        cfg['pretrain_chars'] = args.pretrain_chars
    if args.chunk_chars:
        cfg['chunk_chars'] = args.chunk_chars
    global TOKENIZER
    from transformers import AutoTokenizer
    TOKENIZER = AutoTokenizer.from_pretrained(args.tokenizer_path)
    os.makedirs(args.out_dir, exist_ok=True)
    suffix = '_mini' if args.size == 'mini' else ''
    stages = [s.strip() for s in args.stages.split(',') if s.strip()]
    for stage in stages:
        t = time.time()
        if stage == 'pretrain':
            build_pretrain(args, cfg, os.path.join(args.out_dir, f'pretrain_en{suffix}.jsonl'))
        elif stage == 'sft':
            build_sft(args, cfg, os.path.join(args.out_dir, f'sft_en{suffix}.jsonl'))
        elif stage == 'dpo':
            build_dpo(args, os.path.join(args.out_dir, 'dpo_en.jsonl'))
        elif stage == 'rlaif':
            build_rlaif(args, os.path.join(args.out_dir, 'rlaif_en.jsonl'))
        elif stage == 'agent':
            build_agent_math(args, os.path.join(args.out_dir, 'agent_rl_math_en.jsonl'))
        else:
            raise ValueError(f'Unknown stage: {stage}')
        log(f'{stage} took {time.time() - t:.0f}s')


if __name__ == '__main__':
    main()
