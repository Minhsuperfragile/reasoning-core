"""Do more loops with the same weights help Dory2.0-4B solve the multi-step tasks of harder.py? Criteria: docs/prereg/PREREG_DORY.md. Runs in .venv-dory.

python -m experiments.real.dory data                        write the questions, check them, cheat classifier on the new set (no GPU)  -> results/dory/data/
python -m experiments.real.dory check                       the loading checks on the real weights: loops, padding, cache               -> results/dory/checks.json
python -m experiments.real.dory padding                     does batching change answers? 400 Granite questions alone, in equal lengths, padded
python -m experiments.real.dory smoke                       about a minute on the GPU: time every mode and estimate the full run
python -m experiments.real.dory trial                       exploratory: thinking first on Granite questions, k = 4 then 1, 60 minutes        -> results/dory/trial_reason_k*.json
python -m experiments.real.dory direct --set formal         the answer at once, k = 1 2 3 4 on the same questions                     -> results/dory/formal_direct_k*.json
python -m experiments.real.dory think  --set formal         written steps, thinking off, k = 1 2 4, depths 2 and 4
python -m experiments.real.dory reason --set formal         the model's own thinking mode, k = 2 4, depths 2 and 4
python -m experiments.real.dory read   --set formal         D1, D2, D3 (no GPU)

--set granite: the questions Granite was asked (results/harder). Any wording change is decided there, never on formal.
A run saves after every cell and, started again, goes on where it stopped.
Rounding in BF16 depends on the batch, so the batch is the same size and holds the same questions at every loop count.
The GPU is shared: 1.5 GB stay free beside what other programs hold; without room for the whole batch a run waits. --wait: look once a minute, start after
three looks with room enough, and give the memory back between cells when others are left with under 1 GB.
"""
import argparse
import ctypes
import gc
import json
import math
import os
import random
import re
import statistics
import subprocess
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")
import torch

from experiments.real import harder as H
from rcore.paths import RESULTS, ROOT

REPO, REV = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16", "d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be"
OUT, DATA = RESULTS / "dory", RESULTS / "dory/data"
SEED = 20261228  # the formal set; 0 is the Granite set, 1 was used to choose the wording
NUMERIC = ("sum", "count")
EOS, PAD = (2, 11), 11
LOOPS = dict(direct=(1, 2, 3, 4), think=(1, 2, 4), reason=(2, 4))
NEW = dict(direct=8, think=500, reason=3000)
BATCH = dict(direct=48, think=32, reason=12)  # the same at every loop count; think and reason halve it if it keeps running out
# GiB: the weights, what CUDA itself takes, a batch worth running, what stays free for others, below this a waiting run gives the card back
WEIGHTS, CONTEXT, USEFUL, RESERVE, YIELD = 7.7, .5, 1., 1.5, 1.
RAM = 13.  # GiB of memory that must be free before the weights are read


def calm():
    """The computer is in use: four threads, below-normal priority."""
    torch.set_num_threads(4)
    if os.name == "nt":
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x4000)


def dump(path, x):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(x))
    os.replace(tmp, path)


# ---------------------------------------------------------------- questions


def fresh(name, make, n, avoid):
    """n squares with no question twice; questions of the Granite set are left out unless the pool is too small without them."""
    r, seen, out = random.Random(f"{name}{SEED}"), set(), []
    for skip in (avoid, set()):
        misses = 0
        while len(out) < n and misses < 3000:
            s = H.W.square(make, r)
            qs = {q for q, _ in s}
            if len(qs) == 4 and not qs & seen and not qs & skip:
                out.append(s)
                seen |= qs
                misses = 0
            else:
                misses += 1
    return out


def balanced(name, make, n, avoid):
    """n different questions, every answer about equally often; questions of the Granite set only if the pool needs them."""
    r, pool, seen = random.Random(f"{name}written{SEED}"), {}, set()
    for skip in (avoid, set()):
        misses = 0
        while len(seen) < 30 * n and misses < 3000:
            q, y = r.choice(H.W.square(make, r))
            if q in seen or q in skip:
                misses += 1
            else:
                misses = 0
                seen.add(q)
                pool.setdefault(str(y), []).append((q, y))
        if len(seen) >= 4 * n:
            break
    out, keys = [], sorted(pool)
    r.shuffle(keys)
    while len(out) < n and any(pool.values()):
        for k in keys:
            if pool[k] and len(out) < n:
                out.append(pool[k].pop())
    r.shuffle(out)
    return out


def build(n=100):
    T = H.tasks()
    deep = [k for k in T if k[-1] in "24"]
    granite = dict(direct={k: H.squares(k, g, 48) for k, g in T.items()}, written={k: [s[0] for s in H.squares(k, T[k], 40)] for k in deep})
    used = lambda k: {q for s in granite["direct"][k] for q, _ in s}
    formal = dict(direct={k: fresh(k, g, n, used(k)) for k, g in T.items()}, written={k: balanced(k, T[k], n, used(k)) for k in deep})
    return dict(granite=granite, formal=formal)


def look_solve(task, q):
    """The answer of a look-up twin, read off the text again."""
    text = q.split(" Reply ")[0]
    if task == "order":
        a, b = re.search(r"Does (\w+) weigh more than (\w+)\?", text).groups()
        under = dict(re.findall(r"(\w+) is heavier than (\w+)\.", text))
        while a in under:
            a = under[a]
            if a == b:
                return "yes"
        return "no"
    if task == "liar":
        x = dict(re.findall(r"the (\w+) is (on|off)", text.split("Is the")[0]))
        return "yes" if x[re.search(r"Is the (\w+) really on", text).group(1)] == "on" else "no"
    if task in ("switch", "linked"):
        x = dict(re.findall(r"The (\w+)(?: lamp)? is (on|off)\.", text))
        return "yes" if x[re.search(r"Is the (\w+)", text).group(1)] == "on" else "no"
    if task == "turn":
        return dict(re.findall(r"(\w+) faces (\w+)\.", text))[re.search(r"does (\w+) face", text).group(1)]
    if task == "sum":
        n, t = re.search(r"How many (\w+) does (\w+) have", text).groups()[::-1]
        return int(dict(re.findall(r"(\w+) has (\d+)", text))[n])
    if task == "day":
        return dict(re.findall(r"The (\w+) is on (\w+)\.", text))[re.search(r"is the (\w+)\?", text).group(1)]
    x = {room: int(v) for v, room in re.findall(r"(\d+) people are in the (\w+)\.", text)}
    return x[re.search(r"are in the (\w+) now", text).group(1)]


def check(sets):
    """Gold answers solved again from the text, no question twice, balance, and the Granite set against what Granite was asked."""
    sys.path.insert(0, str(ROOT / "tests"))
    from test_harder import solve
    report = {}
    for name, data in sets.items():
        rows = {f"{part}/{k}": ([x for s in v for x in s] if part == "direct" else v) for part, cells in data.items() for k, v in cells.items()}
        wrong = sum((look_solve if k.endswith("look") else solve)(k.split("/")[1].split(".")[0], q) != y for k, v in rows.items() for q, y in v)
        dup = {k: len(v) - len({q for q, _ in v}) for k, v in rows.items() if len(v) != len({q for q, _ in v})}
        share = {k: {a: sum(str(y) == a for _, y in v) / len(v) for a in sorted({str(y) for _, y in v})} for k, v in rows.items()}
        small = {k: len(v) for k, v in data["direct"].items() if len(v) < (100 if name == "formal" else 48)}
        short = {k: len(v) for k, v in data["written"].items() if len(v) < (100 if name == "formal" else 40)}
        report[name] = dict(questions=sum(map(len, rows.values())), wrong_gold=wrong, cells_with_repeats=dup, small_cells=small, short_written_cells=short, answer_share=share)
        print(f"{name}: {report[name]['questions']} questions, wrong gold {wrong}, cells with a repeated question {len(dup)} {dup if name == 'formal' else ''}\n  direct cells with fewer squares than asked: {small}\n  written cells with fewer questions than asked: {short}")
        for k, v in share.items():
            if name == "formal" and k.startswith("written/"):
                print(f"  {k:18s}" + " ".join(f"{a}:{x:.2f}" for a, x in v.items()))
    both = lambda s: {q for cells in s["direct"].values() for c in cells for q, _ in c} | {q for c in s["written"].values() for q, _ in c}
    g, f = both(sets["granite"]), both(sets["formal"])
    report["formal_also_in_granite"] = len(g & f)
    print("questions of formal that are also in the Granite set:", len(g & f))
    seen = dict(think_sample=0, shown_right=0, differ=0)
    for k, rows in sets["granite"]["written"].items():
        t = json.loads((H.OUT / "granite_think.json").read_text())[k]["sample"]
        seen["think_sample"] += 1
        seen["differ"] += [rows[0][0], str(rows[0][1])] != [t[0], t[2]]
        v = json.loads((H.OUT / "granite_shown.json").read_text())[k]
        right = [float(H.same(H.final(x), y)) for x, (_, y) in zip(v["said"], rows)]
        seen["shown_right"] += len(right)
        seen["differ"] += right != v["right"]
    report["granite_identity"] = seen
    print("Granite set against results/harder:", seen)
    return report


def cheat(sets, train=3000, enough=500):
    """harder.probe on the new questions, taught on other squares of the same task. Where the formal squares use up the pool there are no
    others: then it is taught on four fifths of the formal squares and asked the fifth, five times."""
    from concurrent.futures import ThreadPoolExecutor
    torch.set_num_threads(2)
    T = H.tasks()
    def one(k):
        squares = sets["formal"]["direct"][k]
        asked, r, seen, rows, misses = {q for s in squares for q, _ in s}, random.Random(f"cheat{k}{SEED}"), set(), [], 0
        while len(rows) < train and misses < 3000:
            q, y = r.choice(H.W.square(T[k], r))
            if q in asked:
                misses += 1
            else:
                misses = 0
                rows.append((q, y))
                seen.add(q)
        if len(seen) >= enough:
            return k, H.probe(rows + [x for s in squares for x in s], len(rows)) | dict(taught_on="other squares")
        folds = []
        for f in range(5):
            learn = [x for i, s in enumerate(squares) if i % 5 != f for x in s]
            random.Random(f).shuffle(learn)
            learn = (learn * (train // len(learn) + 1))[:train]  # as many steps of teaching as elsewhere
            folds.append(H.probe(learn + [x for i, s in enumerate(squares) if i % 5 == f for x in s], train))
        return k, {x: round(sum(v[x] for v in folds) / 5, 3) for x in folds[0]} | dict(taught_on="five folds")
    with ThreadPoolExecutor(2) as ex:
        out = {}
        for k, v in ex.map(one, [k for k in T if not k.endswith("look")]):
            out[k] = v
            print(f"cheat {k}: {v['right']:.2f} (most frequent {v['most_frequent']:.2f}, {v['taught_on']})", flush=True)
        return out


def data(a):
    calm()
    sets = build()
    for name, s in sets.items():
        path = DATA / f"{name}.json"
        text = json.dumps(s)
        if path.exists() and path.read_text() != text:
            sys.exit(f"{path} exists and differs from what the code makes now; it is not overwritten")
        dump(path, s)
    dump(DATA / "check.json", check(sets))
    out = cheat(sets)
    dump(DATA / "cheat.json", out)
    for t in H.TASKS:
        print(f"{t:8s}" + " | ".join(f"{d}: {out[f'{t}.{d}']['right']:.2f} (most frequent {out[f'{t}.{d}']['most_frequent']:.2f})" for d in H.DEPTHS))


# ---------------------------------------------------------------- the model


def tokenizer():
    from transformers import AutoConfig, AutoTokenizer
    from nemo_automodel.components.models.dory2 import Dory2Config
    AutoConfig.register("dory2", Dory2Config, exist_ok=True)
    return AutoTokenizer.from_pretrained(REPO, revision=REV)


def load(dev):
    from nemo_automodel.components.models.dory2 import Dory2ForCausalLM
    tok = tokenizer()
    net = Dory2ForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.bfloat16).to(dev).eval()
    return tok, net


def prompt(tok, mode, task, q):
    """The text the model continues. Thinking off leaves "<think></think>", so what follows is already the answer."""
    text = H.written(q) if mode == "think" else q
    s = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True, enable_thinking=mode == "reason")
    if mode == "direct":  # as for Granite; " 5" is two tokens here, so for numbers the space is given and the digit comes first
        s += "Answer: " if task in NUMERIC else "Answer:"
    return s


@torch.no_grad()
def generate(net, prompts, k, new, stepped=True, gaps=None):
    """Greedy continuation of lists of token ids with k loops: [(new ids, stopped by itself)].

    The torch GDP kernel walks a prefill token by token over all rows. Fed one column at a time through the cache it does
    all rows at once, so after the columns that hold padding (which may only come first) the prompt goes in one by one.
    gaps: a list that gets, for every row, the log-probability gap between the two likeliest first tokens."""
    dev = next(net.parameters()).device
    n, L = len(prompts), max(map(len, prompts))
    ids, mask = torch.full((n, L), PAD, device=dev), torch.zeros(n, L, dtype=torch.long, device=dev)
    for i, p in enumerate(prompts):
        ids[i, L - len(p):], mask[i, L - len(p):] = torch.tensor(p, device=dev), 1
    first = L - min(map(len, prompts)) + 1 if stepped else L
    step = lambda x, m, cache: net(input_ids=x, attention_mask=m, past_key_values=cache, use_cache=True, num_loops=k, logits_to_keep=1)
    out = step(ids[:, :first], mask[:, :first], None)
    for t in range(first, L):
        out = step(ids[:, t:t + 1], mask[:, :t + 1], out.past_key_values)
    said, done = [[] for _ in prompts], [False] * n
    for t in range(new):
        best = out.logits[:, -1].argmax(-1)
        if gaps is not None and t == 0:
            two = out.logits[:, -1].float().log_softmax(-1).topk(2).values
            gaps += (two[:, 0] - two[:, 1]).tolist()
        for i, x in enumerate(best.tolist()):
            if not done[i]:
                done[i] = x in EOS
                said[i] += [] if done[i] else [x]
        if all(done) or t == new - 1:
            break
        if t % 100 == 99 and dev.type == "cuda":
            torch.cuda.empty_cache()  # the cache is joined anew at every token and the allocator keeps each old size: a long reply would run out of memory
        mask = torch.cat([mask, mask.new_ones(n, 1)], 1)
        out = step(best[:, None], mask, out.past_key_values)
    return list(zip(said, done))


def reading(said):
    """A direct reply without an opening "Julia faces": Dory often answers the look-up twin of turn with that sentence."""
    return re.sub(r"^[a-z]+ (still )?faces (?=(north|south|east|west)\b)", "", said.lower())


def judge(mode, said, stopped, y):
    """(right, finished). A reply that did not finish is wrong."""
    if mode == "direct":
        return H.same(reading(said), y), True
    if mode == "think":
        return H.same(H.final(said), y), bool(H.final(said))
    finished = stopped and "</think>" in said
    after = said.split("</think>")[-1]
    return finished and H.same(H.final(after) or after, y), finished


def record(mode, cell, rows, out, texts):
    """Everything about one cell: questions, replies, gold answers and, for direct, which squares are right four times."""
    marks = [judge(mode, s, stopped, y) for s, (_, stopped), (_, y) in zip(texts, out, rows)]
    x = dict(q=[q for q, _ in rows], y=[y for _, y in rows], said=texts, right=[int(r) for r, _ in marks], finished=[int(f) for _, f in marks], stopped=[int(s) for _, s in out], tokens=[len(t) for t, _ in out])
    if mode == "direct":
        x["all4"] = [int(all(x["right"][i:i + 4])) for i in range(0, len(rows), 4)]
    return x


def batches(prompts, bs, by_length=False):
    """Index lists: shortest prompts first, bs at most. by_length: only prompts of one length together. Nothing here depends on k."""
    out = []
    for i in sorted(range(len(prompts)), key=lambda i: len(prompts[i])):
        if out and len(out[-1]) < bs and not (by_length and len(prompts[out[-1][0]]) != len(prompts[i])):
            out[-1].append(i)
        else:
            out.append([i])
    return out


def answer(tok, net, mode, task, rows, k, bs, by_length=False, retry=None):
    """Replies to [(q, y)], in the order given. Out of memory: retry() is asked whether to try the same batch again, else it is halved."""
    prompts = [tok(prompt(tok, mode, task, q), add_special_tokens=False).input_ids for q, _ in rows]
    todo, out, smallest, tries = batches(prompts, bs, by_length), [None] * len(rows), bs, 0
    while todo:
        j = todo[0]
        try:
            for x, y in zip(j, generate(net, [prompts[x] for x in j], k, NEW[mode])):
                out[x] = y
            todo, tries = todo[1:], 0
        except torch.OutOfMemoryError:
            tries += 1
            torch.cuda.empty_cache()
            if retry and retry(tries):
                continue
            if len(j) == 1:
                raise
            smallest = max(1, len(j) // 2)
            todo = [j[:smallest], j[smallest:], *todo[1:]]
            print(f"  out of GPU memory: a batch is split to {smallest}", flush=True)
    return record(mode, None, rows, out, [tok.decode(t, skip_special_tokens=True).strip() for t, _ in out]) | dict(batch=smallest, by_length=by_length)


def gpu_memory():
    """(used, free) GiB of the card, all programs together."""
    return [int(x) / 1024 for x in subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"], text=True).split("\n")[0].split(",")]


def ram_free():
    if os.name != "nt":
        return float("inf")
    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(x, ctypes.c_ulonglong) for x in ("total", "free", "page", "page_free", "virtual", "virtual_free", "extended")]
    s = Status()
    s.length = ctypes.sizeof(s)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
    return s.free / 2**30


def wait_for_room(need, wait, pause=60, looks=3):
    """Returns when there is room. Without wait: at once or not at all. With wait: after `looks` good looks in a row."""
    good = 0
    while True:
        (used, free), ram = gpu_memory(), ram_free()
        ok = free >= need and ram >= RAM
        print(f"{time.strftime('%H:%M:%S')} GPU {used:.1f} GB used, {free:.1f} free (needs {need:.1f}); RAM {ram:.1f} GB free (needs {RAM:.0f})", flush=True)
        if not wait:
            if not ok:
                sys.exit("not started: not enough free memory; --wait to wait for it")
            return
        good = good + 1 if ok else 0
        if good >= looks:
            return
        time.sleep(pause)


class Card:
    """The model on a shared GPU."""

    def __init__(self, a):
        self.need, self.wait, self.net = a.min_free, a.wait, None
        self.get()

    def get(self):
        wait_for_room(self.need, self.wait)
        t0 = time.time()
        self.tok, self.net = load("cuda")
        print(f"model loaded in {time.time() - t0:.0f}s", flush=True)

    def free(self):
        torch.cuda.empty_cache()
        return gpu_memory()[1]

    def yield_if_crowded(self):
        """Between cells: others are left with under YIELD, so the weights go back and the run waits."""
        if self.wait and self.free() < YIELD:
            print("others need the card: releasing it", flush=True)
            self.net = None
            gc.collect()
            torch.cuda.empty_cache()
            time.sleep(60)
            self.get()

    def batch(self, mode, k, tokens):
        """Rows that fit beside RESERVE, with the allocator capped there: on Windows an overfull card does not fail, it spills and slows everyone."""
        room = max(self.free() - RESERVE, .3)
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1., (torch.cuda.memory_reserved() + room * 2**30) / total))
        return max(1, min(BATCH[mode], int(.7 * room * 2**30 / row_bytes(k, tokens))))

    def hold(self, mode, k, tokens, size):
        """Waits until a batch of `size` fits: a smaller one would round differently from the other loop counts."""
        while self.batch(mode, k, tokens) < min(size, BATCH[mode]):
            if not self.wait:
                sys.exit("not started: no room for the whole batch; --wait to wait for it")
            print(f"{time.strftime('%H:%M:%S')} no room for a batch of {size}: waiting", flush=True)
            time.sleep(60)
        return size

    def again(self, mode, k, tokens, tries):
        """After running out of memory: wait and try the same batch again (direct: always; the others: three times)."""
        if not self.wait or (mode != "direct" and tries > 3):
            return False
        print("out of GPU memory: the same batch again in a minute", flush=True)
        time.sleep(60)
        self.batch(mode, k, tokens)
        return True


def row_bytes(k, tokens):
    """Cache of one sequence: a state for every GDP layer run (6 + 6 + 11 k) and keys and values for every attention layer run (3 + 3 k)."""
    return (12 + 11 * k) * (96 * 64 * 32 * 4 + 6144 * 3 * 2) + (3 + 3 * k) * 8 * 128 * 2 * 2 * tokens


def checked():
    """How direct questions may be batched, by the rule of the padding test."""
    path = OUT / "checks.json"
    how = json.loads(path.read_text()).get("direct_batching") if path.exists() else None
    if how not in ("padded", "length", "alone"):
        sys.exit("run `python -m experiments.real.dory check` and then `python -m experiments.real.dory padding` first: nothing is measured before batching is shown not to change the answers")
    return how


# ---------------------------------------------------------------- does batching change the answers? (rule in docs/prereg/PREREG_DORY.md)


def word(said):
    """The answer harder.same reads: the first word of the reply."""
    w = re.findall(r"[a-z]+|\d+", re.sub(r"^the \w+ is (on )?", "", reading(said)))
    return w[0] if w else ""


def pick(sets, per=10):
    """{cell: indices into its rows}: per cell, `per` different questions by a fixed seed, over all tasks, depths and look-up twins."""
    out = {}
    for name, rows in cells(sets, "direct"):
        first = {}
        for i, (q, _) in enumerate(rows):
            first.setdefault(q, i)
        out[name] = sorted(random.Random(f"{SEED}/{name}").sample(sorted(first.values()), min(per, len(first))))
    return out


def same_length(prompts, picked, bs):
    """Batches without padding: the picked questions of one length, filled up with other questions of that length.
    prompts: {key: ids}. A question with no other of its length is in no batch."""
    pool, out = {}, []
    for key, p in prompts.items():
        pool.setdefault(len(p), []).append(key)
    for length, keys in sorted(pool.items()):
        mine = [x for x in keys if x in picked]
        rest = [x for x in keys if x not in picked]
        random.Random(f"{SEED}/{length}").shuffle(rest)
        for i in range(0, len(mine), bs):
            batch = mine[i:i + bs]
            batch += (rest + [x for x in mine if x not in batch])[:bs - len(batch)]
            if len(batch) > 1:
                out.append(batch)
    return out


def rule(items, margin=.02):
    """items: {k: [{task, y, alone, padded, equal (None: no question of the same length), gap}]}. The rule fixed before any accuracy was seen."""
    out, mean = {}, lambda v: sum(v) / len(v)
    for k, rows in items.items():
        both = [x for x in rows if x["equal"] is not None]
        flip = lambda x, way: word(x[way]) != word(x["alone"])
        acc = lambda v, way: mean([judge("direct", x[way], True, x["y"])[0] for x in v])
        o = dict(n=len(rows), n_with_equal_length_batch=len(both))
        for way in ("padded", "equal"):
            flipped = [x for x in (rows if way == "padded" else both) if flip(x, way)]
            stayed = [x for x in (rows if way == "padded" else both) if not flip(x, way)]
            o[way] = dict(flips=sum(flip(x, way) for x in both), flips_on_all=len(flipped), by_task={t: sum(x["task"] == t for x in flipped) for t in H.TASKS},
                          median_gap_flipped=statistics.median(x["gap"] for x in flipped) if flipped else None,
                          median_gap_unflipped=statistics.median(x["gap"] for x in stayed) if stayed else None)
        o["flip_share_padded"], o["flip_share_equal"] = o["padded"]["flips"] / len(both), o["equal"]["flips"] / len(both)
        o["accuracy"] = dict(alone=acc(rows, "alone"), padded=acc(rows, "padded"), alone_where_equal=acc(both, "alone"), equal=acc(both, "equal"))
        o["a_passed"] = o["flip_share_padded"] - o["flip_share_equal"] <= margin + 1e-9
        o["b_passed_padded"] = abs(o["accuracy"]["padded"] - o["accuracy"]["alone"]) <= margin + 1e-9
        o["b_passed_equal"] = abs(o["accuracy"]["equal"] - o["accuracy"]["alone_where_equal"]) <= margin + 1e-9
        out[k] = o
    every = lambda key: all(o[key] for o in out.values())
    how = "padded" if every("a_passed") and every("b_passed_padded") else "length" if not every("a_passed") and every("b_passed_equal") else "alone"
    return dict(per_k=out, direct_batching=how)


def padding(a):
    """The answer of 400 Granite-set questions at k = 1 and 4: alone, in equal lengths, and padded as `direct` batches them."""
    calm()
    path = OUT / "padding_test.json"
    got = json.loads(path.read_text()) if path.exists() else {}
    sets = json.loads((DATA / "granite.json").read_text())
    card, bs = Card(a), BATCH["direct"]
    rows = dict(cells(sets, "direct"))
    ids = {n: [card.tok(prompt(card.tok, "direct", n.split(".")[0], q), add_special_tokens=False).input_ids for q, _ in r] for n, r in rows.items()}
    prompts = {f"{n}/{i}": p for n, v in ids.items() for i, p in enumerate(v)}
    chosen = {f"{n}/{i}": n for n, v in pick(sets).items() for i in v}
    padded = [[f"{n}/{i}" for i in j] for n, v in ids.items() for j in batches(v, bs)]
    plan = dict(alone=[[x] for x in chosen], equal=same_length(prompts, chosen, bs), padded=[j for j in padded if any(x in chosen for x in j)])

    def one(k, way, batch):
        keys, gaps = [prompts[x] for x in batch], []
        tries = 0
        while True:
            card.hold("direct", k, 100, len(batch))
            try:  # alone: one pass over the prompt is the same computation for one row, and much faster
                out = generate(card.net, keys, k, NEW["direct"], stepped=way != "alone", gaps=gaps)
                break
            except torch.OutOfMemoryError:
                tries += 1
                torch.cuda.empty_cache()
                if not card.again("direct", k, 100, tries):
                    raise
                gaps.clear()
        widths = {len(p) for p in keys}
        for x, (said, _), gap, p in zip(batch, out, gaps, keys):
            if x in chosen:
                got[f"{k}/{way}/{x}"] = dict(said=card.tok.decode(said, skip_special_tokens=True).strip(), gap=gap, size=len(batch), batch_padded=len(widths) > 1, row_padded=len(p) < max(widths))

    for way in ("alone", "equal", "padded"):
        for k in (1, 4):
            todo = [j for j in plan[way] if any(x in chosen and f"{k}/{way}/{x}" not in got for x in j)]
            t0 = time.time()
            for n, batch in enumerate(todo):
                card.yield_if_crowded()
                one(k, way, batch)
                if n % 10 == 9 or n == len(todo) - 1:
                    dump(path, got)
                    print(f"{time.strftime('%H:%M:%S')} {way} k={k}: {n + 1}/{len(todo)} batches, about {(time.time() - t0) / (n + 1) * (len(todo) - n - 1) / 60:.0f} min left for this part", flush=True)
    truth = lambda x: rows[chosen[x]][int(x.split("/")[1])][1]
    items = {k: [dict(task=chosen[x].split(".")[0], y=truth(x), alone=got[f"{k}/alone/{x}"]["said"], padded=got[f"{k}/padded/{x}"]["said"],
                      equal=got.get(f"{k}/equal/{x}", {}).get("said"), gap=got[f"{k}/alone/{x}"]["gap"]) for x in chosen] for k in (1, 4)}
    out = rule(items)
    for k, o in out["per_k"].items():
        for way in ("padded", "equal"):
            v = [got[f"{k}/{way}/{x}"] for x in chosen if f"{k}/{way}/{x}" in got]
            o[way] |= dict(measured=len(v), in_full_batch=sum(x["size"] == bs for x in v), in_batch_with_padding=sum(x["batch_padded"] for x in v), row_itself_padded=sum(x["row_padded"] for x in v))
    path = OUT / "checks.json"
    checks = json.loads(path.read_text())  # the first tolerance (padding_ok) and its numbers stay as they are
    checks["padding_rule"], checks["direct_batching"] = out | dict(batch=bs, questions=len(chosen)), out["direct_batching"]
    dump(path, checks)
    print(json.dumps(checks["padding_rule"], indent=1))


def check_model(a):
    """Loops, padding, cache and a few easy questions, on the real weights. No task of harder.py is scored."""
    calm()
    card = Card(a)
    tok, net, out = card.tok, card.net, {}
    card.batch("direct", 4, 100)
    ids = lambda s: tok(s, add_special_tokens=False).input_ids
    ask = lambda q: ids(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, enable_thinking=False) + "Answer:")
    short = ask("What is the capital of France? Reply with one word only.")
    long = ask("Here is a note about a garden. It has a pond, two benches and an old pear tree by the wall. What grows on a pear tree? Reply with one word only.")
    mate = ask("What is the capital of Italy? Reply with one word only.")

    @torch.no_grad()
    def last(rows, k, pick=0, side="left"):
        """Logits after the last real token of rows[pick] in a batch."""
        L = max(map(len, rows))
        x, m = torch.full((len(rows), L), PAD, device="cuda"), torch.zeros(len(rows), L, dtype=torch.long, device="cuda")
        for i, p in enumerate(rows):
            at = slice(L - len(p), L) if side == "left" else slice(0, len(p))
            x[i, at], m[i, at] = torch.tensor(p, device="cuda"), 1
        end = L - 1 if side == "left" else len(rows[pick]) - 1
        return net(input_ids=x, attention_mask=m, use_cache=False, num_loops=k).logits[pick, end].float()

    gap = lambda x, y: float((x.log_softmax(0) - y.log_softmax(0))[y.topk(10).indices].abs().max())  # on the ten likeliest tokens
    alone = {k: last([short], k) for k in (1, 2, 3, 4)}
    out["loops_differ"] = {f"{i}v{j}": float((alone[i] - alone[j]).abs().max()) for i in alone for j in alone if i < j}
    out["config_equals_argument"] = {}
    for k in (1, 4):
        net.config.n_recurrent_loops = k
        with torch.no_grad():
            y = net(input_ids=torch.tensor([short], device="cuda"), use_cache=False).logits[0, -1].float()
        out["config_equals_argument"][k] = float((y - alone[k]).abs().max())
    net.config.n_recurrent_loops = 4
    out["padding"] = {}
    for k in (1, 4):
        r = {"same_length_batch": [mate if len(mate) == len(short) else short, short], "left_padded": [long, short], "right_padded": [long, short]}
        v = {n: last(x, k, 1, "right" if n == "right_padded" else "left") for n, x in r.items()}
        out["padding"][k] = {n: dict(logit_diff=float((y - alone[k]).abs().max()), logprob_diff_top10=gap(y, alone[k]), same_top_token=int(y.argmax()) == int(alone[k].argmax())) for n, y in v.items()}
    out["padding_ok"] = all(x["same_top_token"] and x["logprob_diff_top10"] < .1 for v in out["padding"].values() for x in v.values())
    out["cache"] = {}
    prompts = [short, long, mate]
    for k in (1, 4):
        with torch.no_grad():
            x = torch.tensor([long], device="cuda")
            o = net(input_ids=x[:, :-6], use_cache=True, num_loops=k, logits_to_keep=1)
            for t in range(len(long) - 6, len(long)):
                o = net(input_ids=x[:, t:t + 1], attention_mask=x.new_ones(1, t + 1), past_key_values=o.past_key_values, use_cache=True, num_loops=k, logits_to_keep=1)
        full = last([long], k)
        stepped, whole = [s for s, _ in generate(net, prompts, k, 8)], [s for s, _ in generate(net, prompts, k, 8, stepped=False)]
        one = [generate(net, [p], k, 8)[0][0] for p in prompts]
        out["cache"][k] = dict(logprob_diff_top10=gap(o.logits[0, -1].float(), full), stepped_equals_whole=stepped == whole, batched_equals_alone=stepped == one)
    out["replies"] = {}
    for q in ("What is the capital of France? Reply with one word only.", "What is 3 + 4? Reply with the number only, in digits.", "Is ice colder than steam? Reply yes or no.", "Which day comes after Monday? Reply with the day only."):
        p = ask(q)
        out["replies"][q] = {k: tok.decode(generate(net, [p], k, 8)[0][0]) for k in (1, 4)}
    p = ids(tok.apply_chat_template([{"role": "user", "content": "What is 17 + 25?"}], tokenize=False, add_generation_prompt=True, enable_thinking=True))
    said, stopped = generate(net, [p], 2, 200)[0]
    out["thinking_reply"] = dict(text=tok.decode(said), stopped=stopped)
    out["peak_gb"] = torch.cuda.max_memory_allocated() / 2**30
    dump(OUT / "checks.json", out)
    print(json.dumps(out, indent=1))


def cells(sets, mode):
    """[(name, rows)]: direct takes all four questions of every square, the written modes one question each."""
    if mode == "direct":
        return [(k, [tuple(x) for s in v for x in s]) for k, v in sets["direct"].items()]
    return [(k, [tuple(x) for x in v]) for k, v in sets["written"].items()]


def run(a):
    calm()
    how = checked()
    sets = json.loads((DATA / f"{a.set}.json").read_text())
    todo = cells(sets, a.what)
    ks = a.k or LOOPS[a.what]
    total, done_q, spent = sum(len(r) for _, r in todo) * len(ks), 0, 0
    card = None
    for k in ks:
        path = OUT / f"{a.set}_{a.what}_k{k}.json"
        out = json.loads(path.read_text()) if path.exists() else dict(meta=dict(model=REPO, revision=REV, k=k, mode=a.what, set=a.set, new=NEW[a.what], gdp="torch"), cells={})
        for n, (name, rows) in enumerate(todo):
            if name in out["cells"]:
                if out["cells"][name]["q"] != [q for q, _ in rows]:
                    sys.exit(f"{path} holds other questions for {name} than the data file")
                total -= len(rows)
                continue
            card = card or Card(a)
            card.yield_if_crowded()
            t1, task = time.time(), name.split(".")[0]
            tokens = 60 + dict(direct=8, think=200, reason=1200)[a.what]  # usual length, for the cache; a longer one is caught as out of memory
            bs = card.hold(a.what, k, tokens, 1 if how == "alone" else BATCH[a.what])
            out["cells"][name] = answer(card.tok, card.net, a.what, task, rows, k, bs, how == "length", lambda tries: card.again(a.what, k, tokens, tries))
            dump(path, out)
            spent, done_q = spent + time.time() - t1, done_q + len(rows)
            x = out["cells"][name]
            print(f"[k={k} {n + 1}/{len(todo)} {name}] {len(rows)} questions in {time.time() - t1:.0f}s (batch {bs}), right {sum(x['right']) / len(rows):.2f}, finished {sum(x['finished']) / len(rows):.2f};"
                  f" about {spent / done_q * (total - done_q) / 3600:.1f} h left in this mode", flush=True)


def smoke(a):
    """Time one batch of every mode and scale by the number of steps the full run needs. No accuracy is printed."""
    calm()
    checked()
    sets = {s: json.loads((DATA / f"{s}.json").read_text()) for s in ("granite", "formal")}
    card = Card(a)
    tok, net, out = card.tok, card.net, {}
    length = lambda mode, name, rows: max(len(tok(prompt(tok, mode, name.split(".")[0], q), add_special_tokens=False).input_ids) for q, _ in rows[:20])
    for mode, ks, new, expect in (("direct", (1, 2, 3, 4), 8, (8,)), ("think", (1, 4), 40, (200,)), ("reason", (2, 4), 40, (500, 2000))):
        every = dict(cells(sets["granite"], mode))["count.4"]
        for k in ks:
            bs = card.hold(mode, k, 60 + (8 if mode == "direct" else expect[0]), BATCH[mode])
            rows = (every * 2)[:bs]
            prompts = [tok(prompt(tok, mode, "count", q), add_special_tokens=False).input_ids for q, _ in rows]
            torch.cuda.reset_peak_memory_stats()
            t1 = time.time()
            said = generate(net, prompts, k, new)
            torch.cuda.synchronize()
            steps = min(map(len, prompts)) + max(len(t) for t, _ in said)  # the padded first chunk counts as one step
            per = (time.time() - t1) / steps
            hours = {e: {s: sum(math.ceil(len(r) / bs) * per * (length(mode, n, r) + (8 if mode == "direct" else e)) for n, r in cells(v, mode)) / 3600 for s, v in sets.items()} for e in expect}
            out[f"{mode}_k{k}"] = dict(batch=bs, steps=steps, seconds_per_step=per, peak_gb=torch.cuda.max_memory_allocated() / 2**30, hours=hours)
            print(f"{mode} k={k}: {per * 1000:.0f} ms per step of {bs} rows, peak {out[f'{mode}_k{k}']['peak_gb']:.1f} GB; "
                  + "; ".join(f"{e} new tokens: " + ", ".join(f"{s} {h:.1f} h" for s, h in v.items()) for e, v in hours.items()), flush=True)
    dump(OUT / "smoke.json", out)


# ---------------------------------------------------------------- exploratory: thinking first, on Granite questions (no pass or fail)

TRIAL = dict(squares=8, per_round=2, new=2000, batch=12, minutes=14, ks=(4, 1))  # about 60 minutes, less 46 lost to starts that ran out of memory


def trial_order(sets):
    """[(cell, square)] in rounds of per_round squares of every task at depths 2 and 4, so a stop leaves every task covered."""
    picked = {f"{t}.{d}": random.Random(f"{SEED}/trial/{t}.{d}").sample(range(len(sets["direct"][f"{t}.{d}"])), min(TRIAL["squares"], len(sets["direct"][f"{t}.{d}"])))
              for t in H.TASKS for d in (2, 4)}
    step = TRIAL["per_round"]
    names = sorted(picked, key=lambda n: n.split(".")[1])  # depth 2 of every task before depth 4
    return [(name, s) for r in range(0, TRIAL["squares"], step) for i in range(step) for name in names for s in picked[name][r + i:r + i + 1]]


def trial(a):
    """The model's own thinking mode on questions the pilot asked `direct`: k = 4, then k = 1 if time is left. Stops after TRIAL minutes of generating."""
    calm()
    checked()
    sets = json.loads((DATA / "granite.json").read_text())
    rows = [(name, s, j, *sets["direct"][name][s][j]) for name, s in trial_order(sets) for j in range(4)]  # (cell, square, which of four, q, y)
    bs, new, card = TRIAL["batch"], TRIAL["new"], None
    out = {k: (json.loads(p.read_text()) if (p := OUT / f"trial_reason_k{k}.json").exists()
               else dict(meta=dict(model=REPO, revision=REV, k=k, mode="reason", set="granite", new=new, batch=bs, questions=len(rows)), batches=[], replies=[])) for k in TRIAL["ks"]}
    spent = lambda: sum(b["seconds"] for v in out.values() for b in v["batches"])
    for k in TRIAL["ks"]:
        got = out[k]
        while len(got["replies"]) < len(rows):
            last = got["batches"][-1]["seconds"] if got["batches"] else (spent() / max(1, sum(len(v["batches"]) for v in out.values())) if spent() else 0)
            if spent() + last > TRIAL["minutes"] * 60:
                print(f"time is up: {spent() / 60:.0f} min of generating", flush=True)
                return
            card = card or Card(a)
            card.yield_if_crowded()
            part = rows[len(got["replies"]):len(got["replies"]) + bs]
            prompts = [card.tok(prompt(card.tok, "reason", name.split(".")[0], q), add_special_tokens=False).input_ids for name, _, _, q, _ in part]
            tries = 0
            while True:
                card.hold("reason", k, 1300, bs)
                t0 = time.time()
                calls = [0]

                def tidy(*_):
                    """The cache is joined anew at every token and the allocator keeps each old size: without this a long reply runs out of memory."""
                    calls[0] += 1
                    if calls[0] % 100 == 0:
                        torch.cuda.empty_cache()
                    if calls[0] % 200 == 0:
                        print(f"  token {calls[0]}: {torch.cuda.memory_allocated() / 2**30:.2f} GB used, {torch.cuda.memory_reserved() / 2**30:.2f} held, card free {gpu_memory()[1]:.1f}", flush=True)

                hook = card.net.register_forward_hook(tidy)
                try:
                    said = generate(card.net, prompts, k, new)
                    break
                except torch.OutOfMemoryError as e:
                    tries += 1
                    print(str(e)[:600], flush=True)
                    torch.cuda.empty_cache()
                    if not card.again("reason", k, 1300, tries):
                        raise
                finally:
                    hook.remove()
            seconds = time.time() - t0
            for (name, s, j, q, y), (ids, stopped) in zip(part, said):
                text = card.tok.decode(ids, skip_special_tokens=True).strip()
                right, finished = judge("reason", text, stopped, y)
                got["replies"].append(dict(cell=name, square=s, which=j, q=q, y=y, said=text, tokens=len(ids), right=int(right), finished=int(finished), stopped=int(stopped)))
            got["batches"].append(dict(seconds=seconds, rows=len(part), longest=max(len(t) for t, _ in said)))
            dump(OUT / f"trial_reason_k{k}.json", got)
            x = got["replies"]
            print(f"{time.strftime('%H:%M:%S')} k={k}: {len(x)}/{len(rows)} questions, batch in {seconds:.0f}s (longest {got['batches'][-1]['longest']}), right {sum(r['right'] for r in x) / len(x):.2f}, "
                  f"finished {sum(r['finished'] for r in x) / len(x):.2f}; {spent() / 60:.0f} of {TRIAL['minutes']} min used", flush=True)
    print("all done", flush=True)


# ---------------------------------------------------------------- D1, D2, D3 (docs/prereg/PREREG_DORY.md)


def boot(diffs, B=10000, seed=0):
    """diffs: {task: [per-square differences of each cell]}. Squares are drawn again inside every cell; tasks count equally."""
    g = torch.Generator().manual_seed(seed)
    draw = lambda v: v[torch.randint(len(v), (B, len(v)), generator=g)].mean(1)
    per_task = [torch.stack([draw(torch.tensor(v, dtype=torch.float64)) for v in cs]).mean(0) for cs in diffs.values()]
    m = torch.stack(per_task).mean(0)
    point = sum(sum(sum(v) / len(v) for v in cs) / len(cs) for cs in diffs.values()) / len(diffs)
    return dict(diff=point, interval=m.quantile(torch.tensor([.025, .975], dtype=torch.float64)).tolist())


def readout(res, tasks=tuple(H.TASKS), look_min=.95, need=5):
    """res: {k: {cell: {"right": [four for every square]}}} for k = 1..4, the same squares for every k."""
    acc = lambda k, c: sum(res[k][c]["right"]) / len(res[k][c]["right"])
    square = lambda k, c: [sum(res[k][c]["right"][i:i + 4]) / 4 for i in range(0, len(res[k][c]["right"]), 4)]
    all4 = lambda k, c: sum(x == 1 for x in square(k, c)) / len(square(k, c))
    gain = lambda c: [b - a for a, b in zip(square(1, c), square(4, c))]
    counted = [t for t in tasks if all(acc(k, f"{t}.look") >= look_min for k in (1, 2, 3, 4))]
    out = dict(counted=counted, looks={t: [acc(k, f"{t}.look") for k in (1, 2, 3, 4)] for t in tasks})
    if len(counted) < need:
        return out | dict(verdict="cannot be read")
    def d1(ts):
        x = boot({t: [gain(f"{t}.{d}") for d in (2, 3, 4)] for t in ts})
        return x | dict(passed=x["diff"] >= .10 and x["interval"][0] > 0, tasks=ts)
    out["D1"] = d1(counted)
    rest = [t for t in counted if t not in NUMERIC]
    out["D1_without_sum_count"] = d1(rest) if rest else None
    bare = [t for t in rest if t != "turn"]  # the cheat classifier beats chance on turn too
    out["D1_without_sum_count_turn"] = d1(bare) if bare else None
    # deep and first are drawn independently: different squares
    deep = {t: [gain(f"{t}.{d}") for d in (3, 4)] for t in counted}
    first = {t: [gain(f"{t}.1")] for t in counted}
    B, g = 10000, torch.Generator().manual_seed(1)
    draw = lambda v: torch.tensor(v, dtype=torch.float64)[torch.randint(len(v), (B, len(v)), generator=g)].mean(1)
    side = lambda x: torch.stack([torch.stack([draw(v) for v in cs]).mean(0) for cs in x.values()]).mean(0)
    mean = lambda x: sum(sum(sum(v) / len(v) for v in cs) / len(cs) for cs in x.values()) / len(x)
    ci = (side(deep) - side(first)).quantile(torch.tensor([.025, .975], dtype=torch.float64)).tolist()
    ceiling = sum(acc(1, f"{t}.1") for t in counted) / len(counted)
    out["D2"] = dict(gain_depth34=mean(deep), gain_depth1=mean(first), diff=mean(deep) - mean(first), interval=ci, passed=ci[0] > 0, weak=ceiling >= .95, depth1_at_k1=ceiling)
    ready = {k: [t for t in counted if any(acc(k, f"{t}.{d}") >= .90 and all4(k, f"{t}.{d}") >= .5 for d in (2, 3))] for k in (1, 2, 3, 4)}
    out["D3"] = dict(tasks=ready, passed=any(len(v) >= 4 for v in ready.values()))
    out["verdict"] = "read"
    return out


def read(a):
    res = {k: json.loads((OUT / f"{a.set}_direct_k{k}.json").read_text())["cells"] for k in LOOPS["direct"]}
    names = {c for c in res[1]}
    if any(set(res[k]) != names for k in res) or any(res[k][c]["q"] != res[1][c]["q"] for k in res for c in names):
        sys.exit("the four loop counts were not asked the same questions, or a run is not finished")
    if any((res[k][c]["batch"], res[k][c]["by_length"]) != (res[1][c]["batch"], res[1][c]["by_length"]) for k in res for c in names):
        sys.exit("the loop counts were not batched alike")
    for cs in res.values():  # scored again from the saved replies, so every file is read the same way
        for x in cs.values():
            x["right"] = [int(judge("direct", s, True, y)[0]) for s, y in zip(x["said"], x["y"])]
            x["all4"] = [int(all(x["right"][i:i + 4])) for i in range(0, len(x["right"]), 4)]
    out = readout(res)
    dump(OUT / f"{a.set}_read.json", out)
    print(json.dumps(out, indent=1))
    for mode, ks in LOOPS.items():
        for k in ks:
            path = OUT / f"{a.set}_{mode}_k{k}.json"
            if not path.exists():
                continue
            v = res[k] if mode == "direct" else json.loads(path.read_text())["cells"]
            print(f"\n{mode} k={k}: right" + (" (all four)" if mode == "direct" else " (finished)"))
            for t in H.TASKS:
                print(f"  {t:8s}" + " | ".join(f"{d}: {sum(x['right']) / len(x['right']):.2f} ({sum(x['all4']) / len(x['all4']) if mode == 'direct' else sum(x['finished']) / len(x['finished']):.2f})"
                                             for d in ("look", *H.DEPTHS) if (x := v.get(f"{t}.{d}"))))
            if mode == "direct":
                print("  replies yes/no/other:")
                for c, x in v.items():
                    if set(map(str, x["y"])) <= {"yes", "no"}:
                        said = [word(s) for s in x["said"]]
                        print(f"    {c:12s} said {said.count('yes')}/{said.count('no')}/{len(said) - said.count('yes') - said.count('no')}; gold {x['y'].count('yes')}/{x['y'].count('no')}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["data", "check", "padding", "smoke", "trial", "direct", "think", "reason", "read"])
    p.add_argument("--set", default="granite", choices=["granite", "formal"])
    p.add_argument("--k", type=int, nargs="+", help="loop counts; default: all of the mode")
    p.add_argument("--min-free", type=float, default=WEIGHTS + CONTEXT + USEFUL + RESERVE, help="GB of GPU memory that must be free before the model is loaded")
    p.add_argument("--wait", action="store_true", help="wait for room on the GPU instead of giving up, and hand it back when others need it")
    a = p.parse_args()
    dict(data=data, check=check_model, padding=padding, smoke=smoke, trial=trial, direct=run, think=run, reason=run, read=read)[a.what](a)


if __name__ == "__main__":
    main()
