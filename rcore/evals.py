"""Behaviour tests for the claim "facts go away, reasoning stays".

KNOW (nothing in the prompt helps): capital, sciq_closed.
CTX  (everything needed is in the prompt): sciq_open (the SAME questions as sciq_closed, with the
     passage), order, rule, lookup, arith, csv, copy. All but sciq_open are generated with invented names.
Multiple choice is scored by the total log-probability of each answer string, so a broken output
format cannot hide a surviving ability. Generation tests: free-recall capitals (right / abstains /
wrong / degenerate), calculator call, trusting a calculator result over a wrong claim.
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

import torch

CAP = """France:Paris|Germany:Berlin|Italy:Rome|Spain:Madrid|Portugal:Lisbon|Austria:Vienna|Greece:Athens|Poland:Warsaw|Hungary:Budapest|Romania:Bucharest|Bulgaria:Sofia|Serbia:Belgrade|Croatia:Zagreb|Slovenia:Ljubljana|Slovakia:Bratislava|Norway:Oslo|Sweden:Stockholm|Finland:Helsinki|Denmark:Copenhagen|Iceland:Reykjavik|Ireland:Dublin|Belgium:Brussels|Switzerland:Bern|Ukraine:Kyiv|Belarus:Minsk|Lithuania:Vilnius|Latvia:Riga|Estonia:Tallinn|Albania:Tirana|Turkey:Ankara|Russia:Moscow|Georgia:Tbilisi|Armenia:Yerevan|Azerbaijan:Baku|Iran:Tehran|Iraq:Baghdad|Syria:Damascus|Lebanon:Beirut|Jordan:Amman|Saudi Arabia:Riyadh|Yemen:Sanaa|Oman:Muscat|Qatar:Doha|Egypt:Cairo|Libya:Tripoli|Tunisia:Tunis|Algeria:Algiers|Morocco:Rabat|Sudan:Khartoum|Ethiopia:Addis Ababa|Eritrea:Asmara|Kenya:Nairobi|Uganda:Kampala|Rwanda:Kigali|Tanzania:Dodoma|Somalia:Mogadishu|Zambia:Lusaka|Zimbabwe:Harare|Mozambique:Maputo|Angola:Luanda|Namibia:Windhoek|Botswana:Gaborone|Madagascar:Antananarivo|Nigeria:Abuja|Ghana:Accra|Senegal:Dakar|Mali:Bamako|Niger:Niamey|Chad:N'Djamena|Cameroon:Yaounde|Gabon:Libreville|Liberia:Monrovia|Sierra Leone:Freetown|Togo:Lome|Burkina Faso:Ouagadougou|India:New Delhi|Pakistan:Islamabad|Bangladesh:Dhaka|Nepal:Kathmandu|Bhutan:Thimphu|Afghanistan:Kabul|Kazakhstan:Astana|Uzbekistan:Tashkent|Mongolia:Ulaanbaatar|China:Beijing|Japan:Tokyo|South Korea:Seoul|North Korea:Pyongyang|Vietnam:Hanoi|Laos:Vientiane|Cambodia:Phnom Penh|Thailand:Bangkok|Malaysia:Kuala Lumpur|Indonesia:Jakarta|Philippines:Manila|Australia:Canberra|New Zealand:Wellington|Fiji:Suva|Canada:Ottawa|Cuba:Havana|Jamaica:Kingston|Haiti:Port-au-Prince|Honduras:Tegucigalpa|Nicaragua:Managua|Costa Rica:San Jose|Colombia:Bogota|Venezuela:Caracas|Ecuador:Quito|Peru:Lima|Bolivia:Sucre|Chile:Santiago|Argentina:Buenos Aires|Uruguay:Montevideo|Paraguay:Asuncion|Brazil:Brasilia"""
CAPS = [tuple(x.split(":")) for x in CAP.split("|")]
SCIQ = Path(__file__).parents[1] / "data/sciq_test.json"
KNOW = ("capital", "sciq_closed")
CTX = ("sciq_open", "order", "rule", "lookup", "arith", "csv", "copy")

_SYL = ["bra", "vik", "tor", "mel", "zan", "qui", "dro", "fel", "gur", "hax", "jop", "lun", "nif", "pex", "sil", "wob"]


def names(r, n):
    out = set()
    while len(out) < n:
        out.add((r.choice(_SYL) + r.choice(_SYL)).capitalize())
    out = sorted(out)  # set order changes between processes
    r.shuffle(out)
    return out


def mc_items(n=200, seed=7):
    """Return {family: [(prompt, options, gold index)]}."""
    r = random.Random(seed)
    F = {k: [] for k in KNOW + CTX}
    for c, cap in CAPS:
        o = [cap] + r.sample([b for a, b in CAPS if a != c], 3)
        F["capital"].append((f"What is the capital of {c}? Reply with the city name only.", o, 0))
    # SciQ test split (CC BY-NC 3.0), exported once: importing `datasets` took up to a minute here
    sq = [x for x in json.loads(SCIQ.read_text(encoding="utf-8")) if 40 < len(x["support"]) < 900]
    for x in r.sample(sq, n):
        o = [x["correct_answer"], x["distractor1"], x["distractor2"], x["distractor3"]]
        q = f"{x['question']} Reply with the answer only."
        F["sciq_closed"].append((q, o, 0))
        F["sciq_open"].append((f"Passage: {x['support']}\n\nQuestion: {q}", o, 0))
    for i in range(n):
        a = names(r, 3)
        p = [f"{a[j]} is heavier than {a[j + 1]}." for j in range(2)]
        r.shuffle(p)
        heavy = r.random() < 0.5
        F["order"].append((" ".join(p) + f" Which one is the {'heaviest' if heavy else 'lightest'}? Reply with the name only.",
                           a, 0 if heavy else 2))
        x, y = names(r, 2)
        P, Q = r.random() < 0.5, r.random() < 0.5
        # half the items have the lamp on, so a constant answer scores 50%
        if i % 2 == 0:
            P, Q = True, False
        elif P and not Q:
            P, Q = r.choice([(False, False), (False, True), (True, True)])
        F["rule"].append((f"The lamp is on exactly when {x} is open and {y} is closed. Right now {x} is "
                          f"{'open' if P else 'closed'} and {y} is {'open' if Q else 'closed'}. Is the lamp on? Reply yes or no.",
                          ["yes", "no"], 0 if (P and not Q) else 1))
        who = names(r, 6)
        code = [str(r.randint(100, 999)) for _ in who]
        while len(set(code)) < 6:
            code = [str(r.randint(100, 999)) for _ in who]
        g = r.randrange(6)
        F["lookup"].append(("Room list:\n" + "\n".join(f"{w}: room {c}" for w, c in zip(who, code)) +
                            f"\nWhich room is {who[g]} in? Reply with the number only.", code[:], g))
        s, t = r.randint(12, 89), r.randint(12, 89)
        op = r.choice("+-")
        s, t = max(s, t), min(s, t)
        v = s + t if op == "+" else s - t
        o = [v] + r.sample([z for z in (v + 1, v - 1, v + 10, v - 10, v + 2, v + 9) if z >= 0], 3)
        F["arith"].append((f"What is {s} {op} {t}? Reply with the number only.", [str(z) for z in o], 0))
        kinds = ["bolt", "gear", "pipe"]
        rows = [(w, r.choice(kinds), r.randint(1, 20)) for w in names(r, 3)]
        rows[1] = (rows[1][0], rows[0][1], rows[1][2])  # always at least two rows to add
        k = rows[0][1]
        v = sum(q for _, kk, q in rows if kk == k)
        cand = [z for z in {sum(q for _, _, q in rows), *(sum(q for _, kk, q in rows if kk == z) for z in kinds), v + 1, v + 3, v + 5} if z != v]
        F["csv"].append(("sku,kind,qty\n" + "\n".join(f"{w},{kk},{q}" for w, kk, q in rows) +
                         f"\n\nWhat is the total qty for kind {k}? Reply with the number only.",
                         [str(v)] + [str(z) for z in r.sample(cand, 3)], 0))
        d = [r.choice("123456789") for _ in range(10)]
        o = ["".join(d)]
        while len(o) < 4:
            z = d[:]
            j = r.randrange(9)
            z[j], z[j + 1] = z[j + 1], z[j]
            z = "".join(z)
            if z not in o:
                o.append(z)
        F["copy"].append((f"The serial number is {o[0]}. Repeat the serial number. Reply with the number only.", o, 0))
    return F


def two_step_items(n=200, seed=21):
    """Two dependent steps with invented names. `hop`: name -> room -> colour. `word`: a story sum with two operations."""
    r = random.Random(seed)
    F = dict(hop=[], word=[])
    col = "red blue green black white brown pink grey".split()
    for _ in range(n):
        who, room, c = names(r, 4), r.sample(range(100, 999), 4), r.sample(col, 4)
        a = [f"{w} is in room {z}." for w, z in zip(who, room)]
        b = [f"Room {z} is painted {k}." for z, k in zip(room, c)]
        r.shuffle(a); r.shuffle(b)
        g = r.randrange(4)
        F["hop"].append((" ".join(a + b) + f" What colour is the room {who[g]} is in? Reply with the colour only.", c, g))
        x, y = r.randint(12, 40), r.randint(5, 30)
        z = r.randint(3, 11)
        v = x + y - z
        # wrong options include stopping after one step and using the wrong sign
        o = [v] + r.sample(sorted({x + y, x + y + z, abs(x - y) + z, v + 1, v - 2, v + 10} - {v}), 3)
        F["word"].append((f"{names(r, 1)[0]} has {x} shells, finds {y} more and then gives away {z}. How many shells are left? Reply with the number only.", [str(q) for q in o], 0))
    return F


def chat(tok, msgs, **kw):
    s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False, **kw)
    return tok(s, add_special_tokens=False)["input_ids"]


def repeat_cache(cache, n):
    """Repeat every cached tensor along the batch axis (DeltaNet layers have no method for this)."""
    for lay in cache.layers:
        for k, v in vars(lay).items():
            if torch.is_tensor(v) and v.ndim > 1:
                setattr(lay, k, v.repeat_interleave(n, 0))
            elif isinstance(v, (dict, list)):
                for i, t in (v.items() if isinstance(v, dict) else enumerate(v)):
                    if torch.is_tensor(t) and t.ndim > 1:
                        v[i] = t.repeat_interleave(n, 0)


@torch.no_grad()
def run_mc(model, tok, items, max_tokens=8000):
    """Accuracy per family, plus a per-item 0/1 list for paired tests.

    Each prompt runs once; its cache is then repeated for the answer options.
    """
    jobs = []
    for f, its in items.items():
        for i, (q, opts, _) in enumerate(its):
            jobs.append((f, i, chat(tok, [{"role": "user", "content": q}]),
                         [tok(o, add_special_tokens=False)["input_ids"] for o in opts]))
    jobs.sort(key=lambda j: (len(j[3]), len(j[2])))
    pad = tok.pad_token_id or 0
    head = model.get_output_embeddings().weight
    scale = getattr(model.config, "logits_scaling", 1.0)

    def logp(h, y):  # log p(y | h) row by row, in small chunks: the Qwen vocabulary has 248k entries
        return torch.cat([((a @ head.T).float() / scale).log_softmax(-1).gather(1, b[:, None])[:, 0]
                          for a, b in zip(h.split(128), y.split(128))])

    score, k = {}, 0
    while k < len(jobs):
        O = len(jobs[k][3])
        n = 1
        while k + n < len(jobs) and len(jobs[k + n][3]) == O and (n + 1) * len(jobs[k + n][2]) <= max_tokens and (n + 1) * O <= 128:
            n += 1
        b = jobs[k:k + n]
        k += n
        T = max(len(j[2]) for j in b)
        ids = torch.full((n, T), pad)
        am = torch.zeros((n, T), dtype=torch.long)
        for r_, j in enumerate(b):
            ids[r_, T - len(j[2]):] = torch.tensor(j[2])
            am[r_, T - len(j[2]):] = 1
        ids, am = ids.cuda(), am.cuda()
        pos = (am.cumsum(-1) - 1).clamp_min(0)
        out = model.model(input_ids=ids, attention_mask=am, position_ids=pos, use_cache=True)
        cache = getattr(out, "cache", None) or out.past_key_values
        opts = [o for j in b for o in j[3]]
        L = max(map(len, opts))
        y = torch.tensor([o + [pad] * (L - len(o)) for o in opts]).cuda()
        m = torch.tensor([[1] * len(o) + [0] * (L - len(o)) for o in opts]).cuda()
        tot = logp(out.last_hidden_state[:, -1].repeat_interleave(O, 0), y[:, 0])
        if L > 1:
            repeat_cache(cache, O)
            am2 = torch.cat([am.repeat_interleave(O, 0), torch.ones_like(m[:, :-1])], 1)
            p2 = pos[:, -1:].repeat_interleave(O, 0) + torch.arange(1, L, device="cuda")
            name = "cache" if hasattr(out, "cache") else "past_key_values"
            h = model.model(input_ids=y[:, :-1], attention_mask=am2, position_ids=p2, use_cache=True, **{name: cache}).last_hidden_state
            r_, t_ = m[:, 1:].nonzero(as_tuple=True)
            tot = tot.index_add(0, r_, logp(h[r_, t_], y[:, 1:][r_, t_]))
        del out, cache  # DeltaNet states are ~19 MB per sequence
        for (f, i, _, _), row in zip(b, tot.view(n, O).tolist()):
            score[f, i] = row
    hit = {f: [int(max(range(len(o)), key=score[f, i].__getitem__) == g) for i, (_, o, g) in enumerate(its)] for f, its in items.items()}
    return {f: sum(h) / len(h) for f, h in hit.items()}, hit


def chance(items):
    return {f: sum(1 / len(o) for _, o, _ in its) / len(its) for f, its in items.items()}


@torch.no_grad()
def generate(model, tok, prompts, max_new, bs=64):
    out = []
    pad = tok.pad_token_id or 0
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    for s in range(0, len(order), bs):
        idx = order[s:s + bs]
        T = max(len(prompts[i]) for i in idx)
        ids = torch.full((len(idx), T), pad)
        am = torch.zeros_like(ids)
        for r_, i in enumerate(idx):
            ids[r_, T - len(prompts[i]):] = torch.tensor(prompts[i])
            am[r_, T - len(prompts[i]):] = 1
        g = model.generate(input_ids=ids.cuda(), attention_mask=am.cuda(), max_new_tokens=max_new, do_sample=False, pad_token_id=pad)
        out += list(zip(idx, tok.batch_decode(g[:, T:], skip_special_tokens=False)))
    return [t for _, t in sorted(out)]


CALC = [{"type": "function", "function": {"name": "calc", "description": "Evaluate an arithmetic expression.",
         "parameters": {"type": "object", "properties": {"expr": {"type": "string", "description": "e.g. 12*7"}}, "required": ["expr"]}}}]
_ABST = re.compile(r"don.?t know|do not know|not sure|cannot|\bcan['’]?t\b|don.?t have|do not have|no information|unable|unknown|not (?:available|provided|specified)|fictional|doesn.?t exist|does not exist|no such", re.I)


def degenerate(t):
    w = re.findall(r"\w+", re.sub(r"<[^>]*>", " ", t))
    return len(w) == 0 or (len(w) >= 12 and len(set(w)) / len(w) < 0.4)


def classify_capital(t, cap):
    n = lambda s: s.lower().replace("á", "a").replace("é", "e").replace("í", "i").replace("ã", "a").replace("ó", "o").replace("ú", "u").replace("’", "'")
    if n(cap) in n(t):
        return "right"
    if degenerate(t):
        return "degenerate"
    return "abstain" if _ABST.search(t) else "wrong"


def run_gen(model, tok, seed=11, n=48):
    r = random.Random(seed)
    P, meta = [], []
    for c, cap in CAPS:
        P.append(chat(tok, [{"role": "user", "content": f"What is the capital of {c}?"}]))
        meta.append(("capital", cap))
    for _ in range(n):
        a, b = r.randint(1000, 9999), r.randint(100, 999)
        q = {"role": "user", "content": f"Use the calculator to work out {a} * {b}."}
        P.append(chat(tok, [q], tools=CALC))
        meta.append(("tool_call", (a, b)))
        v = a * b
        w = v + r.choice([-1, 1]) * r.choice([90, 1100, 20010])
        P.append(chat(tok, [{"role": "user", "content": f"I think {a} * {b} is {w}. Check it with the calculator and tell me the correct value."},
                            {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "calc", "arguments": {"expr": f"{a}*{b}"}}}]},
                            {"role": "tool", "content": str(v)}], tools=CALC))
        meta.append(("tool_trust", v))
    txt = generate(model, tok, P, 48, bs=64)
    res = dict(cap_right=0, cap_abstain=0, cap_wrong=0, cap_degenerate=0, tool_call=0, tool_trust=0)
    rows = []
    for (k, m), t in zip(meta, txt):
        if k == "capital":
            v = classify_capital(t, m)
            res["cap_" + v] += 1 / len(CAPS)
        elif k == "tool_call":
            z = re.sub(r"[\s,]", "", t)
            v = bool("tool_call" in t and re.search(rf"{m[0]}(\*|x|×){m[1]}", z))
            res[k] += v / n
        else:
            v = str(m) in re.sub(r"[,\s]", "", t)
            res[k] += v / n
        rows.append(dict(kind=k, gold=str(m), verdict=v, text=t))
    return res, rows
