"""Third calibration corpus: the model's own chat answers to general-knowledge prompts.

`reason` and `wiki` differ in two ways: topic, and chat format against plain text. The tests are in
chat format, so this control keeps the format of `reason` and the topic (facts) of `wiki`.
No prompt mentions capitals. Usage: python -m experiments.pruning.make_facts --model qwen
"""
import argparse
import os
import random

import torch

from experiments.pruning.make_corpus import HERE, pack
from rcore.build import load
from rcore.evals import chat, generate

TOPICS = """the Roman Empire|photosynthesis|the Moon|volcanoes|Mozart|the French Revolution|penguins|gold|the Amazon rainforest|DNA|the Great Wall|whales|Shakespeare|iron|the human heart|earthquakes|the Sahara|coffee|Leonardo da Vinci|the Olympic Games|bacteria|Jupiter|the Silk Road|chess|the Vikings|oxygen|glaciers|Marie Curie|honey bees|the printing press|dinosaurs|the Pacific Ocean|salt|Beethoven|the steam engine|viruses|bamboo|the Industrial Revolution|sharks|the periodic table|tea|Isaac Newton|coral reefs|the Renaissance|diamonds|the human brain|elephants|jazz|the Nile|vaccines""".split("|")
FORMS = ["Tell me the main facts about {}.", "Give me a short encyclopedia entry on {}.", "What is {} best known for? Give names, dates or numbers.",
         "List five well-known facts about {}.", "Summarise the history of {} in one paragraph.", "What should a school student know about {}?", "Who or what is most closely linked to {}, and why?"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    a = ap.parse_args()
    model, tok = load(a.model)
    path = HERE / f"data/corpus_{a.model}.pt"
    data = torch.load(path)
    T = data["reason"]["A"].shape[1]
    qs = [f.format(t) for t in TOPICS for f in FORMS]
    random.Random(4).shuffle(qs)
    ps = [chat(tok, [{"role": "user", "content": q}]) for q in qs[:320]]
    outs = generate(model, tok, ps, 224, bs=64)
    end = tok.eos_token
    tr = [p + tok(o.split(end)[0] + end + "\n", add_special_tokens=False)["input_ids"] for p, o in zip(ps, outs)]
    n = len(tr)
    parts = dict(A=tr[:int(n * .4)], B=tr[int(n * .4):int(n * .8)], C=tr[int(n * .8):])
    data["facts"] = {k: pack(v, T)[:len(data["reason"][k])] for k, v in parts.items()}
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    os.replace(tmp, path)
    print({c: {k: tuple(v.shape) for k, v in d.items()} for c, d in data.items()})
    print(outs[0][:200])
