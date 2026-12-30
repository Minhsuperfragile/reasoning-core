"""harder.py: every answer is worked out again from the text alone, and is not written there."""
import random
import re

import pytest

from experiments.real import harder as H

ALL = H.tasks()


def solve(task, q):
    s = [x.strip() for x in re.split(r"[.?]", q) if x.strip()]
    if task == "turn":
        at = H.AROUND.index(s[0].split()[-1])
        for x in s[1:]:
            at += dict(right=1, around=2, left=3).get(x.split()[-1], 0) if " turns " in x else 0
        return H.AROUND[at % 4]
    if task == "switch":
        return "yes" if (s[0].split()[-1] == "on") ^ (q.count(" flips ") % 2 == 1) else "no"
    if task == "order":
        under = {}
        for a, b in re.findall(r"(\w+) is heavier than (\w+)\.", q):
            under[a] = b
        a, b = re.search(r"Does (\w+) weigh more than (\w+)\?", q).groups()
        while a in under:
            a = under[a]
            if a == b:
                return "yes"
        return "no"
    if task == "linked":
        on = {s[0].split()[1]: s[0].split()[-1] == "on"}
        links = re.findall(r"The (\w+) lamp always does the (same|opposite) (?:as|of) the (\w+) lamp", q)
        for _ in links:
            on |= {a: on[b] == (x == "same") for a, x, b in links if b in on}
        return "yes" if on[re.search(r"Is the (\w+) lamp", q).group(1)] else "no"
    if task == "liar":
        # the one arrangement of liars that fits
        true, ans = {s[0].split()[0]: s[0].endswith("truth")}, None
        for a, x in re.findall(r"(\w+) says: ([^.]+)\.", q):
            claim = x.endswith(("truth", "on"))
            v = claim if true[a] else not claim
            if x.startswith("the "):
                ans = v
            else:
                true[x.split()[0]] = v
        return "yes" if ans else "no"
    if task == "sum":
        n = 0
        for x in s:
            if m := re.search(r" (has|gets|loses) (\d+) ", x):
                n += int(m.group(2)) * (-1 if m.group(1) == "loses" else 1)
        return n
    if task == "day":
        on = {"today": H.DAYS.index(s[0].split()[-1])}
        for a, n, w, b in re.findall(r"The (\w+) is (\d) days? (after|before) (?:the )?(\w+)", q):
            on[a] = on[b] + int(n) * (1 if w == "after" else -1)
        return H.DAYS[on[re.search(r"On which day is the (\w+)", q).group(1)] % 7]
    if task == "count":
        at = dict(re.findall(r"(\w+) is in the (\w+)\.", q)) | dict(re.findall(r"(\w+) goes to the (\w+)\.", q))
        return list(at.values()).count("garden")


@pytest.mark.parametrize("name", [k for k in ALL if not k.endswith("look")])
def test_answer_follows_from_the_text_and_is_not_written_there(name):
    task, r = name.split(".")[0], random.Random(1)
    for _ in range(200):
        s = H.W.square(ALL[name], r)
        y = [a for _, a in s]
        assert len({len(q.split()) for q, _ in s}) == 1
        assert y[0] not in y[1:] if task in H.W.BUMP else y[0] == y[3] != y[1] == y[2]
        for q, a in s:
            assert solve(task, q) == a, q
            body = q.split(" Reply ")[0].replace(".", " ").replace("?", " ").split()
            assert str(a) not in body


@pytest.mark.parametrize("name", [k for k in ALL if k.endswith("look")])
def test_look_up_twins_turn_with_either_fact(name):
    r = random.Random(1)
    for _ in range(100):
        y = [a for _, a in H.W.square(ALL[name], r)]
        assert y[0] == y[3] != y[1] == y[2]


def test_reading_an_answer():
    assert H.same(" Yes, the lamp is on", "yes") and H.same("7 coins", 7) and not H.same("17", 7) and not H.same("", "no")
    assert H.same("The lunch is on Friday.", "Friday") and not H.same("The lunch is on", "Friday")
    assert H.same(H.final("Step 1: Answer: no\n**Answer:** North."), "north") and H.final("no line") == ""


def last_state(task, q, solution):
    """The answer that the last state written in a worked solution amounts to."""
    lines = solution.split("\n")[:-1]
    if task == "turn":
        return re.search(r"Direction now: (\w+)\.$", lines[-1]).group(1)
    if task in ("switch", "linked", "liar"):
        asked = re.search(r"Is the (\w+)", q).group(1)
        return dict(on="yes", off="no")[re.search(rf"The {asked}(?: lamp)? now: (on|off)\.$", lines[-1], re.I).group(1)]
    if task == "order":
        a, b = re.search(r"Does (\w+) weigh more than (\w+)\?", q).groups()
        names = re.search(r"Order: (.*)\.$", [x for x in lines if "Order: " in x][-1]).group(1).split(" > ")
        return "yes" if names.index(a) < names.index(b) else "no"
    if task == "sum":
        return int(re.search(r"Total now: (\d+)\.$", lines[-1]).group(1))
    if task == "day":
        return re.search(r": (\w+)\.$", lines[-1]).group(1)
    if task == "count":
        return int(re.search(r"Count: (\d+)\.$", lines[-1]).group(1))


@pytest.mark.parametrize("task", list(H.TASKS))
def test_worked_example_ends_in_the_answer_of_its_text(task):
    answers = []
    for n in range(300):
        q, solution, y = H.example(f"{task}.2", n, "")
        true = solve(task, q)
        assert last_state(task, q, solution) == true, solution
        assert solution.endswith(f"Answer: {true}") and y == str(true)
        answers.append(y)
    if H.CHANCE[task] == .5 and task != "turn":  # copying the example's answer is a coin toss
        assert .4 < answers.count("yes") / len(answers) < .6
    else:
        assert max(map(answers.count, answers)) / len(answers) < .45  # count: the middle numbers are the likeliest, .375 of them one number
