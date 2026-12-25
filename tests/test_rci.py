import numpy as np

from rcore.rci import G, excess, parts, rci


def test_perfect_core_scores_one_and_useless_set_zero():
    r = np.random.default_rng(0); n = 200_000; guess = lambda: (r.random(n) < .25).astype(int)
    one = np.ones(n, int)
    assert abs(G(one, guess(), .25) - 1) < .02          # sufficient and necessary
    assert abs(G(one, one, .25)) < 1e-9                 # sufficient, not necessary
    assert abs(G(guess(), guess(), .25)) < .02          # necessary, not sufficient


def test_opposite_constant_answers_do_not_fake_a_core():
    gold = np.arange(1000) % 2
    yes, no = (gold == 1).astype(int), (gold == 0).astype(int)
    assert parts(yes, no, .5)[0] == 1.0                 # the plain joint score is fooled
    assert abs(G(yes, no, .5)) < 1e-9


def test_one_failing_skill_blocks_the_core():
    r = np.random.default_rng(1); n = 400
    one, guess = np.ones(n, int), lambda: (r.random(n) < .25).astype(int)
    R = [(guess(), one) for _ in range(5)]
    good = excess((one, guess()), R, np.full(n, .25)); bad = excess((guess(), guess()), R, np.full(n, .25))
    assert rci({"a": good, "b": good})["core"] and not rci({"a": good, "b": bad})["core"]


def test_selective_needs_evidence():
    from rcore.rci import g_draws, selective
    c = np.full(200, .25)
    good, idle = (np.ones(200, int), np.zeros(200, int)), (np.zeros(200, int), np.ones(200, int))
    assert abs(g_draws(good, c)[0] - 1) < 1e-9
    assert selective(g_draws(good, c), g_draws(idle, c, seed=1))[1] > 0
    assert selective(g_draws(good, c), g_draws(good, c, seed=1))[1] <= 0
