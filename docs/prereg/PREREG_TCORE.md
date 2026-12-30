# Criteria written before the run: small transformer (2026-12-25)
*Translated from the Vietnamese original, PREREG_TCORE.md at commit edc6ed7. File names in the text are those of that commit.*

Written before training any model. The data and the training were changed three times (once on 2026-12-25, twice on 2026-12-26). The first two changes came before RCI had been measured on any model; the third came after the RCI of `plain` and `shared` at seeds 0–1 had been seen. See "Changes" at the end. Code: `run_tcore.py`, `tcore/`.

## Question

On a network with one hidden layer, RCI recognises a core planted by gradient (section 10 of the report, last part). In a transformer, where attention also learns and there are several layers, does that still hold? If it does, does a normally trained transformer look like the kind with a core or the kind without one?

## Design

- Model: decoder-only transformer, 4 layers, d = 256, 4 heads, RoPE-style positions, SwiGLU MLP with 1024 neurons per layer (4096 measured neurons). Word-level tokenizer.
- Data generated at random, the same source for every model: 6 skills (table below) and 312 memorised facts (`fact`): 24 subjects, each with 12 attributes and one link. The first token is the task name, the last token is the thing being asked. The answer is one token. The model does not see the 4 choices; they are used only for scoring.
- Answers are not skewed towards numbers: `order`, `rule`, `track` answer with names or number labels; `hop` adds the "subject" type; `arith`, `count` answer with digits or numbers written as words; the facts have all four types.
- Skill test questions never appear in training, **not even in a different wording** (those whose question key is divisible by 5 after hashing). The key describes the problem: it ignores sentence order, blanks, digits versus words, and the order of the terms.
- Fact test questions test exactly the facts that were learned, because that is the definition of memorisation.

| Skill | Question | Depth |
|---|---|---|
| `order` | a shuffled chain of 6 elements, asked for positions 2 to 5 | – |
| `hop` | 10 shuffled edges (two cycles of 5 elements each), follow k steps | k |
| `rule` | two operations, each with its own random table for every question; apply k times | k |
| `track` | "i j": put item i into box j or onto item j; 11 sentences, a later sentence about i replaces the earlier one; asked which box the last item q is in | k |
| `arith` | a number, then k additions or subtractions | k |
| `count` | how many times a name appears among 12 names | – |

**Depth.** Training and the main test questions use k = 1–2. The deep test questions use k = 3–4, which no model has seen. The question length does not change with k, thanks to blanks (`hop`, `rule`, `arith`) or a fixed number of sentences (`track`), so failing at k = 3–4 is not due to longer questions.

**2×2 table.** Half of the fact questions in training (24 links) have the same form as `hop` questions, but the first token is `fact` and the starting point is not in the edges, so the answer has to come from memory. This gives four cells with the same layout, the same length and the same answer types:

| | 1 step | 2 steps |
|---|---|---|
| **Facts given in the question** | look-up | reasoning |
| **Facts memorised** | recall | reasoning over knowledge (never trained) |

The model very likely cannot do the last cell. It is not put into training, because then the gradient would have to go into both neuron groups and the planted core would no longer be clear-cut. Any cell where the original model is below 0.9 is left blank.

**Shortcuts.** `tests/test_shortcuts.py` tries 51 cheap rules (left/right side, stopping early, the most mentioned item, learned position habits…) and requires each rule to be right no more than 0.40 of the time; chance is 0.25. The stop-early rule is scored only on questions of 2 steps or more. The highest at present is 0.37, on `rule`: applying a permutation twice often returns to the starting point.

| Type | Group P (first 25% of each layer) learns from | The rest learns from | Answer known in advance |
|---|---|---|---|
| `routed` | only the 6 skills | only the facts | has a reasoning core |
| `shared` | everything | does not learn (stays at initialisation) | has a shared part, but not one specific to reasoning |
| `split` | (no P) each skill has its own 10% of each layer | only the facts (last 40%) | no shared part |
| `plain` | everything | everything | unknown: this is the main question |

Only MLP neurons are routed. Attention, embeddings and norms learn from every question, as in a real model, so attention can take over part of P's work.

Noise penalty: during training, a neuron is penalised for the energy it emits on questions it is not taught (coefficient 1, computed on 1/4 of the questions). The penalty only changes the input weights of that neuron itself. For `plain` and `shared` it is 0.

Training: Adam without weight decay, lr 1e-3, batch 1024, at most 20,000 steps. Stop when every task reaches ≥ 0.98 on the validation questions (seed 4242, different from the test questions' seed 777) at two consecutive checks.

Measurement: exactly as for Granite and OLMoE. The final version of κ (upper bound, averaged over skills, λ = 0) and energy; prune 12% per round and re-score; each layer keeps at least 2%. Calibration: 256 questions per visible skill, taken from the training portion of the questions. 20 random sets matched in count layer by layer. The three conditions for "has a core" are as in section 10 of the report.

## Run plan

1. **Trial, seeds 0 and 1** (not used for conclusions): see whether the models can learn and how long it takes. After this step **training** may be changed (number of steps, lr, model size) but not the measurement or the criteria. Every change is written at the end of this file before scoring.
2. **Official scoring, seeds 10–19**, all four types.
3. A model below 0.9 on any task is excluded and the number is reported. If one type has more than 3/10 excluded, fix the training on seeds 0–1 and then score again on new seeds 20–29.

## Criteria

The main keep size is **25%**, equal to the size of P; 50% is secondary.

1. **The index passes** if, when given exactly the planted set: `routed` is declared "has a core" ≥ 9/10; `shared`, `split`, `plain` ≤ 1/10 each.
2. **The search passes** (κ and energy judged separately, without being told P): `routed` ≥ 9/10; `shared`, `split` ≤ 1/10. Also report the fraction of P that lies in K (random: 0.25).
3. **The main question**, read only when 1 and 2 pass with κ. Compare *the knowledge remaining when only K is kept* (κ, keep 25%) between `plain` and `routed`, with a 95% Welch confidence interval over seeds:
   - upper bound of (`plain` − `routed`) below 0.10 → "`plain` is as cleanly separated as the planted core";
   - lower bound above 0 → "`plain` is less cleanly separated than the planted core";
   - otherwise → undetermined.
   Report together with the number of times `plain` is declared "has a core". Reference from the one-hidden-layer network: 0.57 versus 0.13.
4. **What the found set may be called** (κ, keep 25%, set chosen with `hop` hidden). Measure what is lost when that set is removed, minus the random sets, in each 2×2 cell, then take two differences within each model:
   - *source* = (in the question, 2 steps) − (memorised, 1 step);
   - *number of steps* = (in the question, 2 steps) − (in the question, 1 step).

   A difference "passes" when the lower bound of the 95% confidence interval (t, over seeds) is greater than 0.
   - Both pass → it may be called a "reasoning core".
   - Only *source* passes → it may only be called "the part that processes facts given in the question", even if criteria 1–3 pass.
   - *Source* does not pass → it may not be called a part specific to reasoning.
   - For each difference, take the cell of the two that loses less (before subtracting random), then average over the models. If this number is 0.9 or more, the difference is saturated: record "cannot be determined".

   This criterion is not used to judge whether the measurement is right or wrong: `routed` plants the core for *all* skill questions, including one-step questions, so its *number of steps* difference has no answer known in advance.

**How to read a failure:**
- If `routed` fails criterion 1 because removing P does not break the skills (attention or the rest takes over), then it is the way of planting the core that is broken, not yet the measurement. Report it as such and do not read criterion 3.
- If `shared` or `split` is wrongly accepted, then the measurement is broken.

## Also reported, with no threshold

- Accuracy by depth 1–4. Depths 3–4 are **not** used to exclude models or to declare a core: a 4-layer model that answers immediately with one token can only do a limited number of computation steps, so failing there does not prove rote learning.
- Results by answer type (names, digits, numbers written as words), to know whether K leans towards numbers.
- If time remains: `routed` with leak 0.01; 0.1; 0.3 (`--leak`), seeds 10–14, to know how clear-cut the core must be before the measurement can see it.

## Weaknesses known in advance

- 4-layer model, synthetic tasks. "Knowledge" is only 312 memorised sentences, "reasoning" is short multiple-choice tasks.
- Attention is not routed and not measured.
- `shared` leaves 75% of the neurons in a random state, unlike a real model.
- Fact test questions are the same as the ones learned; skill test questions are not.
- "Multi-step" here is only two steps, so the *number of steps* difference is a comparison between one and two look-ups.
- The question format was chosen because the model could learn it. The conclusions hold only for this format.
- `hop`, `rule`, `track` may rely heavily on attention, which is the part not measured.
- 2-step questions are harder, so they may break more easily under any intervention. Subtracting the random sets removes this only in part.
- The list of shortcuts contains only the ones that were thought of.

- In `routed` and `split`, the noise penalty teaches each group to be silent outside its own work. The planted core is therefore clearer than a core that might form on its own, so recognising `routed` is a necessary condition, not a sufficient one, for trusting the result on `plain`.
- In the 2×2 table, the two rows also differ in the first token (`hop` or `fact`), so the *source* difference may contain part of the effect of this token.

## Changes

**2026-12-25, before training any model.** Reason: the first version of the data had shortcuts and leakage. The first three rows were measured on 4,000 test questions per form; `track` and `count` were found by reading the code.

| Task | Problem | Fix |
|---|---|---|
| `arith` | 81% of test questions had the same set of numbers in the portion allowed for training, differing only in digits/words; 98% if swapping the two addends is counted too | key by the set of terms; at most 3 operations |
| `order` | "first", "last" were 100% solvable by looking at which side of the `>` sign an element is on | ask only for the four middle positions |
| `hop` | picking an element that appears only on the right-hand side was right 50% of the time | edges arranged in cycles, every element appears on both sides |
| `track` | only the last mention needed to be found | the new place depends on the current place of another item |
| `count` | the numbers 0 and 10–12 were among the choices but never the answer; question length varied | choices 1–9, always 12 names |

Added: the `rule` skill, depth, the 2×2 table, criterion 4, the anti-shortcut test. Because there are 6 skills, in `split` the facts are left with 40% of the neurons instead of 50%. Criteria 1–3, the way of choosing sets and the model size did not change.

**2026-12-26, after the first trial run, before RCI was measured on any model.** The first trial run (seed 0, four types) was stopped partway because the models could not learn the four look-up tasks; no RCI measurement came from it. The plan only allowed changing the training after this step, but the data had to be changed too. This is a **deviation from the plan**. The measurement, the keep sizes and the thresholds of criteria 1–4 did not change. Only the "2–3 steps" cell became "2 steps", following the new depths.

| Change | Reason |
|---|---|
| Routing blocks the gradient only at the neuron weights, not the part flowing back to attention and embeddings | blocking both left `routed` and `split` unable to learn any task |
| RoPE instead of learned positions; embeddings initialised with standard deviation 1 | small embeddings left the facts stuck at 0.67 |
| The thing being asked comes at the end of the question; `?`, `:`, `=`, `>` removed | the last token being the same in every question kept the look-up from forming |
| Look-up tasks use 50 symbols instead of 240 | with 240, the model was still guessing in the time tried |
| Depth 1–2, additionally tested at 3–4 (before: 1–3 and 4–5); cycles of 5 elements instead of 6 | depth 3 was learned too slowly |
| Each subject has 12 attributes (before: 1) | to keep enough facts with only 24 subjects |
| `track` redesigned | the old version was stuck at chance level, even when run alone and cut down to 4 moves |
| `rule`: the first operation stands right next to the starting point | the model once got stuck at 0.60: it ignored which operation was asked for |
| lr 1e-3, batch 1024, at most 20,000 steps | with batch 256 at this lr, whether it learned was a matter of luck |

The choices above rest only on the training accuracy of `plain` and `routed`, not yet on any measurement.

**2026-12-26, second time, after the trial measurement on seeds 0–1.** Eight models had been trained with the changes above. `plain` and `shared` learned every task (4/4 models). `routed` and `split` failed on all four: the four look-up tasks were still at guessing. The weights of `routed` blew up by tens to thousands of times, because each group made noise on the other group's questions and then the two swamped each other. **The RCI of `plain` and `shared` had been seen before this change**, that of `routed` and `split` had not. The old results are in `results/tcore/trial_a/`.

| Change | Reason |
|---|---|
| Added the noise penalty | without it, the groups swamp each other and the look-up does not form |
| Learned link questions begin with `fact` instead of `hop` | the fact group could not tell the two kinds of question apart, so it emitted answers on real `hop` questions too |

Tried and not sufficient when used alone: capping neuron magnitude, the cap together with eps 1e-5, weight decay 1, and the noise penalty without changing the first token. These choices rest only on training accuracy, not on RCI. The measurement and the thresholds of criteria 1–4 did not change.

**2026-12-26, trial-run results with the final version (seeds 0–1), nothing further changed.** All eight models learned. Given exactly the planted set: `routed` 2/2, the other three types 0/2. Searching on its own with keep 25%: κ accepts `routed` 0/2; energy accepts `routed` 1/2 and wrongly accepts `split` 1/2. Two seeds are not enough to score, but if the search method stays as it is, criterion 2 will very likely fail, and criterion 3 will not be read. Any change to the search method or to the three conditions after this point is a deviation from the plan (the plan only allows changing the training), must be recorded here and scored on unused seeds.

**2026-12-26, extra analysis on seeds 0–1, after seeing the results above.** Exploratory only; criteria 1–4, κ, energy and the keep sizes do not change.

- **Added an overlap test** (`run_tcore.py overlap`): remove just enough neurons to lose half of one skill, then see how much the other skills lose. A cell that needs more than 10% of the neurons removed (the size of one private group of `split`) is not considered. This 10% level was chosen after seeing the data. No threshold set yet.
- **Result:** `routed` 0.15, `split` 0.03, the same skill with different symbols about 0.97 (ranked by energy). Ranking by κ is left out of this reading because it gives 0.36 on `split`.
- **Consequence:** the "has a reasoning core" cell for `routed` in the design table overstates. `routed` guarantees that the skills are separate from the knowledge, not that the skills share neurons. Criteria 1 and 2 therefore cannot test the "shared" part of the claim, and a type of model with a genuinely shared part is needed before official scoring.
- **Tried, not used:** κ minus λ times the score on half of the facts, with λ = 0.25; 0.5; 1, at seed 0. Every level drove the hidden `arith` to chance level at keep 25% in `routed`.

**2026-12-26, trial of a narrow planted region, written before the results.** `routed` with P = 5% and 2.5% of each layer (`--p`), seed 0. Purpose: see whether narrowing P forces the skills to share neurons, to obtain a specimen that "has a shared core". Exploratory only, one seed per size. How to read:

- *Learned:* every task at 0.9 or above.
- *Shared:* the overlap test, ranked by energy, gives an "other skills" average of 0.5 or above, with at least 5/10 cells assessable.
- *Extra control:* the narrower P is, the more removing a few neurons means removing a large part of P, so every task may break together even if each task has its own circuit. So also compare with removing the same number of neurons drawn at random **within P**. If the random set within P also breaks the tasks as much as the chosen set, the result is "P is too tight", not evidence of a common core.
- Only if all three pass is it worth running more seeds. If not, move to designing tasks that need one common operation.

**2026-12-26, narrow planted region results: failed.** One seed (0) per size, read by the rule written above.

| P | Learned | Other skills breaking along (energy) | Assessable cells | Passed |
|---|---|---|---|---|
| 5% | yes (lowest 0.99) | 0.10 | 4/10 | no |
| 2.5% | yes (lowest 0.96) | 0.15 | 3/10 | no |

- **The skills do not share neurons but leave the MLP.** Freezing all MLP neurons (extra measurement, not preregistered): at P = 2.5%, `track` loses only 0.01, `rule` 0.15, `hop` 0.33, `order` 0.46; at P = 5% they are 0.10; 0.38; 0.18; 0.96 respectively. In `plain`, every task loses 0.97 or more. All that remains is attention, embeddings and norms, so the look-ups have moved there.
- `arith` and `count` still need the MLP (they lose 0.94 or more), but each task uses its own neurons: breaking one task makes the other skills lose 0.03–0.06 on average.
- The RCI of P drops to +0.10 and +0.04 but still meets all three conditions. So the three conditions can be met both when there is no shared part and when most skills barely need P.

**2026-12-26, two task suites, "same operation" and "different operations", written before training.** `--suite same|diff`, `routed`, P = 25%, seed 0. Six tasks, each finding two digits a, b in its own way and then answering T[a][b]:

| Task | How a, b are found |
|---|---|
| `look`, `back` | look up two names among six "name number" or "number name" pairs |
| `mix` | one number given, one number to be looked up |
| `both` | look up a name and a subject |
| `place` | two positions in a sequence of eight numbers |
| `pick` | look up one name to get both numbers |

- *Same operation:* the six tasks share one table T. *Different operations:* one table per task. T is a random 10×10 Latin square, so knowing one operand says nothing about the answer. The questions of the two suites are identical, only the tables differ.
- *Differs from the original proposal* (addition, subtraction, taking the larger number): subtraction is addition with the negated number so they could share a circuit on their own, and "the larger number" is always one of the two operands.
- *Limitation:* table T is memorised (all 100 pairs during training); what is held out for testing is the surrounding question. The "different operations" suite has to remember six times as many cells, so it may be harder. This is a specimen for testing the yardstick, not a specimen of reasoning.

How to read:

1. *Learned:* every task at 0.9 or above.
2. *Needs the MLP:* freezing the whole MLP makes each skill lose 0.9 or more.
3. *Separable:* the overlap test (energy, at least 5/10 cells) gives "other skills" of 0.5 or above for "same operation" and no more than 0.25 for "different operations".
4. If 1–3 pass: look at the RCI of P. If RCI also declares "different operations" to have a core, then the three conditions are not sufficient, and the overlap test must become the fourth condition.

If "same operation" does not pass item 3, then the model has learned a separate circuit for each task although the operation is one. One seed per suite, exploratory only.

**2026-12-26, results of the two task suites: not yet comparable, because "different operations" did not learn.** One seed (0) per suite, read by the rule written above.

| | Same operation | Different operations |
|---|---|---|
| 1. Learned | yes (lowest 0.99; 12,000 steps) | **no** (four tasks 0.35–0.55, `pick` 0.70, `place` 1.00; all 20,000 steps used up) |
| 2. Needs the MLP | yes (loses 0.97 or more) | not considered |
| 3. Other skills breaking along | 0.53, all 10/10 cells (0.5 or above required) | not considered |
| 4. RCI of P | +0.97, fails condition 3 | not measured |

- **"Same operation" only just meets the threshold, because the operation was learned twice** (extra measurement, not preregistered). The tasks split into two groups. The sets of `look`, `both` lie mainly in layer 4; breaking them makes `mix`, `pick`, `place` lose only 0.00–0.01. The sets of `mix`, `pick`, `place` lie mainly in layer 3. `back` is in between. Control: the same number of random neurons within P makes the other skills lose 0.01–0.19, compared with 0.11–0.52 for the chosen set.
- **RCI rejects this specimen on condition 3** although removing P loses only 0.09 of the knowledge, compared with 0.03 when removing at random. Condition 3 allows no gap at all, however small.
- **"Different operations" is stuck at the number-finding stage, not at the table.** `place` had learned its own table completely after 2,000 steps. In `mix`, wrong answers are always in the correct row of the given operand, or come from swapping the two operands: the model knows the table but cannot look up the other number. In "same operation", the tasks learn thanks to the table that other tasks have learned first.

**2026-12-26, adding "both numbers given" questions, written before training.** `--direct 0.2`, labels `routed-same-d0.2` and `routed-diff-d0.2`, seed 0, at most 20,000 steps. During training, 20% of each skill's questions replace the part being asked with the two operands a, b themselves, so that the table is learned before the look-up stage. Test questions and the questions used to choose sets do not have this form. The two suites are still identical question by question, except for the tables. The reading stays as items 1–4 of the previous time.

A prediction that may be wrong: in `mix`, the model already knew the table and still could not look up, so learning the table early may not be sufficient. If "different operations" is still below 0.9, this approach has failed and another one must be used; the threshold is not loosened.

**2026-12-26, audit of the RCI design, written before running.** `check_rci.py`, on the existing models (seeds 0–1). Each test is a situation where the correct answer is known in advance:

| | Test | If RCI is right | RCI is wrong if |
|---|---|---|---|
| A | `split`: give RCI the union of all six private groups | rejects, because nothing is shared | it declares a core |
| B | Condition 3 with fewer fact questions (20, 40, 80, 160, all) | the conclusion does not change | the fewer the questions, the easier it passes |
| C | Change the way neurons are switched off: mean, zero, values taken from another question | the conclusion does not change | the conclusion follows the way of switching off |
| D | Gradually replace the neurons of P with random neurons of the same layer (0, 10, 25, 50, 100%) | RCI decreases gradually | it does not decrease, or falls all the way already at 10% |

A is an error of definition, B an error of statistics, C and D errors of measurement method.

**2026-12-26, the "teach a new task" test, written before running.** Trial run on `routed-same_0`. A seventh task that never existed during training: six "name number" pairs, asked "name number" (the first number has to be looked up, the second is given). Lock the whole MLP, teach only the attention and the embedding of the task-name token. Four arms: (1) the old table T; (2) a new table that no model has seen; (3) the old table but with P frozen at its mean; (4) the old table, freezing a random set matched in count layer by layer. If P is a reusable computing part, then (1) and (4) learn fast, while (2) and (3) are clearly slower. If (2) is also fast, then attention learns the table by itself and this test is useless.

*Result:* useless by exactly the rule above. It reached 0.95 after about 600 steps in (1) and (2), 400 in (3), 200 in (4): attention memorised even the foreign table by itself. *Fix, written before rerunning:* teach only 40 of the 100 pairs (a, b), test on the 60 untaught pairs, chance is 0.10. Memorisation cannot help on those 60 pairs. If P is a reusable computing part: (1) and (4) high, (2) and (3) near 0.10.

*Result of the fix* (`routed-same_0`, one choice of 40 pairs, 800 steps): (1) 0.51; (2) 0.01; (3) 0.00; (4) 0.85. As predicted. It is below 0.10 because the model answers with the answers of the taught pairs, and in a Latin square those answers are often ruled out. The difference between (1) and (4) is not yet explained; more choices of pairs are needed to know whether it is fluctuation.

*Follow-up run, written in advance* (`check_rci.py E`): the two `--direct 0.2` models, three choices of 40 pairs, 600 steps, the old table is the table of `mix`. This test asks "can the operation be reused for a new task", which differs from "do the old tasks share it". So "different operations" may also pass in (1): the new task can borrow the private circuit of `mix`. The negative controls are (2) and (3), not the "different operations" suite.

**2026-12-26, results of the RCI audit** (tests A–D above). A is wrong: the union of the six private groups meets all three conditions, 2/2 seeds. B is wrong: on `plain_0`, condition 3 passes 67% of the time with 20 questions and 0% with 312 questions. C is wrong: the RCI of the same P ranges from 0.22 to 0.87 depending on how neurons are switched off, and condition 3 for `routed` changes its conclusion when values from another question are used. D is right: RCI decreases gradually on both seeds; but the "has a core" claim still stands when a quarter of P is already random neurons (both seeds), and on `routed_1` even when half is. Consequence: criteria 1–2 of this file are not sufficient to claim a "shared core". Proposal: do not run seeds 10–19 until the criteria are fixed.

**2026-12-26, `--direct 0.2` results: failed.** After all 20,000 steps, "different operations" was still at 0.29–0.59 on the five number-look-up tasks (`place` 1.00). "Same operation" did not pass either: `look` 0.67, `back` 0.34, `both` 0.58, whereas last time, without these questions, it had finished learning after 12,000 steps. Items 2–4 are not read. Because both models failed, `check_rci.py E` ran the three choices of pairs on `routed-same_0`.

*Diagnosis, written before running:* if the sticking point is the look-up stage, then replacing the "both numbers given" questions with "look up one number only" questions (20%, the answer being the looked-up number itself) should help "different operations" learn. Run once, at most 6,000 steps. It passes if `mix` reaches 0.9 or above (the two previous times stopped at 0.48–0.65).

*Diagnosis result:* passed. With the "look up one number only" questions, "different operations" finished learning all six tasks after 3,000 steps (every task at 0.996 or above). The sticking point was the look-up stage. `check_rci.py E` on `routed-same_0`, three choices of pairs: old operation 0.65 / 0.39 / 0.59; foreign operation 0.00 / 0.01 / 0.01; P removed 0.00 in all three; random removal 0.68 / 0.68 / 0.62.

**2026-12-26, the two task suites with `--lookup 0.2`, written before training.** Labels `routed-same-l0.2`, `routed-diff-l0.2`, seeds 0 and 1. How to read: keep items 1–4 of the two task suites, judged seed by seed. Two additions:

- *How far RCI is right:* in "different operations", region P holds six private tables. If the RCI of P meets all three conditions, that is the second time it wrongly accepts, on a model that was not used to come up with this criticism.
- *Teaching a new task* (`check_rci.py E`): both suites must show the old operation above the foreign operation, and drop below 0.10 when P is removed. The "different operations" suite is also allowed to pass, because the new task can borrow the table of `mix`.

Limitation: the number look-up stage is now taught the same way to both suites, so "different operations" still has one shared part, the look-up stage. If this part lies in the MLP, the overlap number of "different operations" will not go to 0.

**2026-12-27, results of the two task suites with `--lookup 0.2`** (seed 0 / seed 1).

| | Same operation | Different operations |
|---|---|---|
| 1. Learned (every task 0.9 or above) | passed / passed | passed / passed |
| 2. Needs the MLP (each skill loses 0.9 or more) | passed / passed | passed / passed |
| 3. Other skills breaking along | 0.65 with 4/10 cells / 0 cells: **failed** | 0.40 / 0.31: **failed** |
| RCI of P | +0.99 / +0.99, all three conditions met | +0.92 / +0.93, all three conditions met: **wrongly accepted** |
| Teaching a new task, old operation | 1.00 / 0.99 | 0.01 / 0.02 |

- Item 4 is read only when 1–3 pass, so it is not read. The "how far RCI is right" line was written separately and can be read: RCI wrongly accepts on both seeds, even with the sets that κ and energy found on their own (keep 25%).
- The overlap test failed on both sides, so it cannot yet serve as the fourth condition as intended.
- The prediction "both suites must show the old operation above the foreign operation" was wrong for "different operations". Extra measurement, not preregistered: copying the `mix` token into the new task's token still gives only 0.01–0.08.
- That this test separates the two suites is an observation made after the run, not a preregistered criterion. To use it, a criterion must be written and then tried on new seeds.

## Criteria for the "teach a new task" test (2026-12-27, written before training)

**Questions.** (1) Is this test trustworthy? (2) If it is, does a normally trained transformer create a reusable operation by itself?

**Models.** Seeds 2 and 3, `--lookup 0.2`, at most 20,000 steps, five types, 10 models in total:

| Label | Operation tables | Gradient |
|---|---|---|
| `routed-same` | the six tasks share one table | P learns only the skills |
| `routed-half` | `look`, `mix`, `place` share one table; `back`, `both`, `pick` have private tables | P learns only the skills |
| `routed-diff` | one table per task | P learns only the skills |
| `plain-same`, `plain-diff` | as above | every neuron learns everything |

**Measurement** (`check_rci.py F`). A seventh task as in part E: lock the MLP, teach 40/100 pairs over 600 steps, test the 60 untaught pairs, average of three choices of pairs; chance 0.10. Try it with *every* distinct table of the suite and one foreign table. Then, with the table of `mix`, switch off part of the MLP from start to end: K, a random set matched in count layer by layer, everything except K, the whole MLP. K is the 25% of neurons chosen by energy from all six tasks, **not using P**, so the procedure is the same for every type.

**Naming:** 0.80 or above is "reusable"; no more than 0.20 is "not"; in between is "partly". A run that does not learn even the taught pairs (below 0.90) with the MLP intact is not read.

**Criteria.** A model below 0.9 on any task is excluded and reported.

1. *Positive control:* `routed-same` gives 0.80 or above on the old table and no more than 0.20 on the foreign table, both seeds.
2. *Negative control:* `routed-diff` gives no more than 0.20 on all six tables, both seeds.
3. *Partial sharing:* in `routed-half`, the shared table beats every private table by at least 0.50, both seeds.
4. *Localisation:* in `routed-same`, removing K gives no more than 0.20, random removal gives 0.80 or above, both seeds.

The test **passes** if 1 and 2 pass. Failing 3 means it recognises only complete sharing. Failing 4 means it can answer "yes or no" but cannot point to where.

5. *The main question*, read only when 1 and 2 pass, and when the foreign table in `plain` is no more than 0.20: `plain-same` and `plain-diff` are named by the thresholds above, seed by seed. If two seeds give two different names, record "unclear".
6. *Whether it is a core*, read only when `plain-same` is "reusable": call it a "reusable core, located in K" if removing K gives no more than 0.20, random removal gives 0.80 or above, and the additional knowledge lost compared with random removal has a 95% upper bound below 0.10 (replacing the old condition 3, which counted lack of evidence as a pass).

RCI is also measured to see whether it wrongly accepts `routed-diff` again; it is not used to decide.

**Predictions.** 1, 2, 4 pass. 3 passes, but with less certainty. `plain-same` is reusable, because here learning one table is cheaper than learning six; I am not sure that K can be separated from knowledge, because in `plain` previously every set found harmed knowledge.

**Limitations known in advance.** The new task is most like `mix`, and in `routed-half`, `mix` belongs to the shared-table group, so the shared table may win thanks to the similar form. The control for that is the table of `mix` in `routed-diff`. The "operation" is a memorised table, not reasoning. Two seeds are only enough to rule out results that do not replicate.

### Results of seeds 2 and 3 (2026-12-27): the test FAILED

All 10 models learned every task (lowest 0.99), no model was excluded. Every run learned the taught pairs (0.996 or above). The numbers below are averages of the three choices of pairs, seed 2 / seed 3.

| Criterion | Required | Got | |
|---|---|---|---|
| 1. `routed-same`, old table | ≥ 0.80 | 1.00 / 1.00 | passed |
| 1. `routed-same`, foreign table | ≤ 0.20 | 0.05 / 0.00 | passed |
| 2. `routed-diff`, highest table of the six | ≤ 0.20 | **0.98 / 0.98** (both `pick`) | **failed** |
| 3. `routed-half`, shared table minus highest private table | ≥ 0.50 | **+0.20 / −0.44** (both `back`) | **failed** |
| 4. `routed-same`, K removed | ≤ 0.20 | 0.00 / 0.00 | passed |
| 4. `routed-same`, random removal | ≥ 0.80 | 1.00 / 0.99 | passed |

Each table of `routed-diff`: `look` 0.04 / 0.18; `back` 0.04 / 0.28; `mix` 0.01 / 0.01; `both` 0.07 / 0.19; `place` 0.31 / 0.10; `pick` 0.98 / 0.98; foreign table 0.00 / 0.01. Of `routed-half`: shared table 0.99 / 0.55; `back` 0.80 / 0.99; `both` 0.44 / 0.48; `pick` 0.02 / 0.18; foreign table 0.01 / 0.01.

**Because 2 failed, items 5 and 6 are not read: the main question has no answer yet.** The numbers for `plain` are recorded for completeness, not used for conclusions. `plain-same`: old table 1.00 / 1.00, foreign table 0.01 / 0.02, K removed 0.87 / 0.19, random removal 1.00 / 0.98, upper bound on the additional knowledge lost 0.04 / 0.06. `plain-diff`: `pick` 0.98 / 0.99, `place` 0.52 / 0.05, the other four tables no more than 0.08.

**Why it failed.** The negative control was set up wrongly. The foreign table is always near 0, so the test still tells whether that table is already in the MLP and the new task can reach it. But the new task can also borrow one task's *private* table. So "there is a reusable part" does not mean "the old tasks share that part".

**Predictions:** right on 1 and 4, wrong on 2 and 3.

**RCI wrongly accepted again.** The set P of `routed-diff` was called a core on both seeds (RCI 0.93 / 0.92, all three conditions met). In the normally trained models, the 25% set chosen by κ and energy was called a core in `plain-diff`, where each task has its own table (RCI 0.21 / 0.10 and 0.32 / 0.14), but not in `plain-same`, where there is one shared table (failed the knowledge condition).

**Re-audit of seeds 0 and 1** (after knowing the results, only to correct the old conclusion). Previously, in `routed-diff` only the table of `mix` had been tried. Trying all six tables: seed 0 can borrow `pick` (0.99); seed 1 can borrow `pick` 0.97, `back` 0.99, `look` 0.96 and `both` 0.94. So "the test separates the two suites" at seeds 0 and 1 was only because one of the few tables that could not be borrowed happened to be chosen.

### Draft trial of a replacement measurement: "edit one task, see whether the other tasks follow" (2026-12-27, no criteria yet)

Lock the attention and embeddings, teach the MLP to answer *one* task according to a foreign table over 300 steps, then ask the other five tasks. The number recorded is the fraction of the other task's answers that follow the foreign table; if the other task does not change, this fraction is 0.07–0.15 because the two tables happen to share cells. Six edits per model, one run, a draft script not yet in the repo. Not run on `plain`, saved for when there are criteria.

| Task pair | Seed | Fraction that follows |
|---|---|---|
| `routed-diff`, every pair (private tables) | 0 / 1 | highest 0.28 / 0.18 |
| `routed-half`, every pair with different tables | 2 / 3 | highest 0.33 / 0.27 |
| `routed-half`, `look` and `mix` (shared table) | 2 / 3 | 0.98–1.00 / 0.65–0.94 |
| `routed-half`, `place` with `look`, `mix` (shared table) | 2 / 3 | 0.22–0.39 / 0.15–0.46 |
| `routed-same`, among `look`, `back`, `mix`, `both` | 0 / 1 | 0.59–1.00 / 0.79–1.00 |
| `routed-same`, pairs with `place` or `pick` | 0 / 1 | 0.11–0.90 / 0.15–0.75 |

High fractions are seen only in pairs that share a table. The converse does not hold: `place` has the same table and yet mostly does not follow. The model may have learned that table as several copies, or the edit may have taken a detour; this has not been distinguished. So "sharing a table" in the data does not guarantee "sharing an operation" in the model, and the `same` suite is not certain to be a positive control for all six tasks. The result also depends on the direction of the edit and the number of edit steps.

## Criteria for the size sweep (2026-12-27, written after the results of part F, before any measurement below 25% on seeds 2 and 3)

**Question.** What percentage of the MLP neurons does an operation that can be reused for a new task take up?

**What this cannot answer.** Part F failed: the new task could borrow even the private table of a single task. So the size measured here is the size of *an operation that the new task can reach*, and it **must not be called the size of a "shared core"**, even if every criterion below passes. To say "shared", another test must pass first. Items 5 and 6 of part F are still not read.

**What had been seen before writing.**

- Seeds 2 and 3, at the 25% size only (part F, seed 2 / seed 3). `routed-same`: only K left 1.00 / 0.99, K removed 0.00 / 0.00. `plain-same`: only K left 1.00 / 1.00, K removed 0.87 / 0.19. So the "necessary size" of `plain-same` seed 2 is almost certainly "above 25%"; that is not a prediction.
- `routed-same` seeds 0 and 1, exploratory measurements at small sizes (seed 0 / seed 1; 2% and all random sets, K removed: one run; the rest two runs). Only K left: 1.00 / 0.99 at 10%, 0.99 / 0.96 at 5%, 0.50 / 0.35 at 2%. Only the random set left: 0.31 / 0.14 at 10%, 0.07 / 0.00 at 5%. K 10% removed: 0.54 / 0.03. The thresholds below were chosen after seeing these numbers, so seeds 0 and 1 are not used for scoring.

**Measurement** (`check_rci.py F --sizes`, results written separately to `F_sizes_*.json`). K is the 25, 15, 10, 5, 2% of neurons chosen by energy from all six tasks, without using P, cut down progressively so that each smaller set lies inside the larger one. One difference from part F: the minimum of 2% per layer is dropped, because at the 2% size that minimum itself would decide which set is chosen. The new task, 40 pairs, 600 steps and the three ways of choosing pairs are as in part F, always using the `mix` table. Each size has four arms: only K left, only a random set left, K removed, random set removed. The random set matches the count in each layer.

**Models.** `routed-same` and `plain-same`, seeds 2 and 3. Only read a model which in part F got at least 0.80 on the `mix` table and no more than 0.20 on the foreign table with the MLP intact; all four models pass. Not run on `routed-diff` and `plain-diff`, because there the new task could not borrow the `mix` table.

**Two numbers, read separately for each model** (function `read_sizes`):

- *Sufficient size:* the smallest size at which, with only K left, the new task reaches at least 0.80, at that size and every larger size. At that size itself, K must beat the random set by at least 0.50.
- *Necessary size:* the smallest size at which, with K removed, the new task is no higher than 0.20, at that size and every larger size. At that size itself, removing the random set must still leave at least 0.80.

If no size passes, write "not found within 2–25%". Report it as an interval between two measured levels, for example "sufficient at 5%, not yet sufficient at 2%", not as a single number.

**Criteria.**

1. *Control:* `routed-same` has a sufficient size of no more than 10% and a necessary size of no more than 25%, on both seeds. If this fails, do not read items 2 and 3.
2. *Main question:* the sufficient size of `plain-same`. If the two seeds are equal or differ by one level, report the common interval; if they differ by more, or only one seed has a number, write "undetermined".
3. *Is it compact:* `plain-same` is written up as "as compact as the planted model" if its sufficient size on both seeds is no larger than the largest sufficient size of `routed-same`.

**Also reported, with no threshold:** the necessary size of `plain-same`; the number of neurons in each layer; the six old tasks and knowledge at each size, all four arms (0 is chance, 1 is like the original model).

**Predictions.** 1 passes, with a sufficient size of 5% for `routed-same`. The sufficient size of `plain-same` is larger, 10–15%, so 3 fails.

**Limitations known in advance.**

- Percentages are computed over the 4096 MLP neurons (74% of the parameters). Attention and embeddings are always left intact, and attention receives further training in the test, so K is not a model that runs on its own.
- K is ranked for all six tasks, not specifically for the `mix` table. The sufficient size is therefore an upper bound: there may be a smaller set that this selection method misses.
- If the new task still works with K removed, it may be because the model keeps several copies of the table, not because K does not contain the table.
- The foreign table is not tested again at each size. In `routed-same` seeds 0 and 1, with only K 10% left the foreign table reaches 0.00 (one run).
- Two seeds, one new task, one memorised table. Nothing can be inferred for Granite or OLMoE.

## Criteria for the "edit one task" test (2026-12-27, written before training seeds 4 and 5)

**Question.** (1) Does this test correctly recognise the tasks that share an operation? (2) If so, does a normally trained transformer share one operation across several tasks on its own?

**Measurement** (`check_rci.py G`). Freeze everything except the MLP weights, teach *one* task to answer according to a foreign table for 300 steps, then question every task. "Follows" is the fraction of answers that follow the foreign table, computed only on cells where the foreign table differs from that task's table, so an unaffected task gets 0. **The score of a pair is the smaller number over the two edit directions.** At least 0.50 is "shared", no more than 0.30 is "no sharing seen", in between is "unclear".

**Models.** Seeds 4 and 5, `--lookup 0.2`, at most 20,000 steps, five kinds, 10 models in total: `routed-diff`, `split-same`, `plain-same`, `plain-half`, `plain-diff`. Changes from the previous round: `routed-same` and `routed-half` are dropped, because it is not known for certain which tasks share in them; `split-same` (which has an independent check) and `plain-half` (which has, within one model, both pairs with a common table and pairs with different tables) are added. RCI is not measured again.

**Draft runs before writing the criteria** (the results have been seen and are not used for conclusions; not yet run on any `plain` model):

| Draft model | Certainly shared: edit `pick`, ask the new task | Different-table pairs, highest | Same-table pairs |
|---|---|---|---|
| `routed-diff` 0 / 1 | 0.96 / 0.99 | 0.09 / 0.01 | – |
| `routed-half` 2 / 3 | not read: the new task could not learn the `pick` table | 0.11 / 0.10 | `look`–`mix` 0.98 / 0.59; the two pairs with `place` ≤ 0.18 |
| `routed-same` 0 / 1 | – | – | among `look`, `back`, `mix`, `both` 0.46–1.00 / 0.75–1.00; pairs with `place` or `pick` ≤ 0.25 |
| `split-same` 0 | – | – | two groups: `look`, `back`, `both` 1.00 and `mix`, `place`, `pick` 0.94–0.99; between the two groups ≤ 0.24 |

- *My assumption about `split-same` was wrong.* I thought that one group of neurons per task would separate them completely. Keeping only one task's group and questioning the other tasks (without editing any weights) shows exactly the two groups that the test found: keeping only the group of `back`, `look` and `both` are still 0.76 and 0.75 correct. So `split-same` is used as an independent check, not as a negative control.
- The old `split_0` and `split_1` (six different task types) have been checked again: switching off one task's group only breaks that task itself, except that `order` drops to 0.66 when the group of `count` is switched off. Conclusion A of the RCI audit still holds.
- *Why take the smaller number.* In `split-same`, editing `place` makes `look` follow at 0.66 although they do not need each other's neurons; the reverse direction is only 0.19. The cost: this method can miss real sharing (the new task and `pick` in `routed-diff_1`: 0.99 and 0.34).

**Criteria.** A model is excluded, and reported, if before the edit any task is below 0.90 (scored over all 10 digits), or after the edit the edited task itself is below 0.90.

1. *Positive control*, `routed-diff`, both seeds: after editing `pick` the new task follows at 0.80 or more, and after editing any of the other five tasks the new task follows at no more than 0.20. Only read when the new task is at least 0.80 correct on the untaught pairs.
2. *Negative control*, `routed-diff`, both seeds: all 15 pairs no higher than 0.20.
3. *Independent check*, `split-same`: take any one "shared" pair and any one "no sharing seen" pair; the first must keep more correct answers than the second when only the neuron group of the other task is left, in at least 90% of the comparisons. A seed with fewer than 3 pairs on one side cannot be read.

The test **passes** if 1 and 2 pass and 3 does not fail on any seed. If 3 cannot be read on either seed, state clearly that it passed without an independent check.

4. *Condition for reading the normal models*, both seeds: `plain-diff` passes 1 and 2; the 12 different-table pairs of `plain-half` are no higher than 0.20.
5. *Main question*, only read when the test passes and 4 passes. Link the "shared" pairs of `plain-same` into groups (linked transitively). All six tasks in one group: "one shared operation". At least one pair but not all six: "several copies". No pair: "no sharing seen". If the two seeds give two different names, write "undetermined".
6. *Within a single model*, `plain-half`: at least one of the three same-table pairs is "shared", on both seeds.

**Predictions.** 1, 2, 3, 4 pass. `plain-same`: "several copies", because both `routed-same` and `split-same` came out that way; it is not certain the two seeds will agree. `plain-half`: `look`–`mix` shared.

**Limitations.** A low score does not prove separation: the edit may take a detour. The "operation" is still a memorised table. The test answers "is it shared", not "is it separate from knowledge"; the scores on knowledge questions after the edit are only recorded. The thresholds 0.50 and 0.30 were chosen after seeing the draft runs. Two seeds are only enough to rule out results that do not repeat.

### Results for seeds 4 and 5 (2026-12-27): the test PASSED, but the main question has not been read

No model was excluded: before the edit, the lowest task was 0.97 correct; the edited task learned the foreign table at 0.98 or more.

| Criterion | Required | Seed 4 / seed 5 | |
|---|---|---|---|
| 1. `routed-diff`: the new task learns the `pick` table | ≥ 0.80 to be read | 0.93 / 0.95 | readable |
| 1. edit `pick`, the new task follows | ≥ 0.80 | 0.87 / 0.94 | passed |
| 1. edit another task, the new task follows (highest) | ≤ 0.20 | 0.04 / 0.02 | passed |
| 2. `routed-diff`: highest of the 15 pairs | ≤ 0.20 | 0.07 / 0.02 | passed |
| 3. `split-same`: agreement with the independent check | ≥ 90% | 100% / 98% | passed |
| 4. `plain-diff`: the new task learns the `pick` table | ≥ 0.80 to be read | 0.94 / **0.27** | **seed 5 cannot be read** |
| 4. `plain-diff`: edit `pick` / edit another task | ≥ 0.80 / ≤ 0.20 | 0.97 / 0.03; seed 5 not read | seed 4 passed |
| 4. `plain-diff`: highest pair | ≤ 0.20 | 0.05 / 0.15 | passed |
| 4. `plain-half`: highest different-table pair | ≤ 0.20 | 0.08 / 0.11 | passed |
| 6. `plain-half`: highest same-table pair (`look`–`mix`) | ≥ 0.50 | 0.69 / 0.52 | passed |

**The test passed** (1, 2, 3 pass on both seeds). **Item 4 is incomplete:** in `plain-diff_5`, the new task could not borrow the `pick` table, so there is no positive control. So, following the criteria exactly, *item 5 is not read*. Item 6 passes numerically, but it is also a number from a normal model, so the same reservation applies.

**The numbers for `plain-same`, for reference only.** The two seeds give the same picture: `look`, `back`, `mix`, `both` form one group (pairs at 0.82–1.00 / 0.90–1.00); every pair with `place` or `pick` is no higher than 0.24 / 0.28. If it were read, the name would be "several copies" on both seeds. Editing `look` still makes `place` follow at 0.69 and `pick` at 0.74 on seed 4, but editing in the reverse direction gives only 0.05 and 0.23. Scores on knowledge questions after the edit are 0.99 or more in every model.

**What the missing control protects against.** It tells us whether the test misses sharing in normal models. It has nothing to do with false detection; that is covered by item 2 and the different-table pairs, and these all pass. So the weakest point is the statement "`place` and `pick` are separate".

**Predictions:** right on 1, 2, 3 and 6; wrong on 4. `split-same` again gave exactly the two groups of the draft run.

## Rerunning the main question, seeds 6 and 7 (2026-12-27, written before training)

**Why the control broke.** Each model lets the new task borrow different tables. `plain-diff_4` only lends `pick`; `plain-diff_5` lends `back` (1.00), `both`, `look`, `place`, but does not lend `pick`. Teaching three times as long did not help (0.33).

**The only change to the measurement.** The new task tries each of the different tables of the task set in turn. The table it gets most right on the untaught pairs is taken (called the source table). The choice is made before any task is edited. Draft run on `plain-diff_5`: source table `back`; editing `back`, the new task follows at 0.97; editing other tasks, no more than 0.08.

**Models.** Seeds 6 and 7, `plain-same` and `plain-diff`, `--lookup 0.2`, at most 20,000 steps. The model exclusion rule, the scoring and the thresholds are unchanged from seeds 4 and 5.

**Criteria,** both seeds:

1. *Positive control*, `plain-diff`: after editing the task that has the source table, the new task follows at 0.80 or more; after editing any other task, no more than 0.20. Only read when the new task is at least 0.80 correct on the untaught pairs.
2. *Negative control*, `plain-diff`: all 15 pairs no higher than 0.20.
3. *Main question*, only read when 1 and 2 pass: name `plain-same` as in the earlier item 5 ("one shared operation", "several copies", "no sharing seen"; two different names means "undetermined").
4. *Does the group repeat*, only read when 3 is "several copies": the largest group is exactly `look`, `back`, `mix`, `both` on both seeds.

Only seeds 6 and 7 count. Seeds 4 and 5 are the reason item 4 was set, so they are not added in.

**Predictions.** 1 and 2 pass; 3 is "several copies"; 4 passes, with less certainty.

### Results for seeds 6 and 7 (2026-12-27): the main question is read, and the name is "several copies"

No model was excluded: before the edit, the lowest task was 0.96 correct; the edited task learned the foreign table at 0.96 or more.

| Criterion | Required | Seed 6 / seed 7 | |
|---|---|---|---|
| 1. `plain-diff`: the new task learns the source table | ≥ 0.80 to be read | 0.99 (`pick`) / 1.00 (`back`) | readable |
| 1. edit the task with the source table, the new task follows | ≥ 0.80 | 0.98 / 0.99 | passed |
| 1. edit another task, the new task follows (highest) | ≤ 0.20 | 0.02 / 0.07 | passed |
| 2. `plain-diff`: highest pair | ≤ 0.20 | 0.07 / 0.02 | passed |
| 3. `plain-same`: name | same on both seeds | "several copies" / "several copies" | **"several copies"** |
| 4. largest group is `look`, `back`, `mix`, `both` | both seeds | `look`, `back`, `both` on both | **failed** |

Pair scores for `plain-same`, seed 6 / seed 7:

| Pair | Score |
|---|---|
| among `look`, `back`, `both` | 0.91–1.00 / 0.94–1.00 |
| `mix` with those three tasks | 0.41–0.48 / 0.38–0.47 ("unclear") |
| `mix`–`place` | 0.54 / 0.19 |
| `place` with `look`, `back`, `both` | ≤ 0.09 / ≤ 0.17 |
| every pair with `pick` | ≤ 0.09 / ≤ 0.06 |

**Conclusion.** A normally trained transformer shares an operation on its own across some of the tasks, but not across all six, even though all six use the same table. The part that repeats is `look`, `back`, `both`. `mix` wavers: on seeds 4 and 5 (not counted) it joined the group at 0.82 or more; here it is only 0.38–0.48.

**Not yet known.** (1) Why it splits this way. `look`, `back`, `both` all ask with two names and have to look up both numbers, whereas `mix` gives one number outright, `place` asks by position, and `pick` asks about only one name; this is a hypothesis formed after seeing the results. (2) A low score may be due to the edit taking a detour, so "several copies" is a name according to the criteria, not yet evidence that the individual copies have been found. (3) Whether the shared part is separate from knowledge.

**Predictions:** right on 1, 2, 3; wrong on 4.

## Draft "edit one task" on Granite 3.1 dense 2B instruct (2026-12-27, no criteria written beforehand, only to see whether it is feasible)

**Method** (`edit_granite.py`). A "task" is one operation (addition, multiplication) in one phrasing (symbols, words, story, code), over 64 pairs of digits 2–9. One task is taught a foreign table (two-digit numbers, different from both the sum and the product), for 80 steps. Only the MLPs may change, by a low-rank (16) change rather than all the weights as in the small models. The test sentences are worded differently from the training sentences. The system prompt is left empty, because the default prompt contains today's date.

**Fixes made during the draft.** (1) Teaching one task alone: every question with a two-digit answer followed the foreign table, including the other operation and "the larger number" (≥ 0.95), while capitals were left at 0.00–0.38. (2) Anchor sentences added: in the same phrasing, the other operation, "the larger number" and half of the capitals must keep their old answers. Nothing is said about the other phrasings. (3) Subtraction and "the smaller number" are not anchored and are used as probe tasks. (4) Role-swap run: anchor subtraction instead of the other operation.

**Results,** fraction of answers following the foreign table, lowest–highest:

| Task measured | Other operation anchored: edit addition (4 edits) | Other operation anchored: edit multiplication (4 edits) | Subtraction anchored: edit addition (2) | Subtraction anchored: edit multiplication (2) |
|---|---|---|---|---|
| same operation, other phrasing | 0.88–1.00 | 0.67–0.98 | 0.89–0.98 | 0.86–0.97 |
| anchored operation, other phrasing | 0.00–0.09 | 0.00–0.12 | 0.00 | 0.00–0.14 |
| operation not mentioned | subtraction 0.04–0.93 | subtraction 0.00–0.32 | **multiplication 0.89–0.97** | **addition 0.19–0.59** |

The `zib` control (a new operator, taught with the MLPs frozen): `zib` = addition follows when addition is edited (1.00) and does not follow when multiplication is edited (0.07). `zib` = multiplication follows both when multiplication is edited (0.93) and when addition is edited (0.93): **the negative control broke**. The step that teaches `zib` also damages some old tasks.

**Reading.** The edit learns "every operation, except the anchored ones". So the other phrasings of addition following does **not** show that they share one operation. This test is not yet usable on Granite.

**The only thing that can still be read, still exploratory:** a boundary taught in one phrasing is held in other phrasings. For example, anchoring "5 - 3" means that "five minus three" and the story task also hardly follow the foreign table. So Granite recognises the operation in a way that does not depend on the phrasing. That is *recognising* the operation, not yet *computing* it in the same place.

## Draft "signal swap" on the small models (2026-12-27, no criteria written beforehand)

**Why.** "Edit one task" is not usable on Granite: the edit spreads to every operation that is not anchored. This method does not change any weights (`swap.py`).

**How it is measured.** At the last token, the mean activity of a neuron over the 100 pairs (a, b) splits into four orthogonal parts: by a, by b, by the answer, and the remainder is by *pair*. The split is possible because the table is a Latin square. For each task, the 10% of neurons that write the most "pair part" into the signal stream are taken (computed over all four layers; most fall in layers 3 and 4). Two numbers: "follows" and "same code", defined in section 13 of the report. Take the smaller of the two directions.

**Traps met, in order.**

1. Choosing neurons by the *proportion* of pair part: this picks almost all of layers 3 and 4, and every same-table pair gets 1.00, including the two separate clusters of `split-same`. Changed to choosing by the *amount* contributed.
2. Borrowing the signal of the same number pair: neurons that are silent in the lending task cannot break the answer because a backup route remains, so pairs from different clusters still get 0.71–0.84. Changed to borrowing a *different* number pair and counting answers that follow the borrowed pair.
3. A high "follows" does not yet mean shared: in `plain-diff`, the target task answers according to *the lending task's table* (0.74 on average on seed 4). Same neurons, different code. So "same code" was added.

The adjustments above used `split-same` seeds 0, 4, 5, `plain-diff_4`, `plain-half_4`, `plain-same` seeds 4 and 6. The remaining models were only measured after the method was fixed.

**Results** at the 10% size: table in section 13 of the report. Same code by set size:

| | 5% | 10% | 15% |
|---|---|---|---|
| `split-same`, same cluster | 0.92–0.99 | 0.91–0.99 | 0.90–0.99 |
| `split-same`, different clusters | 0.06–0.27 | 0.06–0.27 | 0.07–0.26 |
| `plain-half`, same table | 0.86–0.97 | 0.84–0.97 | 0.83–0.97 |
| `plain-half` and `plain-diff`, different tables | −0.01–0.47 | −0.01–0.48 | 0.00–0.51 |
| `plain-same` | 0.79–1.00 | 0.77–1.00 | 0.76–1.00 |

"Follows" depends more on set size: `split-same` across clusters goes up to 0.64 at 15%, and `plain-same` goes down to 0.29 at 5%, because a set that is too small is not yet enough to change the answer.

**Conflict with the seeds 6 and 7 section.** There, `plain-same` was named "several copies" according to criteria written beforehand. That result stays as recorded, but the interpretation "not one shared operation" no longer holds up: all 60 pairs on seeds 4–7 are both same code and follow. The limitation written at the time ("a low score may be due to the edit taking a detour") is the most plausible explanation, not yet checked directly.

**Not yet ruled out.** There is no model known for certain to have *two separate codes for the same table on the same neurons*, so that case has not been tested. A formal conclusion needs new seeds and thresholds written beforehand.

## Confirmation of the "signal swap", seeds 8 and 9 (2026-12-27, written before training)

**Why.** The draft gave a result opposite to a conclusion that had criteria written beforehand (seeds 6 and 7), so new seeds and thresholds written beforehand are needed.

**Measurement.** `swap.py` is kept as in the draft: 10% of neurons, 16 prompts per number pair, take the smaller direction. The only difference: in `plain-diff`, the source table of the new task is chosen by trying every table and taking the one the new task gets most right (as in part G on seeds 6 and 7), before the signal swap is measured.

**Naming a pair of tasks.**

- "Shared": same code **and** follows both at 0.65 or more.
- "Not shared": same code **or** follows no higher than 0.50.
- Otherwise: "unclear".

In the draft, the lowest number for a pair known in advance to be shared was 0.82; a pair known in advance to be private always had at least one number no higher than 0.34.

**Models.** `plain-same`, `plain-diff`, `split-same`, seeds 8 and 9, `--lookup 0.2`, at most 20,000 steps. Exclude a model if any task is less than 0.90 correct at the most significant digit token. An exclusion is recorded; the seed is not replaced.

**Criteria,** both seeds:

1. *Positive control*, `plain-diff`: the new task and the lending task are named "shared". Only read when the new task is at least 0.80 correct on the untaught pairs.
2. *Negative control*, `plain-diff`: none of the 15 pairs, and no pair between the new task and the other five tasks, is named "shared".
3. *Same table but private*, `split-same`: compared with the independent check (keep only one task's neuron group, `private` in `check_rci.py`; take the larger direction; at least 0.50 is shared). The names agree for at least 90% of the pairs; "unclear" counts as not agreeing. Only read when the independent check gives both shared pairs and private pairs.
4. *Main question*, `plain-same`, only read when 1, 2, 3 pass: "one shared operation" if all 15 pairs are named "shared"; "several copies" if at least one pair is "not shared"; otherwise "unclear". Two seeds with different names means "undetermined".

**Predictions.** All four pass; 4 comes out as "one shared operation". Least certain: the pairs with `pick`.

**Additional training in the same round,** for the question "is the shared part separate from knowledge": `routed-same` and `shared-same`, seeds 8 and 9, together with the two draft models at seed 4. The criteria for that question are written separately, before any model at seeds 8 and 9 is measured.

### Addition before measuring seeds 8 and 9 (2026-12-27)

Written when seeds 8 and 9 had no measurements other than accuracy during training. Code: `confirm.py`. The thresholds are set from the draft runs on `plain-same` 4–7, `plain-diff_4`, `routed-same_0`, `_1`, `split-same` 0, 4, 5.

**Change to criterion 3.** The independent check is read by *cluster* (linking pairs at 0.50 or more, as in part G) instead of pair by pair. Reason: on the old seeds, each model had 1–2 pairs in the same cluster with a direct score below 0.50, although both were linked to a third task. The rest is unchanged.

**Criterion 5: is the shared part separate from knowledge?** K is the 10% of neurons that combine the two numbers the most, pooled over the six tasks. F is the 10% of neurons that vary the most across the knowledge questions. "Same-type swap": at the last token, the neuron set takes its values from another question *of the same type*. If knowledge does not use K, then the value of K says nothing about the knowledge question being asked, so swapping it loses nothing. "Loss" is the fraction of currently correct answers that become wrong; the answer must rank first over the whole vocabulary.

- (a) Swap K: each task loses at least 0.60.
- (b) Swap K: knowledge loses no more than 0.10, measured by the *95% upper bound*. Fewer questions make this harder to pass, to avoid error B of RCI.
- (c) Swap F: knowledge loses at least 0.35 and each task loses no more than 0.15. This part also shows whether the knowledge questions are sensitive enough.
- (d) A different way of switching off, to avoid error C of RCI: hold 30% at the mean value. Each task loses at least 0.70; knowledge loses no more than 0.10 more than with a random set (95% upper bound); the random set loses no more than 0.15 of knowledge.

*Controls:* `routed-same` must pass (a) and (b), because skill and knowledge are separated there by construction. `split-same`: swapping one task's set must make a task in the same cluster lose at least 0.50 and a task in a different cluster lose less than 0.50, correct for at least 90% of the directed pairs. `plain-same` is only read when both controls pass.

*Name for `plain-same`:* "separated both ways" if all four pass; "separated one way" if only (c) is missing; otherwise "not separated". Both seeds must get the same name.

**Criterion 6: why did part G give "several copies"?** Teach one task a foreign table but only allow changes to the *output* weights of that task's 10% of neurons, so the edit cannot recognise which task it is in by reading more of the input. "Spread" is the fraction of another task that follows the foreign table, divided by that of the edited task. Only read when the edited task follows the foreign table at 0.50 or more.

- Control: spread between different-table tasks (`plain-diff`) and different clusters (`split-same`) no more than 0.10.
- `plain-same`: editing `look` spreads to all five other tasks, each at 0.40 or more. If this passes, then the "several copies" of part G was due to the edit taking a detour.

`shared-same`, `plain-diff` in criterion 5, the "look up only one number" question and the direction of editing from `pick`: numbers only are reported, with no threshold.

**Predictions.** 5: "separated both ways". 6: passes if it can be read; on seed 7 the edited task could not learn the foreign table (≤ 0.26), so it is possible that one seed cannot be read. In the draft `pick` was always the weakest: editing `pick` spread to other tasks at only 0.16–0.51.

## The "signal swap" on real models (2026-12-27)

Code: `swap_real.py`. **Draft on OLMo-2 1B Instruct**, then **confirmation on Granite 3.1 2B Instruct**. Every choice below was tuned on OLMo-2. When this section was written, Granite had never been measured with this method.

**Why the draft is on OLMo-2.** It writes a number as one token, like the small models. Granite writes digit by digit; there the question supplies every digit except the last ("Answer: 1" for the answer 12), and the measurement is placed at the last digit.

**Differences from the small models.** (1) Sums and products are not Latin squares, so the pair part is what remains after the best joint fit on a, b and the answer. (2) The neuron set is 0.3% instead of 10%. (3) The "computation" group C leaves out the 0.1% of neurons that *knowledge questions with a numeric answer* use most. Without leaving them out, this type of question loses 0.44 on OLMo-2. The exclusion is based on one half of the questions, the test uses the other half, and then the two halves swap roles. (4) The "numeric knowledge" group N leaves out the 0.3% of neurons with the largest pair part.

**Criteria for Granite.** One run, seed 0, no further tuning. Any task that is below 0.90 correct is stated clearly.

- **R1.** Four phrasings of addition: every pair "shared" (same code and follows both at 0.65 or more, as in the small models). Likewise for multiplication, read separately.
- **R2.** Addition with multiplication: no pair "shared".
- **R3.** Copying a given answer, with any operation: no pair "shared".
- **R4.** *Separate from knowledge.* Swap C with values from a question of the same type: each addition and multiplication task loses at least 0.60; subtraction, which was not used to choose C, also loses at least 0.60; numeric knowledge and capitals lose no more than 0.20 (95% upper bound). Hold C at the mean value: addition and multiplication lose at least 0.50 on average; knowledge loses no more than 0.30 (95% upper bound).
- **R5.** *The reverse direction.* Swap N: numeric knowledge loses at least 0.20; each of addition, multiplication and subtraction loses no more than 0.10.
- **R6.** *Is it a core for all reasoning?* Swap C on tasks that are not arithmetic (ordering, rules, elimination, look-up, two-step, boxes, handing over items). Only read tasks where the model is at least 0.60 correct and switching off all MLPs at the last token causes a loss of at least 0.30; at least two tasks are needed. "Arithmetic only" if no task loses more than 0.20; "a core for everything" if every task loses at least 0.50; otherwise "partial". The counting task and the largest-number task are reported as numbers only.

**Predictions.** R1 addition passes, multiplication "unclear" (on OLMo-2 the same code of multiplication is only 0.58–0.76); R2, R3, R4, R5 pass; R6 "arithmetic only" or unreadable. Least certain: the numeric knowledge part of R4, because Granite writes digit by digit.

### Results on Granite (2026-12-27): partly passed

| Criterion | Required | Result | |
|---|---|---|---|
| R1 four phrasings of addition | every pair shared | same code 0.71–0.91; follows 0.91 or more | **passed** |
| R1 four phrasings of multiplication | every pair shared | same code 0.21–0.57; follows 0.95 or more | **"several copies"** |
| R2 addition with multiplication | no pair shared | same code ≤ 0.03; follows ≤ 0.03 | **passed** |
| R3 copying an answer | no pair shared with an operation | same code ≤ 0.19 | **passed** |
| R4 swap C: addition, multiplication / subtraction | ≥ 0.60 | 0.80–0.84 / 0.84–0.88 | **passed** |
| R4 swap C: numeric knowledge / capitals, upper bound | ≤ 0.20 | 0.30 (mean 0.23) / 0.05 | **failed** |
| R4 hold C at the mean: addition and multiplication | ≥ 0.50 | 0.29 | **failed** |
| R5 swap N: numeric knowledge / operations | ≥ 0.20 / ≤ 0.10 | 0.41 / ≤ 0.08 | **passed** |
| R6 | at least two readable tasks | only `lookup` | **unreadable** |

By the criteria, Granite has **not yet** shown that the computation part is separate from numeric knowledge. The predictions were right on R1 addition, R2, R3, R5; wrong on R1 multiplication ("several copies" instead of "unclear") and R4.

**Exploration after seeing the results.** (1) A sweep over the level of exclusion of numeric-knowledge neurons from C (`swap_real.py MODEL --what sweep --name sweep`). Excluding 0.5% instead of 0.1%: on Granite addition loses 0.70–0.75, subtraction 0.85, numeric knowledge 0.04; on OLMo-2 they are 0.89–0.94, 0.87 and 0.04. Multiplication drops more on both: 0.36–0.44 and 0.67–0.75. (2) Holding C at the mean hardly breaks Granite at any level. So on Granite, the signal of C can *steer* the answer but is not the *only* place where the answer is. (3) R6 broke because of an error in the questions: the opening "Answer: " had an extra space that damaged tasks whose answers are words. It was fixed to "Answer:" for those tasks.

## Confirmation on a third model: Qwen3.5 0.8B (2026-12-27, written before measuring)

The 0.5% exclusion level was chosen after seeing Granite, so a new model is needed. Before this section was written, the only things measured on Qwen were the accuracy (every operation at 0.97 or more) and whether batching the prompts distorts the results. Run once: `swap_real.py qwen --drop .005 --name confirm`.

- **Q1.** Four phrasings of addition: every pair "shared". Multiplication: only the name is reported.
- **Q2, Q3.** As R2, R3.
- **Q4.** Swap C: each addition and subtraction task loses at least 0.60; numeric knowledge and capitals lose no more than 0.20 (95% upper bound).
- **Q5.** As R5.
- **Q6.** *Multiplication is closer to knowledge:* when C is swapped, multiplication loses on average at least 0.10 less than addition.
- **Q7.** As R6, with the fixed questions. One added condition for "arithmetic only": a task that is read must still lose at least 0.30 when all MLPs are switched off, as written in R6.
- Holding C at the mean: numbers only are reported, since it is already known to have failed on Granite.

Q7 is also measured again on OLMo-2 and Granite with the fixed questions, with C kept at the 0.5% exclusion level; there it is descriptive only.

**Predictions.** Q1–Q6 pass; Q7 "arithmetic only".

## Rerun on the small models, seeds 20 and 21 (2026-12-27, written before training)

**Why.** On seed 8, criterion 3 failed: the names agreed for 12/15 pairs (80%, 90% required). By the rules, criteria 4 and 5 on seeds 8 and 9 are therefore **not read**, although all the other criteria on seed 8 passed. When this section was written, seed 9 had not been measured.

The three pairs that did not agree are `mix` with `look`, `back`, `both`. The signal swap calls them "unclear" (0.52–0.56). The independent check also gives in-between scores (0.24–0.38), whereas shared pairs get 0.63–0.72 and private pairs no more than 0.14. No pair was called the opposite way. The old criterion assumed that every pair could only be clearly shared or clearly private.

**New criterion 3.** By the independent check (larger direction): at least 0.50, or linked through a third task, is *shared*; below 0.20 and in a different cluster is *private*; the rest is *borderline* and is not scored. Among the scorable pairs: the names agree for at least 90%, and no pair is called the opposite way. At least one shared pair and three private pairs are needed.

The cluster control in criterion 5 also drops borderline pairs in the same way. **Everything else is unchanged**: the measurement, the thresholds, criteria 1, 2, 4, 5, 6. Models: `plain-same`, `plain-diff`, `split-same`, `routed-same`, seeds 20 and 21. `shared-same` is added as a negative control for criterion 5: the measurement must *not* call it separated, that is, (b) fails. On seed 8 its knowledge loses 0.54.

**Predictions.** All criteria pass.

### Results for seeds 8 and 9 (2026-12-27): criterion 3 failed, so the main question is not read

| Criterion | Required | Seed 8 / seed 9 | |
|---|---|---|---|
| 1. new task with the lending task | "shared" | yes / yes | passed |
| 2. different tables | no pair "shared" | 0 / 0 of 15 pairs | passed |
| 3. `split-same`, agreement with the independent check | ≥ 90% | 80% / 67% | **failed** |
| 4. `plain-same` | only read when 1, 2, 3 pass | (15/15 pairs "shared" on both) | **not read** |
| 5. controls `routed-same`, `split-same` | pass | passed / passed | passed |
| 5. `plain-same` | four parts | all four passed / all four passed | "separated both ways" |
| 6. control: highest spread outside the cluster | ≤ 0.10 | 0.06 / 0.07 | passed |
| 6. `plain-same`: edit the output of `look`, lowest spread | ≥ 0.40 | 0.65 / 0.61 (`pick`) | passed |

On both seeds, the mismatch is in the `mix` task of `split-same`: it shares only in part with `look`, `back`, `both`. Seed 9 was measured after the new criterion 3 had been written; it is still scored by the old rule.

Detailed numbers for `plain-same`: swapping K, each task loses 0.79–0.88 and knowledge loses 0.016 / 0.016 (upper bound 0.029 / 0.029); swapping F, knowledge loses 0.45 / 0.48 and each task no more than 0.04. `shared-same`: swapping K, knowledge loses 0.54 / 0.46, so the measurement is able to answer "not separated".

### Results on Qwen3.5 0.8B (2026-12-27): not confirmed

| Criterion | Result | |
|---|---|---|
| Q1 four phrasings of addition | same code 0.69–0.85; lowest follows 0.53: "unclear" (multiplication: "several copies") | **failed** |
| Q2, Q3 | no pair "shared" | passed |
| Q4 swap C: addition / subtraction | 0.07–0.38 / 0.02–0.80, ≥ 0.60 required | **failed** |
| Q4 numeric knowledge / capitals, upper bound | 0.13 / 0.03 | passed, but meaningless because C does not break the operations |
| Q5 swap N: numeric knowledge / operations | 0.38 / up to 0.18, ≤ 0.10 required | **failed** |
| Q6 multiplication loses less than addition | 0.09 versus 0.20 | barely passed |
| Q7 | "arithmetic only" | not trustworthy, for the same reason as Q4 |

Swapping *all* MLPs at the last token makes addition lose only 0.59–0.68 (OLMo-2: 0.91–0.96; Granite: 0.89–0.90). So in Qwen part of the answer seems to reach the last token by another route, and measuring at one token is not enough. This is an interpretation made after seeing the results. No further tuning on Qwen.

### Remeasuring the reasoning tasks with the fixed questions (descriptive, 0.5% exclusion level)

Granite is 0.95–1.00 correct on the seven non-arithmetic tasks. Swapping C: addition loses 0.64–0.75, subtraction 0.80–0.86, multiplication 0.36–0.44, numeric knowledge 0.04, capitals 0.00; those seven tasks no more than 0.02. But switching off all MLPs at the last token also makes six of the seven tasks lose only 0.13–0.25 (`lookup` 0.93), so by R6 a name still cannot be read. OLMo-2 is only 0.50–0.71 correct on six tasks, so it is no clearer.

### Results for seeds 20 and 21 (2026-12-28): each seed failed one control at `split-same`

| Criterion | Seed 20 / seed 21 | |
|---|---|---|
| 1. new task with the lending task | passed / passed | passed |
| 2. different tables | 0 / 0 of 15 pairs | passed |
| 3. `split-same` agrees with the independent check (new rule) | passed / **failed**: `look`–`mix` called the opposite way | **failed** |
| 4. `plain-same` | (15/15 pairs "shared" on both) | **not read** |
| 5. cluster control at `split-same` | **failed** / passed | **failed** |
| 5. control: `routed-same` separated, `shared-same` not separated | passed / passed | passed |
| 5. `plain-same` | all four parts passed / all four parts passed | **not read** because of the cluster control |
| 6. control / lowest spread from `look` | 0.05 and 0.68 / 0.06 and 0.44 | passed |

The prediction "all criteria pass" was wrong.

**The failure is always in the `mix` task of `split-same`.** On seed 21, the signal swap calls `look`–`mix` shared (0.88), while the independent check gives 0.16. But when only the neuron group of `mix` is kept, `mix` itself is also left at only 0.37: this task is spread over several groups, so the independent check (keeping only one group) cannot score it. This is an interpretation made after seeing the results. The output-only edit cannot settle it, because the edited task could not learn the foreign table (0.27).

**Stop here.** Criterion 3 has already been changed once. Changing it again and rerunning would be tuning until it passes. A formal conclusion needs a different control, where the shared/private boundary is *planted* rather than measured.

Descriptive numbers, four seeds 8, 9, 20, 21:

| | Seed 8 | 9 | 20 | 21 |
|---|---|---|---|---|
| `plain-same`: lowest same code / lowest follows | 0.86 / 0.90 | 0.88 / 0.94 | 0.92 / 0.95 | 0.78 / 0.93 |
| `plain-diff`: highest same code / highest follows | 0.47 / 0.23 | 0.47 / 0.22 | 0.43 / 0.21 | 0.38 / 0.22 |
| `plain-same`, swap K: least task loss / knowledge loss | 0.80 / 0.02 | 0.79 / 0.02 | 0.79 / 0.02 | 0.79 / 0.06 |
| `plain-same`, swap F: knowledge loss / largest task loss | 0.45 / 0.04 | 0.48 / 0.04 | 0.47 / 0.05 | 0.38 / 0.11 |
| `shared-same`, swap K: knowledge loss | 0.54 | 0.46 | 0.45 | 0.43 |
| `split-same`: rank correlation between same code and the independent check | 0.89 | 0.82 | 0.94 | 0.82 |
| `plain-same`: edit the output of `pick`, spread to other tasks | 0.36–0.44 | 0.35–0.43 | 0.53–0.58 | 0.11–0.18 |

