# Criteria written beforehand: do more loops help Dory2.0-4B answer multi-step questions at once? (2026-12-28)

Code: `dory.py`, which takes the tasks, the prompts and the answer reading from `harder.py`. Model: `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16`, revision `d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be`, run through NVIDIA NeMo AutoModel at commit `74edbde1728f525e1c9339216034f70555565ceb` (versions: `results/dory/env.txt`). When this was written **no question of any task had been put to the model**. The real weights had only been asked a handful of unrelated easy questions, to see that they load.

## Question

Dory2 runs a block of its layers k times with the same weights (k = 1 to 4). When the model must answer at once, do more loops help it solve questions that need several steps?

## Material

- **Tasks:** the eight of `harder.py` (turn, switch, order, linked, liar, sum, day, count) at 1 to 4 steps, each with its look-up twin, where the answer is written in the text.
- **Formal set** (`results/dory/data/formal.json`, new seed 20261228): up to 100 squares (400 questions) for every task and depth, the same for every k. No question twice within a cell. Small pools give fewer squares: turn.1 40, turn.2 80, linked.1 56, liar.1 80, day.1 36, and the look-up twins of switch (6), linked (56) and liar (12).
- **Granite set** (`granite.json`): the questions Granite 2B was asked. It serves the comparison and any change of wording.
- **Answer at once:** thinking off, so the prompt ends in an empty `<think></think>`, then `Answer:` as for Granite. For sum and count a space follows, because " 5" is two tokens in this tokenizer and the digit must be the first token the model writes. Greedy, up to 8 tokens, read as in `harder.same`.

## Which tasks count

A task counts only if its look-up twin is answered right in at least 0.95 of the questions **at every k**, so that a gain cannot come from reading better. At least 5 of the 8 tasks must count. Otherwise the result is "cannot be read".

The 0.95 gate is coarse where the look-up pool is tiny: the twin of `switch` has 24 questions, so two errors fail it, and that of `liar` has 48, so three errors fail it. The gate itself does not change.

## Criteria

All intervals are 95%, from 10,000 bootstrap draws of whole squares within every cell, with the counted tasks weighted equally.

| | Passes if |
|---|---|
| **D1 (main).** Mean accuracy over the counted tasks at depths 2 to 4, k=4 minus k=1, paired over squares | the difference is at least 0.10 and the interval lies above 0 |
| **D2.** The k=4 minus k=1 gain at depths 3 and 4, minus the same gain at depth 1 | the interval lies above 0. If depth 1 is already at 0.95 or more at k=1 (mean over the counted tasks) there is no room to gain there, and D2 is then weak evidence |
| **D3 (gate for the core measurement).** At some k, counted tasks that, at depth 2 or at depth 3, have accuracy of at least 0.90 **and** at least half of their squares right four times | there are at least 4 such tasks |

`sum` and `count` stay in, but D1 is also reported without them, because a linear classifier on words and positions beats the most frequent answer on both (`results/dory/data/cheat.json`: `sum` 0.30 to 0.48 against 0.18 to 0.24, `count` 0.50 to 0.65 against 0.33 to 0.40). The same classifier also beats it on `turn` (0.49 to 0.50 against 0.27 to 0.33), and by a little on `day` at depths 2 to 4 (0.20 against 0.15). So above-chance accuracy on those tasks does not by itself show that a task was solved; the all-four-right share and the change with k are what to read there. On `switch`, `order`, `linked` and `liar` the classifier is at chance.

For the same reason D1 is reported a third time, without `sum`, `count` **and** `turn`: the classifier beats chance on `turn` too (0.49 to 0.50 against 0.27 to 0.33). This is an extra report, added before any task question was put to the model; the main D1 rule does not change.

**Reported without a threshold:** k = 2 and 3; written steps with thinking off (k = 1, 2, 4; depths 2 and 4); the model's own thinking mode (k = 2 and 4; depths 2 and 4), where a reply that does not finish counts as wrong and the finished share is given beside it; the comparison with Granite 2B on the Granite set.

## Batching: the first tolerance failed, and the rule that replaces it

The first check on the real weights asked for the same top token and a difference in log-probability under 0.1 on the ten likeliest tokens between a question alone and in a batch. **It failed** (`results/dory/checks.json`, `padding_ok: false`, kept as it was). Largest logit difference at k=1 and k=4: 0.203 for a batch of equal length **without any padding**, 0.219 for padded batches; log-probability difference 0.16 and 0.11 without padding, 0.16 and 0.23 padded; the top token was the same everywhere. So most of the difference appears without padding, which points to BF16 rounding depending on the batch. That is a hypothesis, and the rule below measures whether answers change.

The rule was set **after seeing these logit differences and before any accuracy**:

- 400 Granite-set questions, 10 different ones for every task and depth and look-up twin, drawn with seed 20261228. At k=1 and k=4 each is answered alone (one row, the prompt in one pass), in a batch of questions of the same token length (no padding; filled with other Granite-set questions of that length), and in the very batch `direct` would put it in.
- The answer is the first word of the reply, as `harder.same` reads it.
- At both loop counts: (a) the share of answers that differ from alone is at most 2 points higher for padded than for equal-length batches, on the same questions; (b) padded accuracy is within 2 points of accuracy alone.
- (a) and (b) pass: run padded batches. (a) fails: batch only prompts of equal length, if (b) holds for those. Otherwise batch size 1, if the formal direct run still takes 2 hours or less; if not, stop.

**Outcome (2026-12-29, `results/dory/checks.json`): passed, `direct` runs padded batches.** Answers that differ from alone, of 400: k=1 padded 3, equal length 4; k=4 padded 2, equal length 2. Accuracy alone / padded: 0.4975 / 0.49 at k=1, 0.6075 / 0.61 at k=4 (these accuracies were seen only in this test, after the rule was written).

## Changes of wording

Any change to a prompt must be decided on the Granite-set questions, chosen by the look-up twins only, and written down here, **before** the formal set is put to the model. After that nothing changes.

### Log

**2026-12-29, answer reading, after the pilot on the Granite set.** A direct reply that opens with "`<name>` faces" or "`<name>` still faces" before a direction is now read from the direction. Evidence, look-up twin and reply form only: every wrong reply of `turn.look` had that form (192 of 192 questions at k=1, 169 at k=2, 106 at k=3, 40 at k=4), and `harder.same` took the name for the answer. No reply to a question that needs steps had that form, so no score of such a question changes. No prompt was changed. The other look-up failures (`switch` at k=1, `order` at every k, `liar` at k=1 to 3) are bare wrong yes/no answers and nothing was changed for them. The batching rule still passes under this reading (accuracy alone / padded 0.5225 / 0.515 at k=1, 0.6125 / 0.615 at k=4).

## Exploratory trial: thinking first (added after seeing the pilot)

Added on 2026-12-29, **after** the pilot on the Granite set had been seen. No pass or fail rule; it changes none of the criteria, and no formal-set question is used.

- Question: when Dory may think first, can it solve the multi-step questions it fails at once?
- The model's own thinking mode, k=4: all eight tasks, depths 2 and 4, 8 whole squares per cell (512 questions) drawn with seed 20261228 from the Granite questions that the pilot put to `direct`, so the two can be compared question by question.
- Up to 2,000 new tokens. Accuracy is given over all questions (unfinished = wrong) and over finished replies.
- Squares are taken in rounds of 2 per cell; batches of 12, depth 2 of every task before depth 4. At most about 60 minutes of generating; 14 remain, because five starts (24, 16, 24, 24 and 16 rows) ran out of GPU memory on their first batch and saved no reply (46 minutes). Causes: the allocator keeping every old size of the growing cache (unused blocks are now released every 100 tokens, which changes no computation), and too many rows of long replies to fit beside the 1.5 GB kept free for other programs. If k=4 is complete and time is left, k=1 on the same questions.
- Files: `results/dory/trial_reason_k*.json`. Code: `python dory.py trial`.
- Outcome: only 24 of the 512 questions were covered (k=4, depth 2 of turn, switch, order, linked, liar, sum; one square each); k=1 was not run.

## Limits known beforehand

- k=1 may be weaker because the model was trained less at one loop, not because the task needs steps. D2 bears on this but does not settle it.
- Dory differs from Granite in design, data and training, and in size. A difference between them says nothing about size.
- One model, one run.
- The look-up twins of switch and liar have only 6 and 12 squares. Some formal questions of the small pools are also in the Granite set (916 questions in all), so a wording change would have been chosen partly on questions that are also tested.
- The GPU is shared with the user's programs. A direct batch is 48 questions, the same size and the same questions in the same order at every loop count (shortest prompts first within a cell), so rounding hits k = 1 to 4 alike; without room for the whole batch a run waits instead of shrinking it. Think uses 32 and reason 12 (16 rows of 2,000-token replies did not fit in the exploratory trial); these two may split a batch that keeps running out of memory, which is then recorded in the result file. Before any accuracy is measured the batching rule below must have been applied; without it the other modes refuse to run.
- The GDP layers run through NVIDIA's plain torch reference kernel (no `fla` on native Windows). A prompt is fed column by column through the cache; on a tiny model this equals the one-pass forward to rounding.
