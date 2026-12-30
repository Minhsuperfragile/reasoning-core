# Criteria written beforehand: is there one core for many kinds of reasoning, measured at every token (2026-12-28)
*Translated from the Vietnamese original, PREREG_EVERYWHERE.md at commit edc6ed7. File names in the text are those of that commit.*

Code: `everywhere.py`. Model: Granite 3.1 2B instruct. When this part was written, **no real reasoning task had yet had its units scored or had any group removed**; only their rate of correct answers had been looked at, to choose the wording. All choices were tuned on the planted tables, seed 1.

## Why the measurement is redone

`swap_real.py` looks only at the MLP at the last token, which six of the seven reasoning tasks hardly use (section 14 of the report). Here every token is measured, both the MLP neurons (327,680) and the attention heads (1,280).

## The measurement

- **2×2 questions.** Each question has two facts; changing each one and changing both gives four cells, with the same number of tokens. Only questions where the model is right in all four cells are used.
- **Interaction part** of a unit: the part of its activity in this cell that does not equal the sum of the effects of each fact. A unit that only reads the question has no interaction part.
- **Harm** of a group: remove the group's interaction part at every token. 0 = the answer does not change, 1 = the same as removing it in every unit.
- **Choosing the group for a hidden task:** each unit is scored by the task, among the remaining tasks, that uses it *least*; units that the paired look-up tasks of those tasks use at 1/10 or more are excluded; the top 300 units are taken. The hidden task and its look-up task take no part in the choice.
- **R** = the harm of this group divided by the harm of the group chosen with that task itself. The score of a task family is **the R of the worst task**.

## Planted control

Neurons are added to Granite and taught random tables "a op b = digit"; all original weights are locked.

- `one`: one table, one neuron group, four ways of asking (two answered with digits, two with words). Each pair of numbers is taught in only two ways of asking, and tested only in the other two. Answering correctly proves sharing.
- `many`: the same tables, but each way of asking has its own operation and its own neuron group. A group is switched off completely when its operation is not in the question.

## Two ways of measuring dropped during trials

1. Swapping the group's values for values from a question with a different answer: `many` got 0.88–0.98, almost like `one` (0.98–0.99).
2. As above, additionally excluding units that the look-up tasks use: `many` still got 0.40–0.98.

Both are wrong because changing the neurons that read the question is also changing the question. With the interaction part, at seed 1 the worst task got 0.80 (`one`) and 0.37 (`many`); in the earlier planted version it was 0.83 and 0.37. On individual tasks the two types are closer (`many` at most 0.72), so only the worst task is read.

## Official run

Seeds 2 and 3: new tables, new planted neurons, new questions. Once per seed, 48 questions per task for each step, no further tuning.

| Criterion | Required, on both seeds |
|---|---|
| E1. `one` | worst task ≥ 0.70 |
| E2. `many` | worst task ≤ 0.55 |
| E3. Four phrasings of the same ordering task (`orders`) | worst task ≥ 0.70 |
| E4. Random group with the same number of units in each layer | harm ≤ 0.15 on every task |

**The main question** (family `reason`: `order`, `rule`, `elim`, `hop`, `box`, `give`) is read only when E1–E4 pass:

- **"One core for all tasks":** worst task ≥ 0.70, and the harm on every paired look-up task ≤ 0.20.
- **"No core for all tasks":** worst task ≤ 0.55.
- Otherwise, or if the two seeds get different names: "unclear".
- If there is a core: it is separate from knowledge when its harm on the knowledge questions (capitals, languages) is ≤ 0.20.

A task with fewer than 24 questions correct in all four cells is dropped from the family and this is stated; at least four tasks must remain.

**Also reported, with no threshold:** each pair of tasks (group chosen with one task, tried on the other); which layers the group lies in, and how many attention heads it contains.

**Predictions.** E1–E4 pass. Main question: "no core for all tasks".

**Weaknesses known in advance.** (1) "No core" speaks only about units that are neurons and attention heads, and about a core that *all* tasks use; a core encoded along directions spread over many neurons could be missed. (2) The planted tables lie in the MLP, so the control does not separately test the ability to find a core in attention. (3) Choosing by the task that uses a unit least is stricter with six tasks than with four. (4) All tasks are short, with one-token answers.

## Results (2026-12-28): the main question is NOT read

The criteria and code did not change during the run (hashes: `results/everywhere/frozen.txt`). After the criteria were written but before any measurement, the questions of the `elim` task were fixed ("lacks/has" became "does not/does indeed have"), because the four cells differed in token count.

| Criterion | Required | Seed 2 / seed 3 | |
|---|---|---|---|
| E1 `one`, worst task | ≥ 0.70 | 0.89 / 0.77 | passed, but seed 2 has only two tasks left |
| E2 `many`, worst task | ≤ 0.55 | 0.54 / 0.37 | passed; seed 2 is close to the threshold and has only three tasks left |
| E3 `orders`, worst task | ≥ 0.70 | 0.24 / 0.11 | **failed** |
| E4 random group | ≤ 0.15 | highest 0.24 (`one`, seed 3) | **failed** |
| `reason`, worst task | – | −0.01 / −0.01 | **not read** |

- **The ratio R is meaningless for most of the real tasks.** On `order`, `hop`, `box`, `give` and the whole `orders` family, the group chosen with *that task itself* causes harm of only 0.00–0.08. Dividing by a number near 0 gives noise. The criteria did not anticipate this: they should have required a large enough denominator.
- Only `rule` and `elim` have a private group that is strong enough (0.87–0.97). The group chosen by the other five tasks causes no harm on these two (−0.01–0.00).
- At seed 2, three of the eight planted ways of asking were dropped for not having learned enough (`one.story`, `one.code`, `many.sym`). The "at least four tasks" rule was written only for the `reason` family, so E1 and E2 at seed 2 pass by the letter but weakly.
- E4 failed on the shared table. A possible explanation, not checked: each layer has only 80 added neurons, so a random group matched in count often hits that very table.
- The prediction "E1–E4 pass" was wrong.

### Diagnosis after seeing the results (exploratory, seed 3)

`everywhere_diagnose.py`. Harm on the reasoning tasks:

| Group of 300 units | `order` | `hop` | `box` | `give` | `rule` | `elim` |
|---|---|---|---|---|---|---|
| The task's own, nothing excluded | 1.01 | 1.03 | 1.04 | 1.02 | 1.01 | 0.99 |
| The task's own, look-up units excluded (×10) | 0.02 | 0.01 | 0.03 | 0.04 | 0.97 | 0.86 |
| **The paired look-up task's** | **1.01** | **1.03** | **1.04** | **1.02** | **1.00** | **0.96** |

So the yardstick is not weak; the step that excludes look-up units had excluded almost everything these four tasks use. Taking 20,000 units instead of 300 also gives only 0.04–0.15.

With nothing excluded, the shared group (chosen with the other five tasks):

| Harm on | Shared group | Random group of the same size (3 times) |
|---|---|---|
| The hidden reasoning task | 0.79–0.93 | 0.19–0.61 |
| Its look-up task | 0.75–0.88 | 0.18–0.46 |
| Knowledge | 0.28–0.33 | 0.06–0.28 |

The harm is almost entirely due to 113–125 attention heads; the remaining 175–187 neurons cause only 0.04–0.10.

**Not used to conclude "there is a core".** With nothing excluded, this measurement also gives `many` up to 0.68–1.00 at seed 1, so it cannot tell shared from private.
