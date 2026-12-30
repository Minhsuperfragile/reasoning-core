# Testing the "reasoning core" on small models

*Translated from the Vietnamese original, which is README.md at commit edc6ed7. Section numbers are unchanged.*

Report dated 2026-12-23. The original tweet: remove ~97% of the MoE neurons of a Qwen 35B model, without retraining, and the model forgets trivia but can still reason and use tools.

## Conclusion

> **Update 2026-12-28 (section 16):** on real multi-step reasoning tasks, Granite 2B answering immediately can do at most one step. Letting it write out a solution gives a clear improvement on some tasks (running addition and subtraction, two-step light chains, counting people), but many tasks still cannot be solved. This is the first time in this repo that the model's own ability is the bottleneck.
>
> **Update 2026-12-28 (section 15):** measured at every token, including attention, on Granite 2B. The question "is there one core for six kinds of reasoning" **still cannot be answered**: two controls failed. A diagnosis run afterwards suggests why: in four of the six tasks, the important units almost coincide with the units used to *look up* a fact given in the prompt.
>
> **Update 2026-12-28 (section 14):** no shared reasoning core has been found. What can be seen is narrower: a group of *computation* neurons. On the small models, six tasks with the same operation share one group, and this group is separate from knowledge in all four new seeds; but one control failed, so this is not yet an official conclusion. On real models, four ways of asking for an addition share the same code in OLMo-2 and Granite, while addition and multiplication do not. The "separate from knowledge" part is not confirmed: Granite narrowly failed the threshold, and Qwen failed outright.
>
> **Update 2026-12-25 (section 10):** tried a new measure, RCI, on Granite dense 2B and OLMoE. There is a half of the neurons that is shared across all the hidden skill clusters, but it is not yet a core specific to reasoning: removing it also loses knowledge. Reselecting 5 times on OLMoE gives the same conclusion. The part found only in the skill sets turns out to mainly process numbers.
>
> **Update 2026-12-24 (section 9):** repeating section 8 on OLMo-2 1B holds only half way. Skills are still kept much better than with random removal, but knowledge is **not** selectively trimmed as it is in Granite. The conclusion that "knowledge can be trimmed out" currently holds only for Granite dense 2B.
>
> **Update 2026-12-24 (section 8):** on Granite dense 2B, trimming knowledge out works, extracting a reasoning core does not yet. Removing 16% of the MLP neurons of Granite dense 2B loses most of the tested knowledge, while multiple-choice skills stay almost unchanged. Beyond that level, logic breaks first.
>
> **Update 2026-12-24 (section 7):** neurons selected by causal effect, hiding one skill at a time. There is a part shared between skills, but it is not yet an independent reasoning core: it can pick the answer but cannot write text.
>
> **Update 2026-12-24:** section 6 tests 13 more checkpoints and corrects point 2 below. The phenomenon also appears in dense models, and most of it is already present in the base model, before post-training.

1. **The main idea is partly right.** Granite 1B keeping 25% of its neurons loses almost all knowledge recalled from memory (0.08 left) but keeps most of its ability to do tasks where all the information is in the prompt (0.73), and still calls the calculator correctly 100% of the time.
2. **On Qwen3.5-0.8B (dense) it is weak, but not on every dense model** (see section 6). Qwen loses both almost at the same time. The gap is only clear at the 50% keep level (0.29 versus 0.53).
3. **There is no evidence yet for a shared "reasoning core".** What is kept depends on the calibration data: calibrating on reasoning tasks keeps computation, calibrating on knowledge questions keeps knowledge. This looks more like task-specific pruning. Multi-step logical deduction did not survive in this experiment.
4. **"Says it does not know instead of making things up" did not replicate.** The highest refusal rate was 8.7%. Most answers are wrong, repeat words or are meaningless.
5. **The 97% figure does not apply to small models.** At the 3% keep level, both models break.

Scores in the report: 0 = chance, 1 = same as the original model.

## 1. The tweet against the original logs in the repo

Read from [FIELD_LOG.md](https://github.com/ParkingSoman/Cale_Experimentation/blob/main/research/qwen4_35b_lab/decomposition/avengers_results/FIELD_LOG.md), the build logs and the transcripts. The 35B model was not rerun. To reproduce the tables: `python -m experiments.pruning.audit_original`.

| What the tweet says | What the data shows | Assessment |
|---|---|---|
| Remove ~97% of the MoE neurons, no retraining | The builds that have a build log keep 3.25–4.39%. The write weights are re-solved with a closed-form formula, without gradients. | Correct |
| Under 3 billion parameters | The PLE table is not counted. A code comment says this table has 20.5 billion parameters, and all 13 runs read it. The 3 billion figure also assumes a 32K vocabulary, while the code by default does not enable that limit. | Important information missing |
| Proves logic, joins CSVs, uses a calculator | Real, but gathered from several builds. The best build passes 4/12 tasks, the average is 2.2/12. The CSV join task passes in only one build. | Correct but selective |
| Asked for a capital, says "I don't know" | The main task set has only one question (Eritrea), and two builds said Eritrea is a "fictional" place. The default calibration set already contains prompts about fictional entities. | Weak evidence |
| As the error falls, new abilities emerge | Rank correlation between error and number of tasks passed: +0.21 (p = 0.53, 11 builds). If the rule were true, this number should be clearly negative. | Their data does not show it |
| Measured on a half of the data never seen before | The neuron selection score is computed on both halves, and the test half is also used to choose the ridge. | Not accurate |
| Almost solved a multi-step web task | Matches build `av4`: searched, opened the page, correctly read 127 °C, then repeated `calc("127 Celsius")` until it was stopped. | Correct |

## 2. Experiment

| | Qwen3.5-0.8B | Granite-3.1-1B-A400M |
|---|---|---|
| Type | Dense | MoE, each token uses 8/32 experts |
| MLP neurons | 86,016 | 393,216 |
| Role | Proposed model, same family as the original | Control with the right MoE structure |

**Why an MoE model is needed.** In the 35B build, each token uses only 8/256 experts, that is 3.1% of the neurons. Keeping 3–4% means there is still about 1 times the number of neurons that one token needs. The equivalent level on Granite is keeping **25%**. On a dense model, keeping 3% is a cut about 32 times heavier.

**Method.** Following the original: go layer by layer, score neurons by their energy on the calibration data, keep the top group, and re-solve the write weights with ridge. I added a test set that takes no part in any step.

**Tests.**
- *Knowledge recalled from memory:* 115 capitals, 200 SciQ science questions without the passage.
- *All information in the prompt:* the same 200 SciQ questions with the passage, and 6 self-generated task types (ordering, rules, table look-up, addition and subtraction, CSV sums, number copying), 200 questions each.
- *Text generation:* open-ended capital questions, calling the calculator, trusting the calculator's result.

## 3. Results

![Results](../results/figure.png)

### Knowledge and the ability to do tasks from the prompt

Neurons are selected on reasoning traces, as in the original. Square brackets are the 95% confidence interval of the gap.

| Kept | Granite: knowledge | Granite: in-prompt | Gap | Qwen: knowledge | Qwen: in-prompt | Gap |
|---|---|---|---|---|---|---|
| 50% | 0.06 | 0.78 | +0.73 [0.63, 0.81] | 0.29 | 0.53 | +0.25 [0.16, 0.35] |
| **25%** | **0.08** | **0.73** | +0.65 [0.56, 0.74] | 0.29 | 0.39 | +0.10 [0.00, 0.20] |
| 12.5% | 0.03 | 0.48 | +0.44 [0.35, 0.50] | 0.21 | 0.28 | +0.07 [−0.02, 0.17] |
| 6.25% | 0.05 | 0.23 | +0.18 [0.09, 0.24] | 0.17 | 0.21 | +0.05 [−0.04, 0.14] |
| 3.1% | 0.04 | 0.22 | +0.17 [0.10, 0.23] | 0.14 | 0.16 | +0.02 [−0.06, 0.11] |

At 3–6%, what remains of the "in-prompt" score is mostly number copying.

### What is kept depends on the calibration data

Raw accuracy, keeping 50% of the neurons. The "chat-format knowledge" arm has the same format as the reasoning arm and differs only in topic, so the difference is not due to format.

| Calibrated on | Granite: capitals | Granite: add/subtract | Qwen: capitals | Qwen: add/subtract |
|---|---|---|---|---|
| Original model | 0.99 | 0.72 | 1.00 | 0.94 |
| Reasoning traces | 0.26 | **0.73** | 0.50 | **0.81** |
| Chat-format knowledge | **0.63** | 0.30 | **0.69** | 0.27 |
| Chance | 0.25 | 0.25 | 0.25 | 0.25 |

### Does the way neurons are selected matter?

Yes. Scores on in-prompt tasks, keeping 25%:

| Selection method | Granite | Qwen |
|---|---|---|
| Energy, reasoning traces | **0.73** | **0.39** |
| Same as above, without re-solving the weights | 0.53 | 0.30 |
| Random (2 runs) | 0.17 and 0.07 | 0.22 and 0.17 |
| By weight magnitude | 0.09 | 0.22 |

### The "scaling law"

- **Error against the number of neurons kept** fits a power law: exponent −0.47 (R² = 0.99) on Granite, −0.42 (R² = 0.91) on Qwen. There are only 5–6 points per model.
- **Does the error predict ability?** When comparing builds that keep the same number of neurons, the rank correlation is −0.74 on Granite and −0.20 on Qwen. So yes on MoE, weakly on dense.
- **There is an exception:** Granite keeping 50% without re-solving the weights has a higher error (0.275 versus 0.157) but does the tasks better (0.90 versus 0.78).

### Real output (Granite)

| Keep | Question | Answer |
|---|---|---|
| 25% | Use the calculator to compute 7490 × 563 | `<tool_call>[{"arguments": {"expr": "7490 * 563"}, "name": "calc"}]` |
| 25% | Capital of Italy? | "The capital of Italy is a unique and unique, unique, unique…" |
| 50% | Capital of Lithuania? | "…not explicitly defined in the context provided. Lithuania is a term used in a specific context…" |

The last answer resembles the 35B build calling Eritrea "fictional": the model does not know that it does not know; rather, it no longer recognises the country name.

## 4. Limitations

- **Deep reasoning has not been tested well.** The original Granite cannot do the two logic tasks (ordering, rules), so they are excluded from Granite's score. The original Qwen can do them, but loses both when keeping 50%. "In-prompt" is therefore mainly reading comprehension, look-up, calculation and copying.
- **The calculator task is easier than in reality.** About 10% of the reasoning calibration prompts use this same `calc` tool, and there are also addition and subtraction tasks. The numbers differ but the task types are familiar.
- **Granite has only 32 experts**, the original has 256. The results support the mechanism; they do not prove the 97% figure.
- **One calibration set of each kind**, about 52–55 thousand tokens for fitting (the original had about 105 thousand). The confidence intervals only account for noise from the choice of questions.
- **Differences from the original:** PLE, hyper-connections, the shared expert and 6-bit quantisation are dropped; neurons are split evenly across layers.
- **Changes made after seeing the data:** scores below chance are counted as 0, because Qwen's CSV task dropped to 0.07. This favours the tweet's hypothesis. The chat-format knowledge arm was also added after looking at the Qwen results.

## 5. What should be done next

Try OLMoE-1B-7B (64 experts, 6.9 billion parameters): it is sparser than Granite and can be pruned layer by layer on a 16 GB GPU. Logic tasks that the original model does well should be added, and calibration should use data that does *not* contain the task types to be tested. That is a direct test of the "shared reasoning core" hypothesis.

## 6. Where does the phenomenon come from: architecture, pretraining or post-training?

Dated 2026-12-24. 13 public checkpoints were pruned in the same way: Granite 3.1 MoE 1B and dense 2B (base, instruct), OLMoE 7B (base, SFT, DPO, RL), OLMo-2 1B dense (base, SFT, DPO, two RL versions).

**Conclusion**

1. **It is not only in MoE.** Granite dense 2B has a gap at least as large as Granite MoE.
2. **Most of it is already there in the base model.** The base version has 82–96% of the instruct version's gap in Granite MoE, 88–109% in OLMoE and 74% in Granite dense.
3. **No effect of RL is seen on OLMoE.** On OLMo-2 (dense) there is a small increase at the two deep pruning levels. Both of these RL steps are very light, so nothing can be said yet about heavy RL.
4. **What is really different about MoE:** random pruning loses almost every ability, while dense models still keep part of them.

**Models compared on the same task set** (reading comprehension, table look-up, addition and subtraction, number copying), keeping half the number of neurons that one token needs:

| Model | Knowledge | In-prompt | Gap | In-prompt under random pruning |
|---|---|---|---|---|
| Granite MoE, base | 0.01 | 0.66 | +0.65 | 0.03 |
| Granite MoE, instruct | 0.00 | 0.62 | +0.62 | 0.06 |
| OLMoE, base | 0.11 | 0.56 | +0.45 | 0.07 |
| OLMoE, after RL | 0.14 | 0.57 | +0.44 | 0.08 |
| Granite dense, base | 0.20 | 0.97 | +0.77 | 0.34 |
| Granite dense, instruct | 0.20 | 0.99 | +0.80 | 0.62 |
| OLMo-2 dense, SFT | 0.42 | 0.91 | +0.49 | 0.46 |
| OLMo-2 dense, after RL | 0.45 | 0.95 | +0.50 | 0.45 |

**Effect of each step alone** on the gap, on each model's full task set:

| Step | Weights changed | Keep 1x | Keep 1/2 | Keep 1/4 |
|---|---|---|---|---|
| Granite MoE: base → instruct | 5–6%, router 11% | +0.13 [0.06, 0.19] | +0.02 [−0.02, 0.07] | +0.04 [−0.01, 0.08] |
| Granite dense: base → instruct | 5% | – | +0.14 [0.06, 0.21] | +0.07 [0.01, 0.12] |
| OLMoE: base → SFT | 8% | +0.08 [0.01, 0.14] | −0.04 [−0.11, 0.03] | +0.01 [−0.06, 0.07] |
| OLMoE: DPO → RL | 0.15% | +0.02 [−0.03, 0.06] | +0.01 [−0.04, 0.06] | −0.01 [−0.07, 0.06] |
| OLMo-2: DPO → RL (RLVR1) | 0.2% | – | +0.04 [−0.03, 0.11] | +0.09 [0.02, 0.15] |

**Neither of the two hypotheses about RL on MoE is supported.**
- *The router shifts:* tokens still use 88–94% of the same experts as in the base model.
- *Sparse gradients:* in Granite, experts that are called more often change more (rank correlation +0.6), but in OLMoE it is the opposite (−0.4).

**The calibration text matters more than post-training.** When neurons are selected on knowledge text, the gap almost disappears in OLMoE (+0.00 to +0.02) and reverses sign in Granite dense (−0.12). This is again evidence against a fixed "reasoning core".

**Limitations**
- The public OLMo-2 1B base is not the original of the SFT version (weight cosine 0.00), so this chain starts from SFT.
- Granite dense is almost twice as large as Granite MoE. The pretraining of OLMoE and OLMo-2 also differs.
- The confidence intervals only account for noise from the choice of questions; there is only one set of calibration text of each kind. Many comparisons were made at once, so OLMo-2's small increase needs to be replicated.
- Multi-step reasoning has still not been tested well. The two-step look-up task survives only in Granite dense instruct keeping 50% (0.92; unpruned 0.98).
- The format is "Question / Answer" for every checkpoint, so the scores cannot be compared directly with section 3.

**To rerun:** `python -m experiments.pruning.make_common` → `python -m experiments.stages.run_stages granite_moe granite_dense olmo2 olmoe` → `python -m experiments.stages.weight_change <group>` → `python -m experiments.stages.analyze_stages`. Full tables: `results/stages/tables.txt`. Only one layer is loaded on the GPU at a time (`src/rcore/stream.py`), which needs about 9 GB of VRAM. `tests/check_stream.py <repo>` compares the scores with stock HuggingFace.

## 7. Trying to separate out a core with causal scores

Dated 2026-12-24. Model: Granite 3.1 dense 2B instruct. No re-solving of weights, no training.

**Conclusion**

1. **There is a part shared across several skills.** Keeping 50%, the neuron set selected with one skill hidden still does that skill better than the control: +0.23 [0.19, 0.26]. This advantage is uneven and is still +0.10 when keeping 25%.
2. **That part is not a separable reasoning core.** Removing it from the original model does not harm the hidden skill more than random removal does: −0.02 [−0.06, 0.02].
3. **It cannot yet be used as a model.** The model keeping 50% picks the right multiple-choice answer, but when it writes it repeats words and is wrong.
4. **The reverse direction separates more cleanly.** Removing the 12% of neurons specific to knowledge: the knowledge score drops to 0.69, the skills are unchanged (1.01), and the trial writing samples are still coherent.

**Method**
- A neuron's score = an estimate of how much the margin of the correct answer drops if the neuron is held fixed at its mean value. Compared with actual removal on 24 groups of neurons, the rank correlation is +1.00.
- Each round prunes 12% and then rescores on the pruned model. Each skill has equal weight.
- Skills: logic (ordering, rules), look-up (one and two steps), computation (addition and subtraction, CSV, word problems), state tracking, counting. Test questions do not overlap with the questions used for selection. Capitals are never used for selection.
- "+ random" control: keep the part shared with the knowledge set and replace the rest with random neurons, the same number in each layer.

**Scores on the hidden skill** (0 = chance, 1 = unpruned)

| Hidden skill | Keep 50%: core | + random | Knowledge set | Keep 25%: core | + random |
|---|---|---|---|---|---|
| Logic | 0.39 | 0.34 | 0.60 | 0.17 | 0.08 |
| Look-up | 0.98 | 0.97 | 0.94 | 0.88 | 0.46 |
| Computation | **0.53** | 0.02 | 0.00 | 0.00 | 0.00 |
| State tracking | 1.00 | 0.88 | 0.55 | 0.49 | 0.68 |
| Counting | **0.83** | 0.40 | 0.21 | 0.31 | 0.14 |

Logic does not transfer: the set selected on knowledge does even better (0.60 versus 0.39).

**Removing about 12% of the neurons from the original model**

| Removed | Knowledge | Mean of 9 task types |
|---|---|---|
| Specific to reasoning | 0.99 | 0.48 |
| Specific to knowledge | 0.69 | 1.01 |
| Random, same number per layer as "specific to reasoning" (2 runs) | 0.95 | 0.58 |

**Do the same neurons come out?** The two sets selected from non-overlapping skills (logic and look-up; computation, state tracking and counting) overlap by 85%, but random selection with the same layer distribution already gives 77%. Counting only neurons outside the knowledge set: 68%, random 54%, and 86% when reselecting with new questions of the same skills. So one part is shared and one part is tied to the skill.

**Compared with the old method.** On the 9 task types used for selection, gradual pruning reaches 0.86 versus 0.70 for the energy method at the 50% keep level, and 0.47 versus 0.12 at 25%. When pruning in one shot instead of gradually, the new method is not clearly better.

**Text written by the build keeping 50%**

| Question | Answer |
|---|---|
| Capital of Italy? | "The capital of Italy is the city city city city…" |
| 14 apples, buy 9, give away 5, how many are left? | "14 + 9 = 23 / 23 + 5 = 28 …" |

The most likely reason: the neuron score only measures picking the right answer, so 87% of the kept neurons are in the first half of the model, while the last layers are almost entirely removed. This cause has not been tested separately.

**Limitations**
- One model, one set of questions for selection. The confidence intervals only account for noise from the choice of test questions; the two random pruning runs differ quite a lot (counting: 0.80 and 0.34).
- The way of combining scores (mean) and the gradual pruning method were chosen on the validation questions of all five skills, including the skill that is later hidden.
- "State tracking" and "counting" have only one task type each. Two other types were excluded because the original model scores below 0.8 on them.
- Only the MLP is pruned. Attention is unchanged.
- Text writing was tried on only 4 questions and not scored.

**To rerun:** `python -m experiments.core.run_core_scores` → `python -m experiments.core.run_core build` → `python -m experiments.core.run_core test` → `python -m experiments.core.analyze_core`, `python -m experiments.core.check_core`. Full tables: `results/core/tables.txt`, `results/core/checks.txt`.

## 8. Gradually trimming away knowledge

Dated 2026-12-24. Same model and neuron scoring as in section 7. Each round removes 4% of the neurons that rank high on knowledge but low on both skills and reasoning text, then rescores. No training.

**Conclusion**

1. **A reasonable stopping point is about 16%.** Knowledge is down to 0.26, skills are still at 0.96, reading comprehension still at 0.97. Random removal of the same number in each layer gives the opposite: knowledge still at 0.77, skills at 0.76.
2. **Unprotected skills also survive** at the 16% level: 0.93, versus 0.76 under random removal.
3. **The forgetting spreads to knowledge not used for selection.** Capitals are not in the selection questions, yet multiple choice drops to 0.34 and free writing from 97% to 0%.
4. **From 24% onwards, logic breaks first.** Look-up is the most durable: still 0.92 with 40% removed.

**Multiple-choice scores** (0 = chance, 1 = unpruned; random is the mean of 2 runs)

| Removed | Capitals | SciQ without passage | Reading comprehension | Skills | Skills when unprotected | Random: capitals / SciQ | Random: skills |
|---|---|---|---|---|---|---|---|
| 8% | 0.86 | 0.44 | 0.99 | 0.96 | 0.94 | 0.99 / 0.90 | 0.80 |
| **16%** | **0.34** | **0.18** | **0.97** | **0.96** | **0.93** | 0.80 / 0.73 | 0.76 |
| 24% | 0.14 | 0.06 | 0.96 | 0.82 | 0.70 | 0.20 / 0.18 | 0.30 |
| 32% | 0.10 | 0.00 | 0.86 | 0.59 | 0.59 | 0.07 / 0.00 | 0.03 |
| 40% | 0.05 | 0.00 | 0.68 | 0.56 | 0.49 | 0.05 / 0.00 | 0.02 |

At the 16% level, compared with random: skills +0.20 [0.16, 0.23], knowledge −0.51 [−0.59, −0.42]. Reading comprehension uses those same SciQ questions with the passage, so the model still understands the question and can pick the science answer; it just no longer recalls it from memory.

**Free-written answers** (share containing the correct word within 12 tokens, 32 questions per type)

| Removed | Capitals | Ordering | Two-step look-up | Addition and subtraction | Word problems | Counting |
|---|---|---|---|---|---|---|
| Unpruned | 0.97 | 0.94 | 0.91 | 1.00 | 0.72 | 0.66 |
| 8% | 0.16 | 0.84 | 0.91 | 1.00 | 0.47 | 0.72 |
| 16% | 0.00 | 0.69 | 0.97 | 1.00 | 0.44 | 0.59 |
| 24% | 0.00 | 0.22 | 0.97 | 0.97 | 0.25 | 0.38 |

Free writing declines earlier than multiple choice on the ordering and word problem tasks. Loss on new reasoning text rises only from 2.44 to 2.62 at the 16% level (random removal: 3.08 and 3.37), while on knowledge text it rises from 1.95 to 3.31.

**The model does not know that it has forgotten.** At the 16% level, asked for the capital of Spain, it writes "The capital of Spain is: Bar…"; at the 40% level it is "The capital of "Spain" is "Sp"". None of the sample answers says "I don't know".

**Limitations**
- One model, one set of questions for selection. The 16% level was chosen after looking at the test scores at five levels.
- Knowledge is measured only with capitals and SciQ. I have not checked whether light training would make it remember again, so it cannot yet be said that the knowledge has been erased for good.
- Code and tool calling have not been tested. Free writing in this section is only 12 tokens; long reasoning tasks are in section 9.
- The "unprotected" skills are taken from two builds, each protecting one half. The reasoning text used to protect the wording contains a few simple logic and addition and subtraction tasks, so these are not completely hidden.
- The skills use 100 questions per type, unlike section 7 (200 questions).

**To rerun:** `python -m experiments.core.run_forget build` → `python -m experiments.core.run_forget test` → `python -m experiments.core.analyze_forget`. Full tables: `results/core/forget_tables.txt`. Needs about 7 GB of VRAM.

## 9. Replication on OLMo-2 1B and a test of long reasoning

Dated 2026-12-24. Model: OLMo-2-0425-1B-Instruct, same procedure as in section 8. The 16% level was fixed before running. The main build protects only table look-up, addition and subtraction, and CSV, which are the types on which the original model scores 0.8 or higher on the validation questions.

**Conclusion**

1. **The skill-keeping part replicates.** At the 16% level, protected skills are still at 0.91 (random 0.50), unprotected skills still at 0.88 (random 0.56).
2. **The knowledge-trimming part does not replicate.** Knowledge is still at 0.62, only slightly below random (0.73). Capitals alone are exactly equal to random (0.71). On Granite, these two numbers were 0.26 and 0.77.
3. **Whether long reasoning survives depends on the task.** GSM8K on Granite is kept almost intact (0.61 → 0.58). On OLMo-2 it drops from 0.71 to 0.47, still far above random (0.04). Ordering 5 people on Granite drops from 0.55 to 0.31, no better than random.

**OLMo-2 1B, multiple-choice scores** (0 = chance, 1 = unpruned; random is the mean of 2 runs)

| Removed | Removal method | Capitals | SciQ | Reading comprehension | Protected skills | Unprotected skills |
|---|---|---|---|---|---|---|
| 8% | Selected | 0.94 | 0.71 | 0.98 | 0.96 | 0.84 |
| 8% | Random | 0.95 | 0.86 | 0.97 | 0.79 | 0.71 |
| **16%** | **Selected** | **0.71** | **0.54** | **0.97** | **0.91** | **0.88** |
| 16% | Random | 0.71 | 0.75 | 0.97 | 0.50 | 0.56 |
| 24% | Selected | 0.49 | 0.50 | 0.93 | 0.79 | 0.57 |
| 24% | Random | 0.54 | 0.56 | 0.90 | 0.27 | 0.34 |

Gap versus random at the 16% level: protected +0.40 [0.33, 0.47], unprotected +0.33 [0.24, 0.42], knowledge −0.11 [−0.17, −0.05].

**Long reasoning** (free-written solutions of up to 320 tokens, share with the correct final answer)

| Removed | OLMo-2: GSM8K (200 questions) | Granite: GSM8K (100 questions) | Granite: order 5 people (100 questions) |
|---|---|---|---|
| Unpruned | 0.71 | 0.61 | 0.55 |
| 8% | 0.62 | 0.62 | 0.54 |
| **16%** | **0.47** | **0.58** | **0.31** |
| 24% | 0.32 | 0.42 | 0.02 |
| 16%, random | 0.03 and 0.06 | 0.26 and 0.31 | 0.29 and 0.23 |

At the 16% level compared with unpruned: Granite's GSM8K −0.03 [−0.14, 0.08], OLMo-2's −0.23 [−0.30, −0.16]; ordering 5 people −0.24 [−0.36, −0.12].

**Why do the two models differ?** Not yet known. They differ in size, architecture, training data and number of protected skills, so the difference cannot be attributed to model size alone. To isolate the size factor, several sizes within the same family would have to be compared.

**Limitations**
- OLMo-2 1B can barely do multiple-choice logic, so the conclusion that "logic breaks first" has not been re-tested.
- The unprotected skills (two-step look-up, state tracking, counting) have baseline scores of only 0.53–0.67, so the normalised scores are noisier.
- GSM8K may have appeared in the training data of both models.
- Code has not been tested.

**To rerun:** `python -m experiments.core.run_repeat olmo2` → `python -m experiments.core.run_repeat granite` → `python -m experiments.core.analyze_repeat`. Full tables: `results/core/repeat_tables.txt`. `data/gsm8k_test.json` is the public GSM8K test set (openai/gsm8k).

## 10. A new measure: the Reasoning Core Index (RCI)

Date: 2026-12-25. Models: Granite 3.1 2B instruct (dense) and OLMoE-1B-7B-0125-Instruct (MoE). Criteria and every revision: [PREREG_RCI.md](prereg/PREREG_RCI.md). Proofs: [THEORY.md](THEORY.md).

**What RCI measures.** Hide one skill cluster, choose a neuron set K using the other skills, then ask two questions on the hidden cluster:
- *Sufficient:* with only K active, does the model still answer correctly?
- *Necessary:* with K removed from the original model, does the model answer incorrectly?

Both are computed per question, with the guessing part subtracted, and then the score of a random set with the same number of neurons in each layer is subtracted. RCI is the score of the **worst** skill: if even one skill does not use K, RCI is not positive.

The claim "there is a reasoning core" requires all three conditions:
1. *Shared:* every hidden skill beats random.
2. *Selective:* keeping K preserves each skill better than it preserves knowledge.
3. *No harm to knowledge:* removing K does not lose more knowledge than removing a random set.

> **Update 2026-12-26 (section 11 of the report):** an audit showed that these three conditions are not sufficient. A union of six separate neuron groups, with nothing shared, is still accepted as "having a core". Condition 3 is also easier to pass when there are fewer knowledge questions. So "shared" in this section only means "this set carries every skill".

**κ** is a new score for choosing K: an estimate of the KL increase when a neuron is removed, recomputed after each pruning round of 12%.

**Conclusions**

1. **There is a shared neuron set, but it has not been proven to be a reasoning core.** When half the neurons are kept, the set chosen by κ makes every hidden skill cluster beat random on both models: RCI +0.27 [0.20, 0.32] and +0.48 [0.27, 0.57]. But κ does not pass condition 3 on either model.
2. **OLMoE shows clearly why this is not yet a reasoning core.** Removing the 25% most important neurons loses almost all of both skills and knowledge (0.05 left). Removing a random 25% leaves knowledge at 0.91. So this set is the part that everything needs.
3. **There is a one-way separation.** On OLMoE, keeping only the κ set (50%) leaves hidden skills at 0.69–0.96, while knowledge is at 0.37, no better than a random set (0.42). This set is sufficient for most skills, not sufficient for knowledge.
4. **RCI works correctly on small networks with a known answer**, but the "specific to reasoning" part only just reaches the threshold.
5. **κ predicts harm very well but finds the core less well than energy** on both models. On OLMoE, the first selection gave equal results; five repeated selections showed κ losing by 0.11 [0.01, 0.22].
6. **The OLMoE conclusions replicate when the set is chosen with different questions**, 5/5 times. Two selections overlap in 96% of neurons, while random overlap is 58%.
7. **No part specific to reasoning was found.** The part found only in the skill set mainly handles numbers: when the answer is changed from a number to a word, most of the harm disappears, except on addition and subtraction. The claim should stop at "there is a shared substrate".

### Step 1: small networks with a known answer

Number of times RCI declared "there is a core", on 10 networks of each type (seeds 20–29):

| Network | Correct answer | Given the planted set | Set found by κ |
|---|---|---|---|
| Has a core shared by the skills | yes | 10 | 10 |
| Each skill has its own computation | no | 0 | 0 |
| Same computation, but each skill has its own copy | no | 0 | 0 |
| The shared part also serves knowledge | no | 0 | 1 |

The previous run (seeds 10–19) gave 2/10 false alarms on the last row, so condition 2 was added and scored again on new seeds. Condition 2 alone only rejects 3/10 networks of this type; the rest are blocked by condition 3.

### Step 2a: does the score predict harm correctly? (Granite)

Rank correlation between the predicted score and the actual KL increase on new questions, 160 groups of 256 neurons:

| Removed beforehand | κ (signed) | Old score (section 7 of the report) | Energy | κ computed once on the original model |
|---|---|---|---|---|
| 0% | **0.93** | 0.79 | 0.78 | 0.93 |
| 30% | **0.86** | 0.19 | 0.13 | 0.28 |
| 50% | **0.90** | −0.02 | 0.05 | 0.12 |

After pruning, a score computed once on the original model is almost useless; it has to be recomputed. However, adding up signed scores to remove neurons in bulk wrecks the model (KL from 0 to 85 after one round). The version of κ used from step 2b on takes the absolute value per question to avoid this (THEORY.md, proposition 7). This version was chosen on the skills that were not hidden, before the test.

### Steps 2b and 3: RCI on the two models

"All three" = passes all three conditions. `facts` is the control: K is chosen using knowledge questions only.

| Model | Keep | How K is chosen | RCI [95%] | 1. Shared | 2. Selective | 3. No harm to knowledge | All three |
|---|---|---|---|---|---|---|---|
| Granite | 50% | **κ** | +0.27 [0.20, 0.32] | yes | yes | no | no |
| | | Old score | +0.38 [0.15, 0.44] | yes | yes | yes | yes |
| | | Energy | +0.40 [0.35, 0.46] | yes | yes | yes | yes |
| | | `facts` | +0.13 [0.06, 0.19] | yes | no | yes | no |
| | 25% | **κ** | −0.15 [−0.27, −0.01] | no | no | no | no |
| | | Old score | −0.14 [−0.27, −0.01] | no | no | no | no |
| | | Energy | +0.19 [0.09, 0.26] | yes | yes | no | no |
| | | `facts` | +0.03 [−0.02, 0.08] | no | no | no | no |
| OLMoE | 50% | **κ** | +0.48 [0.27, 0.57] | yes | yes | no | no |
| | | Old score | +0.30 [0.10, 0.43] | yes | yes | no | no |
| | | Energy | +0.48 [0.33, 0.62] | yes | no | no | no |
| | | `facts` | +0.19 [0.06, 0.31] | yes | no | no | no |
| | 25% | **κ** | +0.16 [0.04, 0.25] | yes | yes | no | no |
| | | Old score | +0.01 [−0.10, 0.10] | no | no | no | no |
| | | Energy | +0.29 [0.16, 0.38] | yes | no | no | no |
| | | `facts` | −0.08 [−0.18, −0.02] | no | no | no | no |

**The two "yes" entries in the last column are not reliable.** On Granite, removing a random half of the neurons also wipes out knowledge, so condition 3 can no longer distinguish anything; κ fails only because of a gap of about 0.02. On OLMoE, where random removal still leaves part of the knowledge, no selection method passes.

The side variant `lam25` (κ with an additional penalty for the knowledge score) is clearly worse than κ at 50% on both models: −0.29 and +0.09.

**κ against the other methods**, difference in RCI on the same questions, first selection (OLMoE: see also the 5 repeated selections below):

| Model, keep | κ − energy | κ − old score | κ − `facts` |
|---|---|---|---|
| Granite, 50% | −0.14 [−0.22, −0.06] | −0.11 [−0.17, 0.12] | +0.13 [0.05, 0.23] |
| Granite, 25% | −0.34 [−0.48, −0.16] | 0.00 [−0.14, 0.15] | −0.18 [−0.31, −0.03] |
| OLMoE, 50% | 0.00 [−0.27, 0.15] | +0.18 [−0.02, 0.33] | +0.29 [0.04, 0.43] |
| OLMoE, 25% | −0.13 [−0.28, 0.02] | +0.15 [0.00, 0.29] | +0.24 [0.12, 0.37] |

### Each task type with only K, keeping 50%

0 = chance, 1 = same as the original model. Each task type was hidden when K was chosen.

| Granite | Order | Rules | Elimination | Table look-up | Two-step look-up | Add/subtract | CSV | Word problems | Counting | Most | Boxes | Moving objects |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| κ | 0.65 | 0.05 | 0.54 | 0.99 | 1.00 | 0.08 | 0.04 | −0.01 | 0.68 | 0.68 | 1.00 | 0.94 |
| Energy | 0.97 | 0.72 | 0.85 | 1.00 | 1.00 | **0.08** | 0.31 | **0.08** | 0.66 | 0.80 | 1.00 | 0.99 |

| OLMoE | Elimination | Table look-up | Add/subtract | Boxes |
|---|---|---|---|---|
| κ | 0.72 | 0.96 | 0.69 | 0.83 |
| Energy | 0.93 | 0.97 | 0.93 | 0.51 |

On Granite, **addition/subtraction and word problems are not in the shared set**; the RCI of the calculation cluster is still positive thanks to the counting and comparison tasks. On OLMoE, addition/subtraction survives, so this is not a general rule.

### Choosing the set again 5 times on OLMoE

Each time uses different calibration questions and 3 random sets of its own; the test questions are unchanged. The criteria were written down before running. The 95% confidence intervals are computed over the 5 selections; the first selection is not included.

| Keep | How K is chosen | RCI per selection | Mean RCI | 1. Shared | 2. Selective | 3. No harm to knowledge |
|---|---|---|---|---|---|---|
| 50% | **κ** | 0.43 / 0.45 / 0.50 / 0.38 / 0.41 | **+0.43 [0.38, 0.49]** | 5/5 | 5/5 | 0/5 |
| | Energy | 0.67 / 0.59 / 0.54 / 0.42 / 0.51 | +0.55 [0.43, 0.66] | 5/5 | 0/5 | 0/5 |
| | `facts` | 0.10 / 0.18 / 0.19 / 0.18 / 0.02 | +0.13 [0.04, 0.22] | 4/5 | 0/5 | 0/5 |
| 25% | **κ** | 0.19 / 0.18 / 0.18 / −0.01 / 0.09 | +0.13 [0.02, 0.23] | 4/5 | 4/5 | 0/5 |
| | Energy | 0.23 / 0.28 / 0.25 / 0.29 / 0.26 | +0.26 [0.24, 0.29] | 5/5 | 0/5 | 0/5 |
| | `facts` | −0.08 / −0.02 / −0.12 / −0.03 / −0.05 | −0.06 [−0.11, −0.01] | 0/5 | 0/5 | 0/5 |

| Criterion written beforehand (κ) | Result |
|---|---|
| The shared part replicates | **Passed** |
| There is a reasoning core under the full definition | **Failed**, 0/5 |
| Knowledge also needs this set | **Passed**, 5/5 at both sizes. Removing 25% by κ: knowledge at 0.05; random removal: 0.92 |
| One-way separation at 50% | **Passed**. Knowledge with K minus random: −0.06 [−0.07, −0.04] |
| κ against energy | κ is **worse**: −0.11 [−0.22, −0.01] at 50%, −0.14 [−0.26, −0.01] at 25% |

**With only K, keeping 50%** (mean of 5 selections, random set in parentheses):

| How K is chosen | Elimination | Table look-up | Add/subtract | Boxes | Knowledge |
|---|---|---|---|---|---|
| κ | 0.73 (0.20) | 0.96 (0.42) | 0.68 (0.08) | 0.78 (0.23) | **0.38 (0.44)** |
| Energy | 0.97 (0.02) | 0.97 (0.15) | 0.94 (0.06) | 0.59 (0.07) | 0.62 (0.46) |
| `facts` | 0.50 (−0.02) | 0.61 (0.16) | 0.17 (0.04) | 0.83 (0.07) | 0.66 (0.41) |

At 25%, κ's separation remains only on elimination and table look-up; addition/subtraction (0.16) and boxes (0.26) are no longer clearly better than knowledge (0.19).

**Is it the same set?** Fraction of overlapping neurons, with the random overlap for the same count in each layer in parentheses:

| Comparison | Keep 50% | Keep 25% |
|---|---|---|
| κ, two selections with different questions | 0.96 (0.58) | 0.92 (0.31) |
| κ, hiding two different skill clusters | 0.87 (0.58) | 0.80 (0.31) |
| κ and energy | 0.79 (0.51) | 0.70 (0.26) |
| κ and `facts` | 0.60 (0.50) | 0.43 (0.25) |

The skill set and the knowledge set overlap only slightly more than random, yet removing either one damages both skills and knowledge. So the "necessary" test on the whole set K cannot tell the two kinds apart. To tell them apart, one has to remove only the part that is in one set and not in the other; see the next subsection.

### Removing only the non-overlapping parts (OLMoE)

Let K be the set chosen with skills and F the set chosen with SciQ knowledge questions. Here F is rebuilt with κ so that the two sets differ only in the questions; they then overlap by 69%. Remove only K\F, F\K, or a part of K∩F of the same size (each part is 15.6% of the neurons), mean of 5 selections.

**Harm** (0 = no effect, 1 = down to chance):

| Removed | Elimination | Table look-up | Add/subtract | Boxes | Capitals | SciQ |
|---|---|---|---|---|---|---|
| K\F (only in the skill set) | 0.26 | **0.43** | **0.83** | 0.14 | 0.03 | 0.03 |
| Random, matched to K\F layer by layer | 0.21 | 0.12 | 0.12 | 0.31 | 0.05 (both) | |
| F\K (only in the knowledge set) | 0.17 | 0.02 | 0.00 | 0.20 | 0.00 | **0.52** |
| A part of K∩F | 0.81 | 0.57 | 0.41 | 0.92 | 0.04 | 0.22 |

**By the criterion written beforehand: the double dissociation failed.** Table look-up (+0.41 [0.27, 0.55]) and addition/subtraction (+0.83 [0.69, 0.97]) are harmed much more by K\F than by F\K, and knowledge the other way round (+0.23 [0.21, 0.24]). But elimination (+0.09 [−0.01, 0.20]) and boxes (−0.06 [−0.16, 0.04]) show no clear difference. The pair chosen by energy also fails, because of boxes.

**The K\F part mainly handles numbers, not reasoning.** Table look-up and addition/subtraction are the only two types answered with numbers. So I kept the questions the same and only switched the answers between numbers and words. Harm when removing K\F (random in parentheses):

| Task type | As numbers | As words | Numbers minus words |
|---|---|---|---|
| Table look-up | 0.43 (0.11) | 0.19 (0.09) | +0.24 [0.11, 0.37] |
| Elimination | 0.75 (0.53) | 0.26 (0.39) | +0.49 [0.39, 0.58] |
| Boxes | 0.79 (0.36) | 0.14 (0.25) | +0.65 [0.54, 0.76] |
| Add/subtract | 0.83 (0.17) | 1.00 (0.55) | −0.17 [−0.29, −0.06] |

For the same reasoning step, changing people's names into numbers leads to heavy harm; leaving them as words gives no more harm than random. Only addition/subtraction written in words still breaks, so this part is related to numbers in general and not just to digit characters.

**The F\K part is only the part that memorises SciQ.** Removing it loses half of SciQ but does not affect capitals (0.00). It does not stand for "knowledge" in general.

**The shared part K∩F is what the skills rely on most:** for the same number of neurons, elimination and boxes break badly only when this part is removed.

**Limitations**
- The number/word swap was thought of after seeing the results of removing the separate parts, so it is exploratory. The original OLMoE gets only 0.51 on the boxes task with numbers (chance: 0.25), so that row is less certain. Not done on Granite.
- For K∩F, only removing a part has been tried, not removing all of it.
- Granite has only one selection of K so far. OLMoE has six, but all the question sets are generated from the same templates, and so are the test questions. The set is stable when the questions change, but not necessarily stable when the task type changes.
- The original OLMoE can do only 4 of the 12 task types (0.8 or higher), so each cluster has exactly one type left. This test is weaker than on Granite.
- The "necessary" condition is nearly saturated at 50% on both models: removing any set damages the skills. There, RCI mainly measures "sufficient".
- Condition 3 rules out any set that knowledge also needs. If reasoning and knowledge share a substrate, RCI will say "there is no separate core", even if that substrate is sufficient for reasoning.
- "Knowledge" here is only capitals and SciQ without the supporting passage. "Skills" are short multiple-choice questions, not long reasoning or code.
- κ was revised once and condition 2 was added during the work, both before there were any test scores. The `facts` control, the per-task-type table and the paired comparisons were added after seeing the results, so they are exploratory analyses.
- Step 2a was not run on OLMoE. The router was left to run freely; holding the selected experts fixed has not been tried.

**To rerun:** `python -m experiments.rci.run_rci_toy` → `python -m experiments.rci.run_rci granite valid|build|facts|test` → `python -m experiments.rci.run_rci olmoe build|facts|test` → `python -m experiments.rci.analyze_rci toy|granite|olmoe` and `python -m experiments.rci.compare_rci granite|olmoe`. Repeated selections: `python -m experiments.rci.run_rci_repeat olmoe build,test 1901 2901 3901 4901 5901` (about 2 hours 40 minutes) → `python -m experiments.rci.analyze_rci_repeat olmoe`. Removing the separate parts: `python -m experiments.rci.run_rci_split olmoe` (about 1 hour 15 minutes) → `python -m experiments.rci.analyze_rci_split olmoe`; number/word swap: `python -m experiments.rci.run_rci_digits olmoe run`, then `table`. Full tables: `results/rci/*_tables.txt`, `results/rci/*_compare.txt`, `results/rci/repeat/olmoe_tables.txt`, `results/rci/split/olmoe_tables.txt`, `results/rci/split/olmoe_digits.txt`. About 14 GB of VRAM is needed.

### A core planted by gradient (small networks)

All networks are fully connected and learn the same data; they differ only in where the gradient goes. P is a group of 64/256 neurons. 10 networks of each type (seeds 30–39), every network answers correctly nearly 100% of the time. Criteria written before running.

| Network | P learns from | The rest learns from | "Has a core" when given the true P | "Has a core" with the set κ finds itself | How much of P κ finds (random: 0.25) | Removing P: skills / knowledge lost |
|---|---|---|---|---|---|---|
| `routed` | reasoning only | knowledge only | **10/10** | **10/10** | **0.95** | 1.00 / 0.00 |
| `split` | a separate group for each skill | knowledge only | 0/10 | 0/10 | – | – |
| `all` | everything | does not learn | 0/10 | 0/10 | 0.96 | 1.01 / 0.97 |
| `open` | reasoning only, knowledge may read P | knowledge only | 10/10 | 10/10 | 0.95 | 1.01 / 0.00 |
| `leaky` | reasoning only | everything | 0/10 | 10/10 | 0.26 | 0.05 / 0.00 |
| `plain` | everything | everything | 0/10 | 10/10 | 0.25 | 0.05 / 0.00 |

1. **All criteria written beforehand passed.** RCI recognises the planted group, and both κ and energy recover about 95% of that group on their own.
2. **Letting only P learn reasoning is not enough.** If the rest also learns reasoning (`leaky`), P does not become a core: removing P loses almost nothing.
3. **The answer "there is a core" does not say whether the core is cleanly separated.** The normally trained network is also declared to "have a core" 10/10, on a set different from P. There, with only K, knowledge is still 0.57 (`routed`: 0.13), and RCI is +0.27 (`routed`: +0.64). This network has no known answer, so it is not yet known whether this is a core that formed by itself or a false alarm. Therefore the knowledge that remains with only K must be reported alongside.

**Limitations:** a network with one hidden layer, knowledge is 60 memorised items, the reasoning question is XOR. Not yet tried on a transformer.

**To rerun:** `python -m experiments.rci.run_rci_route TYPE 30 31 … 39` for each type, then `python -m experiments.rci.run_rci_route show`. Tables: `results/rci/route_tables.txt`.

## 11. Small transformers: planted core, no core, and ordinary training (trial run only)

Date: 2026-12-25. Trial run with seeds 0–1 on 2026-12-26; **not yet officially scored** (seeds 10–19). Criteria written beforehand: [PREREG_TCORE.md](prereg/PREREG_TCORE.md).

**Question.** RCI recognises a core planted by gradient on a network with one hidden layer. Is that still true in a transformer, where attention also learns? If it is, which type does an ordinarily trained transformer resemble?

**The data** are randomly generated. Four of the six skills have depth: training uses 1–2 steps, and the test adds 3–4 steps with the same prompt length. Part of the knowledge uses the same format as the edge-following task, so four cells can be compared: facts given in the prompt or memorised, one step or two steps. A set that is found is only called a "reasoning core" if two-step questions need it more than one-step questions, and more than knowledge recall questions. `tests/test_shortcuts.py` checks that the known shortcuts all score no more than 0.40 (chance: 0.25).

All types have the same architecture (4 layers, 4096 MLP neurons) and the same data (6 skills, 312 memorised facts); they differ only in where the gradient into the MLP neurons goes:

| Type | Group P (25% of each layer) learns from | The rest learns from |
|---|---|---|
| `routed` | skills only | knowledge only |
| `shared` | everything | does not learn |
| `split` | a separate group for each skill | knowledge only |
| `plain` | everything | everything |

**Trial-run results (seeds 0–1, 2026-12-26, not used for conclusions).** All eight models learned, with every task at 0.975 or higher. Number of times accepted as "having a core", over two seeds, keeping 25%:

| Type | Given the planted set | Found by κ | Found by energy |
|---|---|---|---|
| `routed` (must have) | 2/2 | 0/2 | 1/2 |
| `split` (must not) | 0/2 | 0/2 | 1/2 |
| `shared` (must not) | 0/2 | 0/2 | 0/2 |
| `plain` (unknown) | 0/2 (first 25% of each layer, only as a control) | 0/2 | 0/2 |

- **The index discriminates correctly when it is handed the neuron set.** `routed` has RCI +0.56 and +0.60; `split` is negative; `shared` fails conditions 2 and 3.
- **κ misses the core in `routed`.** Its set contains 92% of the core, but about 80 of the 1024 neurons it chooses are knowledge neurons. Removing this set loses 0.48 and 0.33 of knowledge, compared with about 0.10 for random removal.
- **Energy gives a false alarm on `split`:** 1/2 when keeping 25% (RCI only +0.09), 2/2 when keeping 50%. When keeping 50%, the set found contains 59–99% of the hidden skill's own separate group. It is a union of the separate groups, not a shared part, and the three current conditions cannot tell these two cases apart.
- Therefore **the result for `plain` cannot be read yet**.
- **κ is wrong because of the keep size, not because of the ranking** (measured separately, selecting while hiding each skill in turn, two seeds). The 25% size is exactly the size of P, so κ has to take even neurons that do almost nothing, and at that point it picks in knowledge neurons as well. Keeping 20%, 99% of the chosen neurons lie inside P. The knowledge lost when removing this set falls from 0.32–0.39 (keep 25%) to 0.06–0.09 (keep 15%), compared with about 0.05 for random removal. Penalising neurons that knowledge needs does not fix it: on `routed`, the mildest penalty already dropped `arith`, when hidden, from 0.87 to 0.01.

**Do the skills share neurons?** (`python -m experiments.tiny.run_tcore overlap`, exploratory analysis, added after seeing the results above.) Rank neurons for one skill, remove from the top just enough to lose half of that skill, then see how much another part loses relative to that skill itself (1 = same neurons, 0 = not; the random set has been subtracted). The table uses the energy ranking, pooling the two seeds:

| Type | Same skill, different symbols | Other skill, mean | Number of usable cells |
|---|---|---|---|
| `split` | 0.97 | 0.03 | 14/20 |
| `routed` | 0.96 | 0.15 | 13/20 |
| `shared` | 0.97 | 0.20 | 18/20 |
| `plain` | 0.99 | 0.21 | 20/20 |

- The test answers correctly at both ends: the same skill with different symbols is near 1, and `split` is near 0. Ranking by κ cannot be used here: it gives 0.36 on `split`.
- **`routed` is not yet an example of "having a shared core".** Breaking `order`, `arith` or `count` only requires removing 8–73 neurons, and the other skills lose no more than 0.06 on average. Routing the gradient forces the skills to be learned in the same region, not to use the same neurons. So the three RCI conditions passing on `routed` only shows that the skills are separated from knowledge.
- **Narrowing P does not create a shared core** (P = 5% and 2.5%, seed 0). The models still learn, but other skills are only damaged along with it by 0.10 and 0.15. The look-up tasks move to attention: at P = 2.5%, freezing the entire MLP loses only 0.01 of `track`. RCI still reports all three conditions passed on these two models (+0.10 and +0.04).
- On `plain`, `track` is the only place with a clear sign of sharing (0.35–0.78 with other skills). But 148–297 neurons have to be removed, and `split` has no usable `track` cell to compare against.
- Depths 3–4, never trained on: 0.09–0.38 (chance: 0.25), except that `track` of `plain` reaches 0.42 at depth 3.

**Two task suites to check the ruler** (`--suite same|diff --lookup 0.2`, `routed`, seeds 0–1). Six tasks find two digits in six ways and then apply a random operation table. "Same operation" uses one shared table, "different operations" one table per task. The questions in the two suites are identical. All four models learned (every task at 0.985 or higher). Each cell gives seed 0 / seed 1:

| | Same operation | Different operations | Distinguished? |
|---|---|---|---|
| RCI of P | +0.99 / +0.99, all 3 conditions | +0.92 / +0.93, all 3 conditions | **no** |
| RCI, found by κ or energy, keep 25% | accepted as "has a core", 4/4 | accepted as "has a core", 4/4 | **no** |
| Break one task, another task breaks too | 0.65 (only 4/10 cells usable) / no usable cell | 0.40 / 0.31 | does not reach the threshold written beforehand |
| Teach a new task, old operation (chance 0.10) | 1.00 / 0.99 | 0.01 / 0.02 | **yes** |

- **RCI accepts six separate tables as one shared core.** In "different operations", the only thing that can be shared is the step of looking up the digits.
- **The overlap test failed the criterion written beforehand** (required: 0.5 or more with at least 5/10 cells in "same operation", and no more than 0.25 in "different operations"). In "same operation", more than 10% of the neurons have to be removed to break half of one task, which exceeds the set-size limit of the test.
- **Without "look up only one number" questions, the two suites are very hard to learn.** The first time, "different operations" did not learn after 20,000 steps; adding questions that give the two operands directly (`--direct`) also failed, even in "same operation". With the added questions that look up only one number, learning was complete after 4,000–9,000 steps.

**Audit of the RCI design** (`python -m experiments.tiny.check_rci`, seeds 0–1, reading rules written beforehand in the PREREG). Each test is a situation where the correct answer is known in advance:

| Test | Result | RCI |
|---|---|---|
| A. Union of the six **separate** groups in `split` | accepted as "has a core", all three conditions, 2/2 seeds (RCI +0.46 and +0.37) | **wrong** |
| B. Fewer knowledge questions | `plain_0`, the same set: condition 3 passes 67% of the time with 20 questions, 14% with 80 questions, 0% with 312 questions | **wrong** |
| C. How neurons are switched off: mean / set to 0 / value from another prompt | P of `routed_0`: RCI 0.56 / 0.22 / 0.87; with the third way, `routed` fails condition 3 on both seeds | **wrong** |
| D. Gradually replace 0, 10, 25, 50, 100% of P with random neurons | RCI decreases steadily: 0.56 → 0.36 → 0.18 → 0.01 → −0.11 and 0.60 → 0.52 → 0.34 → 0.05 → −0.05 | correct |

- **Definition error (A).** RCI asks whether the whole set is *sufficient* and *necessary* for each skill. A set containing every skill's private circuit also passes. Hiding one skill when choosing the set blocks this only partly, because that skill was still present when the model was trained.
- **Statistical error (B).** Condition 3 treats "no harm seen yet" as "no harm": it is easy to pass with few questions, and with many questions even a small gap fails.
- **Measurement error (C).** The size of RCI depends on how neurons are switched off, so it cannot be compared across studies. Still, in this test no way of switching off caused `shared` or `plain` to be wrongly accepted.
- RCI can still be used for a narrower question: *does a given neuron set carry the skills, and is it separate from knowledge*. It cannot answer "do the skills share one core". The results of section 10 of the report should be read the same way.

**An alternative direction: teach a completely new task** (`python -m experiments.tiny.check_rci E`). Lock all MLP weights and teach only attention a seventh task, using 40 of the 100 operand pairs, then test on the 60 pairs not taught. Mean over three ways of choosing the pairs, seed 0 / seed 1:

| The new task uses | Same operation | Different operations |
|---|---|---|
| the old operation | 1.00 / 0.99 | 0.01 / 0.02 |
| a foreign operation | 0.00 / 0.03 | 0.01 / 0.00 |
| the old operation, P removed | 0.00 / 0.00 | 0.00 / 0.01 |
| the old operation, a random set of the same size removed | 1.00 / 1.00 | 0.02 / 0.02 |

- In the "old operation" row, I had only tried the table of `mix`. From that, an earlier version of this report concluded that this test separates the two suites. **That conclusion is wrong**, see just below.
- Teaching all 100 pairs makes the test useless, because attention can memorise even a foreign table by itself.

**Rerun with criteria written beforehand, seeds 2 and 3: the test failed** (`python -m experiments.tiny.check_rci F`, 10 models, full tables in [PREREG_TCORE.md](prereg/PREREG_TCORE.md)). This time every table of each suite was tried:

| | Required | Seed 2 / seed 3 | |
|---|---|---|---|
| Same operation: old table | ≥ 0.80 | 1.00 / 1.00 | passed |
| Same operation: foreign table | ≤ 0.20 | 0.05 / 0.00 | passed |
| Different operations: the highest of the six tables | ≤ 0.20 | 0.98 / 0.98 | **failed** |
| Half shared, half private: shared table minus the highest private table | ≥ 0.50 | +0.20 / −0.44 | **failed** |
| Same operation: K removed / random removed | ≤ 0.20 / ≥ 0.80 | 0.00 / 1.00 and 0.00 / 0.99 | passed |

- The new task can borrow even one task's private table (`pick`). Trying all six tables again on seeds 0 and 1 gave the same: seed 0 borrowed one table, seed 1 borrowed four. The test tells whether that operation already exists in the MLP, not whether the old tasks share it.
- By the criteria, when a negative control fails, the result of the normally trained model is not read. The question "does a transformer create a shared operation by itself" still has no answer.
- RCI again called "different operations" a core on both seeds (0.93 / 0.92, all three conditions).

**The test "edit one task, see whether the others follow"** (`python -m experiments.tiny.check_rci G`). Lock everything except the MLP, teach one task to answer according to a foreign table, then ask the other tasks. The score of a pair is the smaller of the two edit directions; 0.50 or more counts as shared. Criteria written beforehand, 10 models at seeds 4 and 5:

| Check of the test | Required | Seed 4 / seed 5 | |
|---|---|---|---|
| Certainly shared: edit `pick`, ask the new task that borrowed the `pick` table | ≥ 0.80 | 0.87 / 0.94 | passed |
| Edit another task, ask the new task | ≤ 0.20 | 0.04 / 0.02 | passed |
| One table per task: highest pair | ≤ 0.20 | 0.07 / 0.02 | passed |
| Agrees with an independent check (keeping only one task's neuron group) | ≥ 90% | 100% / 98% | passed |

- **The test passed.** It can separate "shared" from "merely located in the same region", which RCI cannot do.
- **The normally trained models: this test gives the result "partly shared".** *Section 13 of the report gives a different result on these very models: all six tasks are shared.* At seeds 4 and 5 no conclusion could be drawn because one control was missing (the new task could not borrow the `pick` table at seed 5). After fixing the control, 4 models were run again at seeds 6 and 7, with criteria written beforehand:

| Check | Required | Seed 6 / seed 7 | |
|---|---|---|---|
| One table per task: edit the task that lent the table, ask the new task | ≥ 0.80 | 0.98 / 0.99 | passed |
| One table per task: edit another task, ask the new task | ≤ 0.20 | 0.02 / 0.07 | passed |
| One table per task: highest pair | ≤ 0.20 | 0.07 / 0.02 | passed |
| Six tasks sharing a table: largest group | – | `look`, `back`, `both` / same as seed 6 | "several copies" |
| The largest group is `look`, `back`, `mix`, `both` as at seeds 4, 5 | both seeds | no | **failed** |

- `look`, `back`, `both` are shared at all four seeds (0.91 or higher). `mix` varies: 0.82 or higher at seeds 4 and 5, but 0.38–0.48 at seeds 6 and 7. `pick` always stays outside.
- When only three tasks share a table (seeds 4 and 5), `look` and `mix` are shared (0.69 / 0.52), while pairs with different tables are no more than 0.11.
- Giving each task a separate neuron group (`split`) does not guarantee that they stay apart: when they use the same table, the groups still join into two shared clusters. In the old `split`, with six different task types, the groups are almost truly separate.
- Limitations: a low score does not prove separateness; the "operation" is a memorised table; the test does not answer the question of separation from knowledge.

**Running** (GPU, one model at a time):

```bash
python -m pytest -q tests/test_tcore.py tests/test_shortcuts.py tests/test_calc.py tests/test_check_rci.py   # checks on CPU, tiny models, about 1–2 minutes
python -m experiments.tiny.run_tcore all routed,shared,split,plain 0 1                   # trial run, not used for conclusions
python -m experiments.tiny.run_tcore overlap routed,shared,split,plain 0 1               # do the skills share neurons
python -m experiments.tiny.run_tcore all routed 0 --suite same --lookup 0.2                # "same operation" suite; change same to diff for "different operations"
python -m experiments.tiny.check_rci A                                                   # audit of RCI, parts A to D
python -m experiments.tiny.check_rci E --models routed-same-l0.2_0                      # teach a new task, table of mix only
python -m experiments.tiny.check_rci F --models routed-same-l0.2_2                      # teach a new task, all tables
python -m experiments.tiny.check_rci G --models plain-same-l0.2_4                       # edit one task, see whether the others follow
python -m experiments.tiny.check_rci F --sizes --models routed-same-l0.2_2              # how many neurons the reusable operation takes; criteria in PREREG_TCORE.md, not yet run
python -m experiments.tiny.run_tcore show --first 0
python -m experiments.tiny.run_tcore all routed,shared,split,plain 10 11 12 13 14 15 16 17 18 19
python -m experiments.tiny.run_tcore show                                                # tables: results/tcore/tables.txt
```

Models are saved in `models/tcore/`, results in `results/tcore/`. Existing models or results are not run again, so a run can be stopped midway and resumed. On an RTX 5060 Ti, each model takes 14–29 minutes of training and 3–4 minutes of measurement; the 40 models of the official run are estimated at about 15 hours.

## 12. Draft "edit one task" on Granite: not usable yet

Date: 2026-12-27. Model: Granite 3.1 dense 2B instruct. This is an exploratory draft, with no criteria written beforehand. Number tables and revisions: end of [PREREG_TCORE.md](prereg/PREREG_TCORE.md).

Teach a foreign answer table for one operation in one phrasing, changing only the MLP, then see whether the other phrasings follow.

- **The other phrasings do follow, but that does not prove anything yet.** After editing "3 + 4", "three plus four", word problems and code follow the foreign table at 0.88–1.00.
- **The edit spreads to every operation that is not anchored.** With multiplication anchored, subtraction follows up to 0.93. With subtraction anchored, multiplication follows at 0.89–0.97. With nothing anchored, even the capital-city questions break.
- **One small thing can be read:** anchoring an operation in one phrasing, it hardly follows the foreign table in the other phrasings (≤ 0.14). Granite recognises an operation independently of how it is phrased. This does not yet tell whether the operation is *carried out* in the same place.

**To rerun:** `python -m experiments.real.edit_granite edit --name pilot1` (about 7 minutes), then `python -m experiments.real.edit_granite edit --kept sub --only add.sym add.words mul.sym mul.words --name pilot2_kept_sub`, and `python -m experiments.real.edit_granite edit --only add.sym mul.sym --zib add --name pilot1_zib_add` (similarly with `mul`). Results: `results/edit_granite/`.

## 13. Draft "signal swap" on the small models: all six tasks share one operation

Date: 2026-12-27. This is an exploratory draft, with no criteria written beforehand; the way neurons are selected was tuned on part of these very models. Details: end of [PREREG_TCORE.md](prereg/PREREG_TCORE.md).

No weights are modified. For each task, take the 10% of MLP neurons that take the largest part in *combining the two numbers* at the last token, then ask two things for each pair of tasks:

- **Follows:** replace the signal of those neurons with the signal from a prompt of the other task, asking about a different pair of numbers. Does the target task answer according to the borrowed pair of numbers? (1 = same as when borrowing from itself)
- **Same code:** are those neurons active on the *same pairs of numbers* in the two tasks? (correlation, 1 = identical)

Both must be high to count as shared: two tasks with different tables can still reuse the same neurons with two different codes.

| Task pairs | Number of pairs | Same code | Follows |
|---|---|---|---|
| *Known in advance to be shared:* a new task that borrows a table while the MLP is locked, with the lending task | 4 | 0.92–0.98 | 0.90–0.98 |
| *Known in advance to be shared:* `split`, same cluster | 18 | 0.91–0.99 | 0.82–1.00 |
| *Known in advance to be separate, despite the same table:* `split`, different clusters | 27 | 0.06–0.27 | 0.11–0.34 |
| *Cannot be shared:* ordinary training, different tables | 84 | −0.01–0.48 | 0.04–0.22 |
| Ordinary training, three tasks with the same table | 6 | 0.84–0.97 | 0.96–1.00 |
| **Ordinary training, six tasks with the same table (seeds 4–7)** | 60 | **0.77–1.00** | **0.85–1.00** |

- **All six tasks share the operation at all four seeds**, including `pick` and `place`, which section 11 of the report placed outside. `pick` is the least similar (0.77–0.93).
- **Why section 11 of the report came out differently.** *Checked in section 14 of the report: it is indeed the bypass.* The most plausible explanation is that the edit takes a bypass: 300 training steps can change the answer of one task without touching the shared operation. Section 12 of the report shows something similar on Granite.
- **Limitations.** "Same code" is a correlation, not causation. The "operation" is still a memorised table. Whether this shared part is separate from knowledge: see section 14 of the report.

**To rerun** (about 4 seconds per model): `python -m experiments.tiny.swap`, new-task control: `python -m experiments.tiny.swap --lend --models plain-diff-l0.2_4`. Results: `results/tcore/swap/`. Test: `tests/test_swap.py`.

## 14. Confirmation on new seeds and on real models

Dates: 2026-12-27 and 28. Criteria written beforehand, every amendment and every failure: end of [PREREG_TCORE.md](prereg/PREREG_TCORE.md).

**Short answers**

| Question | Small model | Real models |
|---|---|---|
| Do tasks with the same operation share neurons and code? | Yes, 15/15 pairs on all 4 new seeds | Addition: yes in OLMo-2 and Granite, "unclear" in Qwen. Multiplication: unclear or no |
| Do *different* operations share one code? | No | No (addition with multiplication: same code ≤ 0.04 in all three models) |
| Is computation separate from knowledge? | Yes, both directions, all 4 seeds | Not yet confirmed |
| Is there a common core for every kind of reasoning? | Not measured | Not seen; this measurement cannot rule it out either |

**The two "yes" answers in the small-model column are not yet official conclusions.** Under the rules written beforehand, they may only be read when the controls pass. On seeds 8, 9 and 21 the "same table but separate" control failed; on seed 20 a different control on the same kind of model failed. The failure was always the `mix` task of `split-same`, a task spread over many groups of neurons, which the independent check could not score clearly.

### Small model: separate from knowledge

To "swap" a group of neurons is to give it the values from a different question *of the same kind*. A kind of question that does not use the group loses nothing. Each group is 10% of the neurons, measured at the last token, ranges over the four seeds 8, 9, 20, 21:

| Share of correct answers lost | Swap the *combine two numbers* group | Swap the *knowledge* group |
|---|---|---|
| Six tasks, normal training | 0.79–0.89 | 0.01–0.11 |
| Knowledge, normal training | **0.02–0.06** | 0.38–0.48 |
| Knowledge, when forced to be learned in the same region as the skills (`shared-same`) | **0.43–0.54** | 0.95–0.96 |

- The last row is a control: when knowledge really does sit in the same place, the measurement is able to report that it is not separate.
- **The "edit one task" method of section 11 did indeed go a roundabout way.** If only the *output* weights of a group are allowed to change, the foreign table taught to `look` spreads to all of the other five tasks (0.44–1.03 times the level on `look`), while between the other tasks the table does not exceed 0.07.
- `pick` shares the least completely: an edit of `pick` spreads back only 0.11–0.58.

### Real models

Tasks: addition and multiplication of two digits from 2 to 9, each operation asked in four ways (symbols, words, a story, code). The group of neurons is only 0.3% of the MLP, measured at the token just before the answer. OLMo-2 was used to tune the measurement. Granite and Qwen are the confirmation runs, each model run once.

| | OLMo-2 1B (draft) | Granite 2B (confirmation) | Qwen3.5 0.8B (confirmation) |
|---|---|---|---|
| Four ways of asking addition: same code | 0.76–0.87 | 0.71–0.91 | 0.69–0.85 |
| Four ways of asking multiplication: same code | 0.58–0.75 | 0.21–0.57 | 0.41–0.54 |
| Addition with multiplication: same code, highest | 0.01 | 0.03 | 0.04 |
| Exclusion level of numeric-knowledge neurons | 0.1% | 0.1% | 0.5% |
| Swap the computation group: addition lost | 0.90–0.96 | 0.80–0.84 | **0.07–0.38** |
| … subtraction lost (not used to choose the group) | 0.89 | 0.84–0.88 | 0.02–0.80 |
| … knowledge with a numeric answer | 0.04 | **0.23** (upper bound 0.30, needs ≤ 0.20) | 0.07 |
| … capitals | 0.04 | 0.02 | 0.01 |
| Separate from knowledge, by the criteria | (draft) passed | **failed** | **failed** |

- **Knowledge with a numeric answer is the hardest part.** With nothing excluded, questions such as "how many legs does a spider have" lose 0.44 in OLMo-2 and 0.89 in Granite, while capitals lose almost nothing. A group that "harms only arithmetic" can easily be a group that "writes out the number".
- **With stronger exclusion they do separate, but this is exploratory, done after seeing the results.** Excluding 0.5% of the numeric-knowledge neurons: numeric knowledge loses 0.04 in both OLMo-2 and Granite, addition still loses 0.89–0.94 and 0.64–0.75, subtraction 0.87–0.89 and 0.80–0.86.
- **Multiplication drops more than addition** under this exclusion (0.67–0.75 and 0.36–0.44). This fits the idea that times tables are closer to memorised knowledge; it is a hint, not yet a conclusion.
- **Granite has another route to the answer.** Holding the group at its mean value makes addition and multiplication lose only 0.29. This group can steer the answer, but it is not the only place that holds the answer.
- **In Qwen the measurement is not suitable.** Swapping the *whole* MLP at the last token also makes addition lose only 0.59–0.68, so part of the answer seems to come from elsewhere.
- **Reasoning that is not arithmetic** (ordering, rules, elimination, look-up, two steps, boxes, passing objects; Granite gets 0.95–1.00 right): swapping the computation group makes no task lose more than 0.02. But six of the seven tasks hardly need the MLP at the last token, so a common core located in attention or at other tokens is still not ruled out.

### Next steps, if the work continues

The two things below have been done on Granite, see section 15.

1. A control model in which the shared/separate boundary is planted, to replace `split-same`.
2. On real models, measure at every token and not only the last one. Without this step the question of a "core for all reasoning" cannot be answered.

**To rerun:**

```bash
python -m experiments.tiny.confirm run plain-same-l0.2_20     # about 1–2 minutes per model, plain-diff 7–12 minutes
python -m experiments.tiny.confirm read 8 9 20 21             # read against the criteria
python -m experiments.real.swap_real granite --name confirm   # 3–6 minutes; qwen takes longer, add --drop .005
python -m experiments.real.swap_real read granite_confirm qwen_confirm
python -m experiments.real.swap_real granite --what sweep --name sweep
```

Results: `results/tcore/confirm/`, `results/swap_real/`. Tests: `tests/test_confirm.py`, `tests/test_swap_real.py`. The `granite_confirm` run was made before the preamble for questions with a word answer was fixed, so rerunning it will give different numbers on the reasoning and capitals tasks; addition, subtraction and multiplication do not change.

## 15. Measuring at every token on Granite: not answered yet, but we know why

Date: 2026-12-28. Model: Granite 3.1 2B instruct. Criteria written beforehand, full numbers and every failure: [PREREG_EVERYWHERE.md](prereg/PREREG_EVERYWHERE.md).

**Conclusions**

1. **The main question was not read.** Under the rules written beforehand, all four controls had to pass; two failed.
2. **The measurement can tell shared from separate on planted tables**, when read on the worst task: 0.89 and 0.77 (shared) against 0.54 and 0.37 (separate). Seed 2 is weak, because three of the eight planted ways of asking were not learned well enough and were dropped.
3. **On the real reasoning tasks the measurement stops working.** To avoid mistaking neurons that read the question for a core, it excludes every unit that the paired look-up task also uses. On `order`, `hop`, `box` and `give`, doing so excludes almost everything.
4. **A hint, not yet a conclusion:** on these four tasks, the model uses almost the same attention heads for inferring and for looking up. Only `rule` (an "and" rule) and `elim` (negation) have a sizeable part that lies outside them. These two tasks in turn do not share that part with the group of tasks as a whole.

**The measurement.** Each question has two facts, which make four cells. For every neuron or attention head, we remove the part of its activity that is not equal to the sum of the effects of each fact, at every token. A unit that only reads the question loses nothing; a unit that combines the two facts to reach the conclusion breaks.

**A lesson about measurement.** The most natural way, moving the signal from one question to another at every token, calls four tables that are *certainly separate* shared (0.88–0.98), because swapping the neurons that read the question also swaps the question. The measurements in sections 13 and 14 use signal swaps, but partly avoid this: they only pick neurons carrying the part that *combines the two numbers*.

**Diagnosis (exploratory, one seed).** Harm from removing a group of 300 units; 1 = completely broken:

| Group chosen using | `order`, `hop`, `box`, `give` | `rule`, `elim` |
|---|---|---|
| The reasoning task itself | 1.01–1.04 | 0.99–1.01 |
| The paired look-up task | **1.01–1.04** | 0.96–1.00 |
| The task itself, look-up units excluded | **0.01–0.04** | 0.86–0.97 |

With nothing excluded, the group chosen by the five other tasks damages the hidden task by 0.79–0.93 (random 0.19–0.61), but it also damages the look-up task by 0.75–0.88. So it is not specific to reasoning. The harm comes from about 120 of the 1,280 attention heads, not from neurons.

**Limitations**
- The four other tasks may be too close to look-up: the answer is always present in the question, and only two steps are needed.
- One attention head counts as one unit. Two tasks may use the same head for two different jobs, and this measurement cannot see that.
- The look-up tasks also have a two-fact structure (the question asked and the content), so part of the overlap may come from the design.
- The planted tables sit only in the MLP, so the ability to find a core in attention has not been tested.

**Next steps, if the work continues:** (1) use tasks where look-up is not enough: more steps, with the answer not present in the question; (2) compare the signal *directions* inside each attention head instead of the whole head; (3) add the criterion "the task's own group must cause harm of at least 0.5" before computing the ratio. These results give no reason yet to move to a 35B model: the bottleneck is the test tasks and the unit of measurement, not the model's ability (Granite gets 0.89–1.00 right on all six tasks).

> **Added later (section 16):** the sentence above holds only for the six two-step tasks of this section. For real multi-step reasoning tasks, the ability of Granite 2B *is* the bottleneck.

**To rerun** (about 15–18 minutes per seed, needs 9 GB of VRAM):

```bash
python -m experiments.real.everywhere plant --seed 2
python -m experiments.real.everywhere score --seed 2 --group planted look real
python -m experiments.real.everywhere run --seed 2
python -m experiments.real.everywhere read --seeds 2 3        # read against the criteria
python -m experiments.real.everywhere_diagnose own            # diagnosis, seed 3; then: common
```

Results: `results/everywhere/`. Tests: `tests/test_everywhere.py`.

## 16. Tasks where look-up is not enough: how many steps can Granite 2B do?

Date: 2026-12-28. Main model: Granite 3.1 2B instruct. **There are no criteria written beforehand, so every number here is exploratory.** Code: `experiments/real/harder.py`.

**Conclusions**

1. **Answering at once reaches one step at most.** From two steps up, no task reaches 0.60, and almost no question is right in all four cells (at most 0.08). Meanwhile 7 of the 8 look-up twins reach 0.95 or more. (Note added in translation: two of these seven, `turn` and `liar`, are 0.948 and reach 0.95 only by rounding.)
2. **So the main measurement of `experiments/real/everywhere.py` cannot run on these tasks with this model:** it needs questions that are right in all four cells. With written solutions the answer sits at the end of a long passage, and the current measurement is not built for that case.
3. **A score of exactly 0.50 with "No." repeated is a default answer.** It says that the model cannot solve the task in this form; it does not say how far the model is from the solution.
4. **Letting it write changes a lot, especially with a worked example.** Solved: running addition and subtraction, two-step light chains. Partly solved: counting people, days of the week, and switches and liars at two steps. Not solved: directions, comparing weights.
5. **On model size:** this is the first result in this repo where model ability really is what stands in the way. That is a reason to try a larger model **of the same family** first (Granite 3.1 8B). It is not yet evidence that a larger model will have a common core. A 35B MoE model differs in both architecture and training, so it could not tell us whether size was the cause either.

**The tasks.** Eight tasks, each with 1 to 4 steps, and the answer is never written in the question. As in section 15, each question has two facts that make four cells. Each task has a **look-up twin**: the same style of text and the same answers, but with the answer written in the question. If the twin is wrong, the fault is in the way of asking or in the answer format, not yet in the reasoning.

| Task | What has to be done | Chance |
|---|---|---|
| `turn` | turn left, right, around: which way is one facing | 0.50 |
| `switch` | several people flip or only look at a switch: is the light still on | 0.50 |
| `order` | A is heavier than B, through a chain of shuffled sentences | 0.50 |
| `linked` | one light is always the same as or the opposite of another | 0.50 |
| `liar` | truth-tellers and liars, each speaker talking about the one before | 0.50 |
| `sum` | running addition and subtraction of objects | 0.10 |
| `day` | which day of the week, after several before/after markers | 0.14 |
| `count` | people moving between kitchen and garden: how many are left in the garden | 0.25 |

`turn` lists chance as 0.50 because it is easy to see that the answer always lies on the axis perpendicular to the starting direction.

### Answering at once

192 questions per cell. "Look-up" is the twin.

| Task | Look-up | 1 step | 2 steps | 3 steps | 4 steps |
|---|---|---|---|---|---|
| `turn` | 0.95 | 0.27 | 0.29 | 0.35 | 0.17 |
| `switch` | 1.00 | 0.53 | 0.47 | 0.45 | 0.54 |
| `order` | **0.80** | 0.81 | 0.56 | 0.51 | 0.52 |
| `linked` | 1.00 | 0.50 | 0.50 | 0.50 | 0.50 |
| `liar` | 0.95 | 0.81 | 0.50 | 0.50 | 0.50 |
| `sum` | 1.00 | 0.89 | 0.42 | 0.10 | 0.06 |
| `day` | 1.00 | 0.73 | 0.15 | 0.11 | 0.15 |
| `count` | 1.00 | 0.65 | 0.52 | 0.32 | 0.15 |

### Three ways of asking, at two and four steps

- **At once:** the answer only.
- **Written:** "think step by step, one line per step".
- **With example:** as "written", but before the question there is a worked three-step example of the same kind of task, generated by code from the example question's own facts; each line ends with the state after that step. Each test question has its own example question. The example format was written once, without trying several versions to choose from.

"Written" and "with example" use the same 40 questions per cell; "at once" uses 192 questions, including those 40. Brackets give the 95% confidence interval. Every written run reached an answer line. **Solved** means reaching 0.90 or more when writing.

| Task | Steps | At once | Written | With example | Reading |
|---|---|---|---|---|---|
| `turn` | 2 | 0.29 (0.23–0.35) | 0.15 (0.05–0.28) | 0.25 (0.12–0.40) | not solved |
| | 4 | 0.17 (0.12–0.22) | 0.20 (0.08–0.35) | 0.30 (0.17–0.45) | not solved |
| `switch` | 2 | 0.47 (0.43–0.51) | 0.55 (0.40–0.70) | 0.88 (0.75–0.98) | partly |
| | 4 | 0.54 (0.51–0.57) | 0.62 (0.47–0.77) | 0.50 (0.35–0.65) | not solved |
| `order` | 2 | 0.56 (0.52–0.60) | 0.55 (0.40–0.70) | 0.53 (0.38–0.68) | not solved |
| | 4 | 0.52 (0.50–0.54) | 0.65 (0.50–0.80) | 0.60 (0.45–0.75) | not solved |
| `linked` | 2 | 0.50 | 0.93 (0.85–1.00) | 0.90 (0.80–0.98) | **solved** |
| | 4 | 0.50 | 0.62 (0.47–0.77) | 0.68 (0.52–0.82) | partly |
| `liar` | 2 | 0.50 | 0.57 (0.43–0.73) | 0.68 (0.52–0.80) | partly, close to chance |
| | 4 | 0.50 | 0.47 (0.32–0.62) | 0.57 (0.43–0.73) | not solved |
| `sum` | 2 | 0.42 (0.32–0.52) | 0.97 (0.93–1.00) | 1.00 | **solved** |
| | 4 | 0.06 (0.02–0.10) | 0.95 (0.88–1.00) | 0.93 (0.82–1.00) | **solved** |
| `day` | 2 | 0.15 (0.09–0.21) | 0.65 (0.50–0.80) | 0.68 (0.52–0.82) | partly |
| | 4 | 0.15 (0.10–0.19) | 0.30 (0.15–0.45) | 0.50 (0.35–0.65) | partly |
| `count` | 2 | 0.52 (0.45–0.59) | 0.42 (0.28–0.57) | 0.85 (0.73–0.95) | partly |
| | 4 | 0.15 (0.09–0.21) | 0.17 (0.05–0.30) | 0.53 (0.38–0.68) | partly |

- **Part of the failure under "written" comes from not knowing how to lay the work out.** Without an example, the model often just copies the facts and then guesses. The worked example takes `count` from 0.42 to 0.85 and two-step `switch` from 0.55 to 0.88.
- **Copying the example question's answer does not help:** doing so scores 0.35–0.55 on the yes/no tasks and 0.10–0.40 on the other tasks.

### Where it goes wrong when it has an example

The first wrong line was classified by hand, for about 10 wrong questions per task (5 at two steps, 5 at four steps, or topped up if there were too few). One reader, one pass.

| Task | Questions examined | A step computed wrongly | A step skipped | Final result misread |
|---|---|---|---|---|
| `turn` | 10 | 8 | 2 | 0 |
| `switch` | 10 | 7 | 0 | 3 |
| `order` | 10 | 4 | 0 | 6 |
| `linked` | 9 | 3 | 6 | 0 |
| `liar` | 10 | 4 | 0 | 6 |
| `day` | 10 | 10 | 0 | 0 |
| `count` | 10 | 7 | 3 | 0 |

- **`turn`:** over all the lines the model wrote, "turn left" was done correctly 27 out of 66 times, and 35 times it became turn right. "Turn right" was correct 45 out of 68. "Turn around" was correct 19 out of 79; most of the rest did not record a new direction.
- **`order` and `liar`:** in more than half of the questions examined the steps are right but the closing sentence is wrong. In `order`, the model writes out the chain with A above B and still answers "no".
- **`day`:** off by one day when adding or subtracting weekdays.
- **`sum`** has only 3 wrong questions, and all three skip the fourth step. The example has three steps, so the example may have made the model stop early.

### Smaller models, answering at once

Numbers are in this order: look-up / 1 / 2 / 3 / 4 steps.

| Task | Qwen3.5 0.8B | OLMo-2 1B |
|---|---|---|
| `turn` | 0.65 / 0.39 / 0.07 / 0.06 / 0.02 | 0.77 / 0.22 / 0.17 / 0.15 / 0.08 |
| `switch` | 0.57 / 0.43 / 0.47 / 0.43 / 0.55 | 0.54 / 0.54 / 0.49 / 0.51 / 0.49 |
| `order` | 0.65 / 0.68 / 0.57 / 0.53 / 0.52 | 0.49 / 0.51 / 0.51 / 0.52 / 0.50 |
| `linked` | 0.54 / 0.71 / 0.58 / 0.56 / 0.46 | 0.73 / 0.58 / 0.54 / 0.49 / 0.51 |
| `liar` | 0.97 / 0.73 / 0.51 / 0.50 / 0.50 | 0.79 / 0.75 / 0.56 / 0.47 / 0.48 |
| `sum` | 0.13 / 0.97 / 0.62 / 0.02 / 0.03 | 0.98 / 0.85 / 0.35 / 0.08 / 0.02 |
| `day` | 1.00 / 0.31 / 0.07 / 0.04 / 0.01 | 0.98 / 0.30 / 0.06 / 0.10 / 0.07 |
| `count` | 0.55 / 0.47 / 0.51 / 0.35 / 0.31 | 0.90 / 0.18 / 0.37 / 0.20 / 0.11 |

**This is not a clean comparison:** the way of asking was chosen on Granite, and many look-up tasks of these two models are still below 0.9.

### Limitations

- **The way of asking was searched over several versions,** on the look-up tasks only. For example: "Is A heavier than B?" gave "No." every time, while "Does A weigh more than B?" did not. The questions of the reasoning tasks changed with it.
- **`order` is not a clean test:** its look-up task reaches only 0.80. Changing the question alone took one-step `order` from 0.51 to 0.81.
- **One-step `linked` dropped from 0.81 to 0.50** when the linking sentence was changed to remove a **surface cue** (a way of guessing the answer without reasoning). Wording and ability cannot be separated here.
- **The look-up task of `liar` has a different layout from the reasoning task** (one statement instead of several). The object also changes from a door that is open/closed to a light that is on/off.
- **`sum` and `count` can be partly guessed from surface cues.** A linear classifier that sees only words, word pairs and positions reaches 0.52 / 0.40 / 0.29 / 0.30 on `sum` (most frequent answer: 0.17 / 0.21 / 0.20 / 0.27) and 0.68 / 0.63 / 0.59 / 0.51 on `count` (0.37 / 0.37 / 0.38 / 0.33), from 1 to 4 steps. The other six tasks do not exceed 0.10.
- **`turn` may be testing understanding of directions more than the number of steps:** left and right appear to be swapped.
- `linked` and `switch` can be solved by counting parity, without following the chain.
- The "written" and "with example" parts have only 40 questions per cell and were measured only on Granite.

### To rerun

A few minutes per command; needs about 8–11 GB of VRAM.

```bash
python -m experiments.real.harder cheat                   # no GPU needed, about 4 minutes
python -m experiments.real.harder direct --model granite  # then qwen, olmo
python -m experiments.real.harder think --model granite
python -m experiments.real.harder shown --model granite
python -m experiments.real.harder table
```

Results: `results/harder/`. Tests: `tests/test_harder.py`, which solves every question and every worked example again from the text itself.

## 17. Do more loops help? Dory2.0-4B, pilot only

Dates: 2026-12-28 and 29. Criteria written beforehand: [PREREG_DORY.md](prereg/PREREG_DORY.md).

**Status: the formal question set was never run and will not be.** Every number here comes from the pilot on the "Granite set", the questions Granite 2B was asked in section 16. So this is not the preregistered test. The criteria D1–D3 are shown only for orientation.

**Question.** Dory2 runs a block of its layers k times with the same weights (k = 1 to 4). One loop is one such pass. When the model must answer at once, do more loops help it solve questions that need several steps?

**Model.** `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16`, revision `d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be`, run through NVIDIA NeMo AutoModel.

**How the questions were asked.** The eight tasks of section 16, at 1 to 4 steps, each with its look-up twin. 192 questions per cell (48 squares of four), the same for every k. Thinking was off: the prompt ends in an empty `<think></think>`, then `Answer:`. Decoding was greedy, up to 8 tokens, and the first word of the reply was read as the answer.

**One change after seeing the pilot.** On the `turn` look-up, Dory often opens with "Julia faces" before the direction, and the old reading took the name as the answer. The reading was changed to skip that opening. It changes only the `turn` look-up scores; no prompt was changed. The `right` fields saved in `results/dory/granite_direct_k*.json` use the old reading; `read` scores the saved replies again, and the numbers below do the same.

### The pilot against the criteria

A task counts only if its look-up twin reaches 0.95 at every k. Five of eight count: `turn`, `linked`, `sum`, `day`, `count`. `switch`, `order` and `liar` fail this gate at one or more values of k. Intervals are 95%.

| Criterion | Needs | Pilot |
|---|---|---|
| **D1.** Accuracy at depths 2–4, k=4 minus k=1 | at least 0.10, interval above 0 | 0.07 [0.05, 0.09] |
| D1 without `sum`, `count` | (reported) | 0.05 [0.03, 0.06] |
| D1 without `sum`, `count`, `turn` | (reported) | 0.03 [0.02, 0.05] |
| **D2.** Gain at depths 3–4 minus gain at depth 1 | above 0 | −0.08 [−0.11, −0.05] |
| **D3.** At some k, tasks with accuracy ≥ 0.90 and at least half of squares right four times, at depth 2 or 3 | at least 4 tasks | only `sum`, at k = 2, 3 and 4; none at k = 1 |

D3 was the gate for measuring a core. It did not pass, and no core measurement was run on Dory.

### Accuracy at k=1 and k=4

Each cell is **k=1 / k=4**.

| Task | Look-up | 1 step | 2 steps | 3 steps | 4 steps |
|---|---|---|---|---|---|
| `turn` | 1.00 / 1.00 | 0.35 / 0.57 | 0.02 / 0.17 | 0.19 / 0.17 | 0.11 / 0.18 |
| `switch` | 0.54 / 1.00 | 0.52 / 0.54 | 0.44 / 0.38 | 0.58 / 0.55 | 0.46 / 0.48 |
| `order` | 0.55 / 0.79 | 0.58 / 0.81 | 0.52 / 0.58 | 0.52 / 0.60 | 0.50 / 0.55 |
| `linked` | 1.00 / 1.00 | 0.50 / 0.75 | 0.50 / 0.62 | 0.50 / 0.52 | 0.50 / 0.51 |
| `liar` | 0.56 / 1.00 | 0.59 / 0.75 | 0.50 / 0.51 | 0.50 / 0.50 | 0.50 / 0.50 |
| `sum` | 1.00 / 1.00 | 0.91 / 0.98 | 0.80 / 0.98 | 0.46 / 0.58 | 0.15 / 0.32 |
| `day` | 1.00 / 1.00 | 0.85 / 0.81 | 0.10 / 0.13 | 0.18 / 0.21 | 0.17 / 0.17 |
| `count` | 0.96 / 1.00 | 0.84 / 0.99 | 0.74 / 0.83 | 0.64 / 0.79 | 0.59 / 0.55 |

Chance is 0.50 for the first five tasks, 0.10 for `sum`, 0.14 for `day` and 0.25 for `count`.

### Reading

- **More loops helped mostly with reading and one-step questions, and with `sum` and `count`, not with depth.** Over the five counted tasks, the gain from k=1 to k=4 is 0.13 at 1 step, 0.11 at 2, 0.06 at 3 and 0.04 at 4.
- **Some of the gain is probably better reading.** Several look-up twins were themselves often wrong at k=1: `switch` 0.54, `order` 0.55, `liar` 0.56. At k=4 they reach 1.00, 0.79 and 1.00, while at 2 to 4 steps `switch` and `liar` stay close to 0.50.
- `sum` gains the most at depths 2 to 4. `count` gains up to 3 steps but not at 4.

**Against Granite 2B** (same Granite set, answering at once; mean over the five counted tasks):

| Model | 1 step | 2 steps | 3 steps | 4 steps |
|---|---|---|---|---|
| Granite 2B | 0.61 | 0.38 | 0.28 | 0.21 |
| Dory, k=1 | 0.69 | 0.43 | 0.39 | 0.31 |
| Dory, k=4 | 0.82 | 0.55 | 0.45 | 0.34 |

Dory is not ahead on every cell. The two models differ in design, data, training and size, so this says nothing about size or about loops.

### Exploratory: thinking first

Added after seeing the pilot, with no pass or fail rule. In the model's own thinking mode at k=4, it got **21 of 24** right at 2 steps: one square of four questions in each of `turn`, `switch`, `order`, `linked`, `liar` and `sum`. Answering at once, it got 11 of the same 24 right at k=4 and 10 at k=1. This is far too few to conclude anything. The plan was 512 questions; time ran out after several starts ran out of GPU memory. `day`, `count` and 4 steps were not covered, and k=1 was not run with thinking, so the trial says nothing about loops.

### Limitations

- Pilot only. The questions and their wording were settled using Granite 2B, and the answer reading was changed after seeing the pilot.
- The Granite set repeats questions in some cells; for example, the 192 rows of the `switch` look-up hold 24 different questions, and those of `liar` 48.
- `sum`, `count`, `turn` and, by a little, `day` can be partly guessed from surface cues (see PREREG_DORY.md).
- k=1 may be weaker because the model was trained less at one loop, not because the task needs steps.
- One model, one run.
- Batched BF16 changes a few answers: against asking alone, 3 of 400 at k=1 and 2 of 400 at k=4. The first, stricter batching check on log-probabilities failed.

### To rerun

Dory needs its own environment, `.venv-dory` (versions in `results/dory/env.txt`). With it activated:

```bash
python -m experiments.real.dory check                  # loading checks
python -m experiments.real.dory padding                # does batching change answers?
python -m experiments.real.dory direct --set granite   # the pilot, k = 1 to 4
python -m experiments.real.dory trial                  # exploratory: thinking first
python -m experiments.real.dory read --set granite     # D1–D3, no GPU
```

A run resumes from the saved result files, so move them away to measure again. Results: `results/dory/`. Test: `tests/test_dory.py`.

