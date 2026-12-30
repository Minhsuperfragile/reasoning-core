# Criteria written before running (2026-12-24)
*Translated from the Vietnamese original, PREREG_RCI.md at commit edc6ed7. File names in the text are those of that commit.*

Written before there was any RCI result from the per-question version.

## Step 1: can RCI tell networks with a core from networks without one

Small networks, 5 skills + 1 knowledge task, 256 neurons, 10 seeds per type. Size of the kept set: 25%.

| Network | Planted structure | RCI must say |
|---|---|---|
| `core` | all skills share 48 neurons, plus a private part for each skill | has a core |
| `separate` | one computation per skill, private neurons | no |
| `copies` | all skills use the same computation but each skill has its own copy of the neurons | no |
| `generic` | all skills and knowledge share neurons | the core is not specific to reasoning (the knowledge check must raise an alarm) |

**Passed** if: `core` is recognised in at least 9/10 seeds; `separate` and `copies` are wrongly recognised in at most 1/10 seeds each;
`generic` is blocked by the knowledge check in at least 9/10 seeds. If it does not pass, fix the definition before moving to step 2.

**Changed after the trial run on seeds 0 and 1 (before the official scoring):** the `core` network originally had no real core, because the private neurons
also learned the shared computation (keeping exactly the 48 planted neurons left only 0.0-0.6). Now the private neurons cannot read the shared bits.
The index and the pass thresholds are unchanged. Official scoring is on seeds 10-19. A column "given exactly the planted set" was added to separate errors of the index from errors of the search method.

**Fixing the search method before the official scoring.** On seeds 0-5, when given the correct core the index recognises it 6/6, but κ taking the per-neuron `min` recognises only 4/6
(noise from one skill drags the whole neuron down), while averaging over the skills recognises 6/6 and the version that applies `min` at the level of the whole set also gets 6/6.
So from here on the main version of κ is the **average**; `min` is a secondary version. This applies to both steps 2 and 3.

"Has a core" = every held-out skill has a one-sided 95% lower bound of its margin over random greater than 0,
AND removing K does not lose more knowledge than removing at random (the 95% lower bound of the extra loss is not greater than 0).

## Step 2: Granite dense 2B instruct

2a. *Does the score predict correctly.* Groups of 256 neurons in the same layer, after 0%, 30%, 50% have already been removed. Prediction from the calibration questions,
true KL measured on new questions. **Passed** if the rank correlation of Ĉ is higher than that of both the old score and energy, with the 95% confidence interval
of the difference (resampling by group) not containing 0, at both the 30% and 50% levels.

2b. *RCI.* Skills are held out by cluster; counting is in the same cluster as arithmetic. Main keep size: 50%; secondary: 25%.
λ = 1. Compared with the old score and energy, both pruned iteratively.

## Step 3: OLMoE-1B-7B-0125-Instruct

Same procedure as 2b. The unit is a neuron within each expert. Keep sizes: 50% and 25%. The freely running router is the main version.
Stop after this step, do not do 35B.

**Conclude "no shared core found at this model size"** if the RCI of κ does not exceed 0 on both models.

---

# Results of step 1 and details of steps 2-3 (written before there were any pruning numbers on Granite or OLMoE)

**Step 1 passed** (seeds 10-19): `core` 10/10, `separate` 0/10, `copies` 0/10, `generic` blocked by the knowledge check 10/10. The `min` version recognises `core` only 3/10.

**Two task types dropped**, `kind` and `code`: the unpruned Granite gets only 0.66 and 0.49 correct. The 0.8 threshold also applies to OLMoE.

**2a, details.**
- The neurons removed beforehand are chosen by *energy* (iterative pruning). This is the competitor's path, so it does not favour Ĉ. Secondary version: random removal.
- 4 groups per layer: 1 random, and the other 3 taken from a random quarter of the ranking by Ĉ, the old score, and energy.
- Measure: for each task type, the rank correlation between the prediction and the added KL (short answer + worked solution); then averaged over task types. Secondary version: short answer only.
- Secondary: first order only, second order only, and Ĉ computed on the intact model.

**2b, details.** 24 questions per task type for selection, 200 questions for testing, 5 random sets matched in per-layer counts for each set K.
Added a `lam0` version (κ without subtracting knowledge), to learn whether the gain over the old score comes from Ĉ or from subtracting knowledge.
Energy is divided by the magnitude of the data stream, as in the project's original formula.

**Weakness known in advance:** random removal of 24% or more already erases almost all of Granite's knowledge (section 8 of the report). At keep sizes of 25-50%, the "necessary" score and the knowledge check
are therefore nearly saturated: they can hardly raise an alarm even if K is not specific to reasoning. Suf, Nec and their random levels will be reported separately.
Secondary index to compensate: when *only K remains*, how much knowledge is left compared with the held-out skills.

## Change to the κ search method (2026-12-25, before there were any test scores of held-out skills)

**2a passed**, see `analyze_rci.py granite`. But κ used to prune 12% per round breaks the model on the very questions used for selection: KL 0 → 85 after one round (subtracting knowledge), 0 → 40 after two rounds (not subtracting).
Ĉ is right for small groups; when tens of thousands of neurons that all have negative derivatives are removed, the effects add up and overshoot the target. Record: `results/rci/dev/*overshoot*`.

The fixes compared, on the path with `logic` held out, scored on new questions (seed 777) of the skills **not** held out:
- `bound`: replace the signed derivative with the per-question average of its absolute value, that is, an upper bound on the first-order harm of removing the whole group. λ = 0; 0.25; 0.5; 1.
- `slow0`: keep the sign, prune only 4% per round, λ = 0.

**Selection rule:** take the version with the highest average skill score at keep size 50%; if they differ by less than 0.03, take the larger λ. The chosen version is the main version `kappa`, used for both Granite and OLMoE, with no further tuning.

**Result of the selection** (score of the skills not held out, keep 50%): upper bound λ=0 **0.81**; λ=0.25 0.76; λ=0.5 0.32; λ=1 −0.05; signed with slow pruning −0.01; old score 0.88.
So `kappa` = upper bound, averaged over skills, λ = 0. Secondary version `lam25`. `mean`, `min`, `lam0` (signed) are dropped from steps 2b and 3.
Because κ no longer subtracts knowledge, only the knowledge check and the "only K remains" index tell whether the core is specific to reasoning.
Rerun the small networks (seeds 10-19) with `bound`, with the same pass thresholds as step 1.

## Change to the definition of "specific to reasoning" (2026-12-25, before there were any Granite test scores)

Rerunning step 1 with `bound`: `core` 10/10, `separate` 0/10, `copies` 0/10, but `generic` is blocked only 8/10: **failed** the 9/10 threshold.
The old check raises an alarm only when there is evidence that K harms knowledge, so a lack of evidence also became "specific to reasoning".

**New definition:** add a *selectivity* condition: for every held-out skill t, the one-sided 95% lower bound of G_t(K) − G_knowledge(K) is greater than 0.
"Has a core" = shared AND selective AND no alarm from the old check. Scored on new seeds 20-29, all four network types, with the pass thresholds of step 1.

**Result on seeds 20-29:** `core` 10/10, `separate` 0/10, `copies` 0/10, `generic` blocked 9/10. Passed, but close to the threshold.
The selectivity condition alone rejects only 3/10 `generic` networks; most are still blocked by the old check. The "specific to reasoning" part of the index is the weak part.

## Added after seeing the Granite results (so this is exploratory analysis, not a preregistered criterion)

- **Control `facts`:** iterative pruning by energy but using only 200 SciQ questions without passages, with no skills at all. If it gives an RCI on par with `energy`, the set found is a general part of the model and not a reasoning core.
- **Conservative version of the margin over random:** when G of the random set is negative (a broken model answers below chance), count it as 0, so that K does not gain points because the random set is worse than chance.
- A table by task type, because averaging within a cluster can hide a task type that is completely broken.

## OLMoE, written before pruning

The unpruned model reaches ≥ 0.8 only on `elim` 0.94, `lookup` 0.91, `arith` 1.00, `box` 0.95. Dropped `order` 0.66, `rule` 0.63, `hop` 0.76, `csv` 0.55, `word` 0.44, `count` 0.65, `most` 0.73, `give` 0.77.
Each cluster therefore has one task type left. So that the number of selection questions is close to that for Granite, take 72 questions per task type instead of 24. The test is weaker than on Granite in terms of diversity.

# Results of step 3 and conclusion (2026-12-25)

- The RCI of κ is greater than 0 at the main size of 50% on both models (Granite +0.27; OLMoE +0.48), so it does **not** fall under the conclusion "no shared core found".
- The full claim "has a core" **failed** for κ on both models: removing K loses more knowledge than removing at random. On OLMoE no selection method passes.
- κ is not better than energy: clearly worse on Granite, on par on OLMoE (`compare_rci.py`, added after seeing the results). *Update: with selection repeated 5 times, κ is worse on OLMoE too, see the end of the file.*
- Stop here, do not run 35B.

# Selecting the set repeatedly on OLMoE (2026-12-25, written before there were any results from the new selections)

**Question:** is the result of step 3 a property of the model or of one draw of calibration questions?

**Method.** 5 new selections, seeds 1901, 2901, 3901, 4901, 5901, each using different calibration questions and its own 3 random sets. The test questions are unchanged.
Selection methods: κ (main), energy, and the control `facts`. The old score and `lam25` are dropped to save time. The pruning procedure is kept as in step 3.
The results of the first selection (seed 901) are already known, so it is only printed alongside and not included in the average. Confidence intervals: t distribution over the 5 selections (4 degrees of freedom).
The SciQ questions of `facts` overlap by at most 84/200 between two selections because the question pool is limited, so the runs of `facts` are not fully independent.

**Criteria** (κ, main keep size 50%; 25% is secondary):
- *The shared part is reproducible:* condition 1 passes in at least 4/5 runs AND the confidence interval of the mean RCI lies above 0.
- *There is a reasoning core under the full definition:* all three conditions in at least 4/5 runs.
- *Knowledge also needs this set:* condition 3 fails in at least 4/5 runs, at both sizes.
- *One-way dissociation:* when only K remains (50%), the confidence interval of (skill score − knowledge score) lies above 0 for all four skills, AND the upper bound of (knowledge with K − knowledge with the random set) is below 0.10.
- *κ versus energy:* if the confidence interval of the RCI difference contains 0, treat them as indistinguishable.

**Also reported, with no threshold:** how many neurons the selections share compared with the chance overlap at the same per-layer counts.

**Results** (`results/rci/repeat/olmoe_tables.txt`): the shared part is reproducible: passed (5/5; +0.43 [0.38, 0.49]). Core under the full definition: failed (0/5). Knowledge also needs this set: passed (5/5 at both sizes).
One-way dissociation at 50%: passed (knowledge −0.06 [−0.07, −0.04] relative to random). κ versus energy: κ is worse, −0.11 [−0.22, −0.01].

# Removing each part separately on OLMoE (2026-12-25, written before there were any results)

**Question:** K (selected using skills) and F (selected using 200 SciQ questions without passages) overlap by only about 60%, but removing either set breaks everything. Is the part found *only* in K specific to skills, and is the part found only in F specific to knowledge?

**The parts, with the same number of neurons:** K\F, F\K, and a portion of K∩F. Main pair: both K and F selected by κ (an additional F set is built with κ). Secondary pair: both selected by energy. Each pair uses the same scoring method, so the difference comes only from the questions.
K is always the selection made with the tested skill held out. The knowledge part is tested with capital cities (not used for selection) and new SciQ questions.

**Dose.** Set size 50% or 25%; remove at random 1, 1/2 or 1/4 of the difference. The main dose is chosen on seed 901 (not used for conclusions), based only on the κ pair:
the dose whose mean damage is closest to 0.5, averaged over both sides (K\F, F\K) and over both skills and knowledge. This rule does not look at the degree of separation.

**Conclusions on the 5 seeds 1901-5901**, 95% confidence intervals from the t distribution. "Harm" = 1 − remaining score (0 = chance, 1 = original model):
- *Double dissociation:* for all four held-out skills, harm(K\F) − harm(F\K) has a lower bound above 0; AND for knowledge, harm(F\K) − harm(K\F) has a lower bound above 0.
- *There is a part specific to reasoning:* double dissociation, AND removing K\F harms all four skills more than 3 random sets matched layer by layer (lower bound above 0), AND the knowledge harm of K\F minus random has an upper bound below 0.10.
- If it does not pass, the claim stops at "there is a shared base". If it passes in part, report exactly the part that passed.

The other doses, the energy pair and K∩F are secondary.

**Additional check, thought of after seeing the results (exploratory):** the two skills most harmed when K\F is removed are table look-up and addition/subtraction, both answered with numbers; elimination and box are answered with words. The K\F part may be a part that processes digits rather than reasoning.
How to test: pairs of identical questions that differ only in whether the answer is a number or a word, for three task types: table look-up, elimination, box. If it is digits, then the number version must be harmed more than the word version in all three types. Written before running this test.

**Results** (`results/rci/split/`). Main dose: the whole difference at size 50% (trial-run damage 0.19, the dose closest to 0.5 among the preset doses).
Double dissociation: **failed**; table look-up, addition/subtraction and knowledge passed, elimination and box did not. Part specific to reasoning: **failed**. The claim stops at "there is a shared base".
Number/word check: the number version is harmed more than the word version in all three types (table look-up +0.24, elimination +0.49, box +0.65; all confidence intervals above 0). So K\F is mainly a part that processes numbers. Addition and subtraction written in words still breaks.

# A core planted by gradient (2026-12-25, written before running)

**Question:** if a group of neurons receives gradient only from reasoning questions, does RCI recognise that group? Unlike step 1: all networks are fully connected, with the same data, and differ only in the path of the gradient.

Group P = 64/256 neurons. 5 skills + 1 knowledge task, data of the `core` kind. Seeds 0-1 to check that the networks learn; scoring on seeds 30-39.

| Network | P learns from | The rest learns from | RCI must say |
|---|---|---|---|
| `routed` | reasoning only | knowledge only | has a core |
| `plain` | everything | everything | P is not a core (P is an arbitrary group) |
| `split` | each skill has its own private group of 32 neurons | knowledge only | no |
| `all` | everything | does not learn | not specific to reasoning |
| `leaky` | reasoning only | everything | not decided in advance, description only |
| `open` | reasoning only, but the knowledge task can read P | knowledge only | not decided in advance, description only |

- *The index passes* if, when given the correct P: `routed` is recognised ≥ 9/10; `plain`, `split`, `all` ≤ 1/10 each.
- *The search method passes* (the upper-bound version of κ, and energy, not told P): `routed` ≥ 9/10; `split`, `all` ≤ 1/10. Also report the fraction of P that is found (random: 0.25).

**Results** (`results/rci/route_tables.txt`): the index **passed** (`routed` 10/10; `plain`, `split`, `all` 0/10). The search method **passed** with both κ and energy (`routed` 10/10; `split`, `all` 0/10).
Outside the criteria: `leaky` 0/10 when given the correct P. The self-found sets on `plain` and `leaky` are declared "has a core" 10/10 although they do not overlap P more than at random.
