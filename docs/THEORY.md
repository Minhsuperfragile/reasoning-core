# Theoretical basis of RCI, Ĉ and κ
*Translated from the Vietnamese original, THEORY.md at commit edc6ed7. File names in the text are those of that commit.*

The propositions below are short and use familiar tools. Their role is to state clearly what is guaranteed and what is not.
The second-order expansion at an arbitrary point is already in WoodFisher ([2004.14340](https://arxiv.org/abs/2004.14340), section 6.2), so propositions 1 and 2 are not main contributions.

## Notation

- Each neuron $i$ has a switch $m_i=1-s_i$. $s_i=1$ means freezing the neuron at its mean $\mu_i$, that is, the intervention $do(a_i=\mu_i)$.
- $p_s$: the output distribution when the removal level is $s$. $p_0$: the unpruned model. $z(s)$: logits.
- $\varphi(s)=\mathbb E_x\,\mathrm{KL}(p_0\|p_s)$. $s_S$: the vector equal to 1 on the set $S$ and 0 elsewhere.
- **Conditional effect** $C(i|S)=\varphi(s_{S\cup i})-\varphi(s_S)$.
- **Estimate** $\hat C(i|S)=\partial_i\varphi(s_S)+\tfrac12\,\mathbb E_x\mathbb E_{y\sim p_{s_S}}[(\partial_i\log p_{s_S}(y))^2]$.

General assumption: the output is three times differentiable in $s$. SiLU, softmax and RMSNorm satisfy this. For MoE, it holds only when the set of selected experts does not change.

## 1. The first order contains all interactions with the removed neurons

$$\partial_i\varphi(s_S)=\int_0^1\sum_{j\in S}\partial^2_{ij}\varphi(t\,s_S)\,dt .$$

*Proof.* Let $g(t)=\partial_i\varphi(t\,s_S)$. $\varphi\ge0$ and $\varphi(0)=0$, so $s=0$ is a minimum of $\varphi$ (the function is defined on a neighbourhood of 0) and $g(0)=0$.
Hence $g(1)=\int_0^1g'(t)\,dt$, with $g'(t)=\sum_{j\in S}\partial^2_{ij}\varphi(t\,s_S)$. ∎

*Corollary.* On the intact model the first order is 0: a first-order KL score computed at the start says nothing. After $S$ has been removed, it sums all the pairwise effects between $i$ and every neuron in $S$.
That is why scores must be recomputed after each pruning round.

## 2. Error of the estimate

$$|C(i|S)-\hat C(i|S)|\le\tfrac16\sup_{u\in[0,1]}|\partial_i^3\varphi(s_S+u e_i)|+\tfrac12\,\mathbb E_x\big[\|p_{s_S}-p_0\|_1\,\|\partial_i^2z(s_S)\|_\infty\big].$$

*Proof.* Taylor in $s_i$: $C=\partial_i\varphi+\tfrac12\partial_i^2\varphi+R$, $|R|\le\tfrac16\sup|\partial_i^3\varphi|$.
With $\ell(z)=\mathrm{KL}(p_0\|\mathrm{softmax}(z))$ we have $\nabla\ell=p-p_0$, $\nabla^2\ell=\mathrm{diag}(p)-pp^\top$. By the chain rule:
$$\partial_i^2\varphi=\mathbb E_x[\partial_iz^\top(\mathrm{diag}(p)-pp^\top)\partial_iz]+\mathbb E_x[(p-p_0)^\top\partial_i^2z].$$
The first term is the variance of $\partial_iz_y$ when $y\sim p$, which equals $\mathbb E_y[(\partial_i\log p(y))^2]$ because $\partial_i\log p(y)=\partial_iz_y-\mathbb E_{p}\partial_iz$.
The second term is bounded by Hölder. ∎

*Limitations.* This bound grows as the model becomes badly damaged ($\|p_{s_S}-p_0\|_1$ increases), and it only speaks about one neuron at a time. Adding up scores for a whole group ignores interactions within the group. It therefore has to be tested experimentally (step 2a).
When scoring several tokens, the token sequence is given, so $\varphi$ is the sum of the per-token KL; the sum of squares uses the total log-probability of independently sampled tokens, and the cross terms have expectation 0.

## 3. Per-neuron scores on the intact model can miss a whole part

There exist networks with $C(1|\varnothing)=C(2|\varnothing)=0$ but $C(\{1,2\}|\varnothing)>0$.

*Proof.* A two-class output with logit $z=\beta\,(1-s_1s_2)$ for class 1 and 0 for class 2, $\beta>0$. Removing only 1 or only 2 leaves $z$ unchanged. Removing both gives $z=0$ and a positive KL. ∎

Iterative pruning handles this: after neuron 1 has been removed, $C(2|\{1\})>0$.

## 4. The per-question index

For a question with $1/c$ options, treat a broken model as guessing uniformly. $O$ = "correct when only K remains", $W$ = "correct when K is removed".

**(a)** If $\Pr(O=1)=\sigma+(1-\sigma)c$ ($\sigma$: the probability of really being able to do it, the rest is guessing) then $\mathbb E\frac{O-c}{1-c}=\sigma$. Similarly, if $\Pr(W=1)=1-\nu+\nu c$ then $\mathbb E\frac{1-W}{1-c}=\nu$.
If the two guesses are independent given the true state of the question, then $\mathbb E\frac{(O-c)(1-W)}{(1-c)^2}=\Pr(\text{sufficient and necessary on the same question})$.

*Proof.* Substitute directly for the first two statements. For the last one: given the state $(o,n)\in\{0,1\}^2$ of the question, the expectations of the two factors are $o$ and $n$ respectively; by independence, the product has expectation $on$. ∎

**(b)** The assumption of "uniform, independent guessing" can be wrong: if one broken model always answers "yes" and the other always "no", then on a two-option question the product in (a) equals a spurious 1.
With the true probabilities, the Fréchet bound gives $\Pr(\text{sufficient and necessary})\le\min(\mathrm{Suf},\mathrm{Nec})$. Therefore $G=\min(\mathrm{PNS},\mathrm{Suf},\mathrm{Nec})$ does not change the correct value in (a) and removes this spurious case:
if the answers are balanced, a model that always says "yes" has $\mathrm{Suf}=0$. ∎

## 5. Why no multiple-testing correction is needed

Claim "there is a core" when *every* skill $t$ has a lower bound at level $\alpha$ greater than 0. The probability of a false claim is at most $\alpha$.

*Proof.* If the claim is false, then there is a $t^*$ with true effect $\le0$. The claim requires the test for $t^*$ to reject, and that probability is $\le\alpha$. ∎
(This is the familiar intersection-union test. Here $\alpha$ is the approximate level of the bootstrap. The randomness comes from the questions and the random sets; a single selection of K and a single model are fixed.)

## 6. A network with no shared part has a non-positive RCI

Suppose that for a skill $t$, the set $K_{-t}$, chosen with $t$ held out, contains no neuron that affects $t$. Then $\mathrm{Nec}_t(K_{-t})=0$, so $G_t(K_{-t})\le0$. If in addition $G_t(R)\ge0$ on average over the random sets, then $\mathrm{RCI}\le0$.

*Proof.* Removing $K_{-t}$ does not change any answer for $t$, so $W=1$ on every question the original model gets right. ∎

The converse is **not true**: RCI ≤ 0 can be caused by a poor way of finding K, not by the model having no core. On small networks, κ with `min` misses the true core in 7/10 seeds (seeds 10–19; on seeds 20–29 it is 4/10), although the index correctly recognises the planted core in 10/10.

## 7. Why κ must not add up signed scores

$\hat C(i|S)$ can be exactly right for each neuron and the summed score still be arbitrarily wrong when the whole group is removed.

*Counterexample.* The output is a normal distribution with variance 1 and mean $\sum_jc_js_j$, so $\varphi(s)=\tfrac12(\sum_jc_js_j)^2$. Let $c_0=1$, $S=\{0\}$, and $n$ other neurons have $c_i=-1$.
Each neuron has $\hat C=C=-1+\tfrac12=-\tfrac12$: removing any one of them alone brings the model closer to the original. Removing all $n$ changes $\varphi$ by $\tfrac12(n-1)^2-\tfrac12$. With $n=10$, the summed score is $-5$ while the actual value is $+40$. ∎

This is what happened on Granite: signed κ correctly picked neurons that are "beneficial to remove", removed 12% at once, and the KL on the calibration questions themselves rose from 0 to 85.

**The fix.** Let $g_{iq}=\partial_i\varphi_q(s_S)$ be the derivative on question $q$. For every group $B$:
$$\mathbb E_q\Big|\sum_{i\in B}g_{iq}\Big|\le\sum_{i\in B}\mathbb E_q|g_{iq}| .$$
*Proof.* The triangle inequality on each question. ∎

The final version of κ uses $\mathbb E_q|g_{iq}|$ instead of $\mathbb E_q\,g_{iq}$. Removing the group with the smallest summed score minimises an upper bound on the first-order change on each question, so a benefit on one question cannot hide harm on another.
The inequality does **not** bound the second-order part between neurons in the same group. So one must still remove a little at a time and rescore. Nor does it guarantee that κ finds a better core than other methods; that is an empirical question.

## 8. The "specific to reasoning" condition

The final claim additionally requires $G_t(K_{-t})-G_{\text{knowledge}}(K_{-t})>0$ for every $t$, and that the old knowledge check raises no alarm.
Proposition 5 still holds, because the claim is still an intersection of tests; adding conditions only makes the claim rarer.

This condition only says that K keeps the skills more than it keeps **the kind of knowledge that was measured**. It does not prove that K is the reasoning part. On the 10 small networks that have only a general shared part, this condition alone rejects only 3; the full set of conditions rejects 9.

## Numerical checks

- The engine's derivatives versus central differences, 64-bit, with 40% of neurons removed: the error falls 100-fold when the step is reduced 10-fold (dense 1.6e-3 → 1.6e-5; MoE 9.2e-5 → 9.2e-7). `tests/check_flow.py`
- The "always yes / always no" example in 4(b) and proposition 5: `tests/test_rci.py`
