# A Tool-Call Cost Keeps but Does Not Create Selective Tool Use

## Abstract

RL with a per-call cost is a common way to stop agents from overusing tools (OTC; AKBE, Chen et al. 2026a; EAPO, Chen et al. 2026b), but it is unclear whether the cost teaches which problems need the tool. We train an 84k-parameter transformer with GRPO on 2-digit addition with a calculator tool, from supervised starts that differ in whether they already call less where they can answer alone, over call costs 0-0.5 (260 runs of 6.5-10 s). From a start that calls at one rate everywhere, the policy ends calling on all or no problems in 39 of 48 runs. When only problems with a ≥ 50 need the tool and the start cannot yet tell, the call-rate gap between the halves stays below 0.08 in 48 of 48 runs; need-aware costs and tool-free answers in the group leave it below 0.05 in 70 of 71. From an already selective start, cost 0.3 sharpens it (call rates 0.13 against 1.00) and costs of 0.1 or less erase it. The cost keeps selectivity; it does not create it.

![](figs/fig1_main.png)

**Figure 1.** (a) Final call rate against call cost from four uniform starts (500 or 1,000 supervised steps, 20% or 50% tool-call examples), learning rate 3e-4. (b) Call rate where a ≥ 50 minus call rate where a < 50, from the selective starts (solid) and the masked starts (dashed); only a ≥ 50 needs the tool. (c) Reward minus cost per answer at the start with 1,000 steps and 50% call examples: RL from the selective and the masked start against always calling and calling only where a ≥ 50.

## 1 Introduction

Agents trained with RL to use tools call them more than needed (Qian et al. 2025a; Zeng et al. 2026). Tool-integrated RL often rewards only the final answer (ToRL, Li et al. 2025). OTC (Wang et al. 2025) adds a reward term that falls with the number of calls; AKBE (Chen et al. 2026a) compares each answer with the model's own tool-free answers and charges only calls that were not needed; and EAPO (Chen et al. 2026b) puts tool-free answers into the GRPO group and argues that a uniform penalty suppresses useful calls. SMART (Qian et al. 2025a) instead fine-tunes on data where calls appear only where the model lacks the knowledge. All these methods report fewer calls at equal accuracy on full-size benchmarks. They do not separate two things the cost could do: teach the policy which problems need the tool, or only push one global call rate down.

We separate them with supervised starts that do and do not already call selectively, in a testbed where one run takes under 10 s. Contributions. (1) From a start whose call rate does not depend on the problem, a call cost flips the policy to calling on all or no problems near the cost equal to the start's mean gain from calling, and the final call rate on problems the start could not solve alone differs from the rest by at most 0.097. (2) When the need is a simple rule (a ≥ 50) that the start can already answer by but does not call by, neither a per-call cost, a need-aware cost, tool-free answers in the group nor both make the call rate follow it in 118 of 119 runs. (3) A selective start stays selective only under a large cost: at cost 0.3 the policy matches the call-where-a ≥ 50 rule and beats always calling by 0.046, while costs of 0.1 or less and learning rate 1e-3 erase the selectivity.

## 2 Setup

Task (`testbed/game.py`): prompts "a+b=" with a, b below 100; reward 1 for the exact sum. Tool layout: after the prompt the model writes C (call) or N (no call); after C the environment writes the true sum into a 4-token slot, after N the slot stays blank; then the model writes its answer. Reward minus cost: r = 1[correct] − c·1[call], c = 0, 0.05, 0.1, 0.2, 0.3, 0.5. Model (`testbed/grpo.py`): a 2-layer transformer, width 64, 84k parameters. Supervised starts, 500 or 1,000 steps with 20% or 50% tool-call examples: uniform (no-call examples from every problem); selective (no-call examples only where a < 50, so the start already calls less there; as in SMART); masked (no-call examples from every problem, but for a ≥ 50 only the N token is trained, so the start answers alone only where a < 50 yet calls at one rate everywhere). The masked start calls on 0.14-0.59 of problems in both halves (gap −0.03 to 0.06) and solves alone 0.42-0.82 where a < 50 and 0.004-0.018 where a ≥ 50, so the need is structured and the policy can already compute it. RL: GRPO with 16 prompts by 8 answers, mean-centred advantage, PPO clip 0.2, one update per batch, Adam, 100 steps, learning rates 3e-4 and 1e-3. Need-aware cost (`--need_aware 4`): 4 forced no-call answers per prompt, not trained on, estimate its tool-free pass rate p, and the cost becomes c·p. Tool-free answers (`--nc_group 2`): the last 2 of the 8 answers are forced to N and trained on. Measures: pass rate and call rate on 500 report problems with 4 samples each (standard error about 0.01), selectivity = call rate where a ≥ 50 minus call rate where a < 50, value = pass − c·call rate, and fixed rules scored with the trained model's forced-call and forced-no-call pass rates: always call, call where a ≥ 50, and the per-problem best (call only where it helps). In total 264 runs; 4 took over 10 s and are dropped, leaving 260 runs of 6.5-10 s.

## 3 Results

| Method | Source | M: call a<50 | M: call a≥50 | M: value | S: call a<50 | S: call a≥50 | S: value |
|---|---|---|---|---|---|---|---|
| 1. No cost | Li et al. 2025 | 0.972 | 0.971 | 0.693 | 0.956 | 0.999 | 0.700 |
| 2. Per-call cost | Wang et al. 2025 | 0.957 | 0.963 | 0.691 | 0.037 | 0.998 | **0.773** |
| 3. Need-aware cost | Chen et al. 2026a | 0.973 | 0.972 | 0.689 | 0.090 | 0.999 | **0.773** |
| 4. Tool-free + need-aware | Chen et al. 2026b | 0.994 | 0.992 | **0.695** | 0.138 | 1.000 | 0.751 |
| 5. Call where it helps | Schick et al. 2023 | | | 0.819 | | | 0.821 |
| start | | 0.479 | 0.535 | 0.578 | 0.366 | 0.999 | 0.735 |
| tool-free only | | 0.992 | 0.990 | 0.694 | 0.149 | 1.000 | 0.754 |
| call where a ≥ 50 | | | | 0.795 | | | 0.777 |
| always call | | | | 0.699 | | | 0.699 |

**Table 1.** Call rates by half and value (pass − 0.3 × call rate) after RL with cost 0.3 at learning rate 3e-4, from the masked (M) and selective (S) starts with 1,000 supervised steps and 50% call examples; row 1 is trained without cost and scored at 0.3. Row 5 and the last two rows are fixed rules scored with the trained model's forced pass rates. Bold marks the best trained policy in each value column.

### 3.1 From a uniform start, the cost flips calls on or off for every problem

From the uniform starts the call rate barely depends on the problem: calling raises the pass rate by 0.10-0.31 on average, and problems the start fails alone are called at most 0.05 more often. Over 48 runs, 39 end with a call rate below 0.05 or above 0.95 (Figure 1a). At learning rate 3e-4 the call rate first drops below one half at cost 0.1, 0.2, 0.3 and 0.3 for starts whose mean gain from calling is 0.10, 0.26, 0.30 and 0.31; at 1e-3 it drops one grid step later. After RL, the call rate on problems the start could not solve alone differs from the rest by at most 0.097, including the 9 runs that end between 0.05 and 0.95, all at learning rate 3e-4 and at or just below the flip cost. Against the per-problem best rule, the trained policy loses 0.06 value on average (0.006-0.132, 40 runs with cost > 0).

### 3.2 A learnable need is not learned

The masked starts can answer alone where a < 50 and not where a ≥ 50, so calling only where a ≥ 50 is a one-comparison rule on the prompt. Over 48 runs with a per-call cost, selectivity ends between −0.003 and 0.076 and the call rate never falls below 0.57 (Figure 1b, dashed). The policy instead raises its tool-free accuracy and calls almost everywhere. At learning rate 3e-4 its value equals always calling within 0.011 at costs 0.2, 0.3 and 0.5, and at cost 0.5 it trails the call-where-a ≥ 50 rule by 0.10 (0.493 against 0.590; 0.497 against 0.692 at 1,000 supervised steps). The need-aware cost (23 runs) and tool-free answers together with it (24 runs) keep selectivity at or below 0.02 (Figure 2a). Tool-free answers alone keep it below 0.05 in 23 of 24 runs; the exception, at learning rate 1e-3, cost 0.5, 1,000 supervised steps and 50% calls, reaches 0.82 (call rates 0.18 and 1.00) and value 0.599, between always calling (0.491) and the rule (0.622).

### 3.3 An existing selectivity is kept only at a large cost

The selective starts call 0.10-0.42 where a < 50 and about 1.00 where a ≥ 50 (selectivity 0.74 on average). With no cost, RL raises the call rate where a < 50 to 0.96 and selectivity falls to 0.04. At learning rate 3e-4, mean selectivity after RL is 0.07, 0.17, 0.52, 0.87 and 0.98 at costs 0.05, 0.1, 0.2, 0.3 and 0.5 (Figure 1b, solid): the cost must exceed roughly the start's 0.26 average gain from calling where a < 50 before selectivity survives. At cost 0.3 the policy calls 0.13 where a < 50 and 1.00 where a ≥ 50, matches the call-where-a ≥ 50 rule within 0.006 and beats always calling by 0.046 (0.143 at cost 0.5). At learning rate 1e-3, selectivity is at most 0.003 up to cost 0.2. The need-aware cost and tool-free answers do not protect selectivity at small costs (0.07-0.12 at cost 0.1 against 0.17 without them) and change value by −0.006 to 0.000 (Figure 2b).

## 4 Related work

Toolformer (Schick et al. 2023) keeps a call only where it lowers the loss on the following tokens; we use the same criterion as the per-problem best rule. ToRL (Li et al. 2025) and ToolRL (Qian et al. 2025b) train tool use with outcome and format rewards. OTC (Wang et al. 2025) adds a reward term that shrinks with the number of calls. SMART (Qian et al. 2025a) builds supervised data in which the agent calls only where its own knowledge is missing. AKBE (Chen et al. 2026a) runs tool-free and tool-using rollouts side by side and charges a call by whether the tool-free path already succeeds; EAPO (Chen et al. 2026b) adds tool-free trajectories to the group with difficulty-aware shaping. Zeng et al. (2026) trace tool overuse to models misjudging their own knowledge and to outcome-only rewards, and rebalance the reward; CARL (Kumar et al. 2026) trains a critic that separates questions the model can answer alone and assigns credit to each tool-use segment. This starter separates whether such costs create or only keep per-problem selectivity, and finds that in this testbed they only keep it.

## 5 Limits and open questions

One task, an 84k-parameter model, a tool that is always right, 100 RL steps, one run per setting, and need-aware and tool-free arms reimplemented in their simplest form, without EAPO's difficulty-aware shaping. Differences of 0.01 are within one standard error; the selectivity gaps (0.08 against 0.87) are far larger. The exception in Section 3.2 suggests that tool-free answers can create selectivity with more steps or a larger learning rate; `direction/IDEAS.md` lists next runs: 500-step RL, tool-free answers at costs above 0.5, a tool that is sometimes wrong (`--tool_err`), a cost that grows during training, and a per-segment critic as in CARL.

## References

- Chen, D., Zong, Z., Ma, Z., Luo, L., Li, Y., Li, C., Chen, P., and Jiang, J. Efficient agentic reinforcement learning with on-policy intrinsic knowledge boundary enhancement. arXiv:2605.26952, 2026a.
- Chen, L., Tang, D., Shi, X., Chen, D., Liu, Q., Wu, S., and Wang, L. Learning when not to act: mitigating tool abuse in agentic reinforcement learning. arXiv:2606.02132, 2026b.
- Wang, H., Qian, C., Zhong, W., Chen, X., Qiu, J., Huang, S., Jin, B., Wang, M., and Wong, K.-F. Acting less is reasoning more! Teaching model to act efficiently. arXiv:2504.14870, 2025.
- Qian, C., Acikgoz, E. C., Wang, H., Chen, X., Sil, A., Hakkani-Tür, D., Tur, G., and Ji, H. SMART: self-aware agent for tool overuse mitigation. arXiv:2502.11435, 2025a.
- Qian, C., Acikgoz, E. C., He, Q., Wang, H., Chen, X., Hakkani-Tür, D., Tur, G., and Ji, H. ToolRL: reward is all tool learning needs. arXiv:2504.13958, 2025b.
- Li, X., Zou, H., and Liu, P. ToRL: scaling tool-integrated RL. arXiv:2503.23383, 2025.
- Schick, T., Dwivedi-Yu, J., Dessì, R., Raileanu, R., Lomeli, M., Zettlemoyer, L., Cancedda, N., and Scialom, T. Toolformer: language models can teach themselves to use tools. arXiv:2302.04761, 2023.
- Zeng, Y., You, S., Liu, Y., Du, Q., Ding, X., Hou, Y., Wang, Y., Ning, W., and Song, H. The tool-overuse illusion: why does LLM prefer external tools over internal knowledge? arXiv:2604.19749, 2026.
- Kumar, A., Wu, Z., and Suley, M. Knowing when to ask: segment-level credit assignment for LLM tool use. arXiv:2605.27788, 2026.

## Appendix A: Need-aware cost and tool-free answers

![](figs/fig2_arms.png)

**Figure 2.** Selectivity (call rate where a ≥ 50 minus call rate where a < 50) against call cost for the per-call cost, the need-aware cost, tool-free answers in the group, and both. (a) Masked starts, mean of 4 starts and 2 learning rates; the rise of tool-free answers at cost 0.5 is the single run in Section 3.2. (b) Selective starts at learning rate 3e-4, mean of 4 starts; the dotted line is the start's selectivity.
