# Open questions

Each run takes 6.5-10 s on one CPU thread. Base command: `python3 testbed/grpo.py --tool 1 --sft 1000 --sft_tool_frac 0.5 --sft_known 0.5 --sft_mask 1 --lr 3e-4 --tool_cost 0.3 --neval 500 --keval 4 --tag NAME --out runs/ideas.jsonl`.

1. **Does the one selective run grow?** Tool-free answers at learning rate 1e-3, cost 0.5 reached selectivity 0.82 from the masked start: rerun with `--nc_group 2 --lr 1e-3 --tool_cost 0.5 --steps 300` from all four masked starts; does it appear in more than 1 of 4?
2. **Longer RL.** `--steps 500` with the per-call cost at 0.3 and 0.5 from the masked start: does selectivity appear late, or does the policy stay at calling almost everywhere?
3. **A cost schedule.** Start at cost 0.5 and lower it to 0.1 during RL: does a selective habit learned at a high cost survive the low cost that erases it from the start (selectivity 0.17 at 0.1)?
4. **A tool that is sometimes wrong.** `--tool_err 0.2` on the uniform start: the gain from calling shrinks; does the flip cost move to the new mean gain?
5. **Per-segment credit.** Add a critic that predicts the tool-free pass rate from the prompt and use it as the cost weight (CARL style, Kumar et al. 2026): does a learned need estimate create selectivity where the sampled one (`--need_aware 4`) does not?
6. **Bigger model.** `--d 128 --layers 4` on the masked start: is the failure to learn the a ≥ 50 rule a capacity limit or a property of the cost?
