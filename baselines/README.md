# Baselines: 5 published ways to train when to call a tool

Every row runs `testbed/grpo.py` from the same two supervised starts (1,000 SFT steps, 50% tool-call examples): the masked start (`--sft_known 0.5 --sft_mask 1`), which answers alone only where a < 50 but calls at one rate everywhere, and the selective start (`--sft_known 0.5`, the SMART-style start of Qian et al. 2025, arXiv:2502.11435), which already calls less where a < 50. GRPO with 16 prompts by 8 answers, PPO clip 0.2, Adam at learning rate 3e-4, 100 steps. Call rates by half and value = pass − 0.3 × call rate on 500 report problems with 4 samples each.

| # | Method | Source | Flags | masked: call a<50 / a≥50 / value | selective: call a<50 / a≥50 / value |
|---|---|---|---|---|---|
| 1 | Outcome reward, no cost (ToRL) | Li et al. 2025, arXiv:2503.23383 | `--tool_cost 0` | 0.972 / 0.971 / 0.693 | 0.956 / 0.999 / 0.700 |
| 2 | Per-call cost (OTC) | Wang et al. 2025, arXiv:2504.14870 | `--tool_cost 0.3` | 0.957 / 0.963 / 0.691 | 0.037 / 0.998 / 0.773 |
| 3 | Need-aware cost from tool-free answers (AKBE) | Chen et al. 2026, arXiv:2605.26952 | `--tool_cost 0.3 --need_aware 4` | 0.973 / 0.972 / 0.689 | 0.090 / 0.999 / 0.773 |
| 4 | Tool-free answers in the group + need-aware cost (EAPO) | Chen et al. 2026, arXiv:2606.02132 | `--tool_cost 0.3 --need_aware 4 --nc_group 2` | 0.994 / 0.992 / 0.695 | 0.138 / 1.000 / 0.751 |
| 5 | Call only where it helps (Toolformer criterion, fixed rule) | Schick et al. 2023, arXiv:2302.04761 | value from forced pass rates (`value_oracle`) | - / - / 0.819 | - / - / 0.821 |

Extra rows: tool-free answers only (`--nc_group 2`) 0.992 / 0.990 / 0.694 and 0.149 / 1.000 / 0.754; the fixed rule "call where a ≥ 50" scores 0.795 and 0.777, and "always call" 0.699 and 0.699. Rows 3 and 4 are the simplest form of each method on this task, without EAPO's difficulty-aware shaping. Tags in `runs/new.jsonl`: `s1000-f0.5-k0.5m-lr0.0003-c0.3[-na|-nc|-nanc]` and the same with `k0.5`.
