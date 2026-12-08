<!-- starter-top:start -->
# A Tool-Call Cost Keeps but Does Not Create Selective Tool Use

**Paper starter** · Tool-use RL (agents) · no GPU needed · reproduce check: 12 runs of about 10 s each on a laptop CPU

![Main result](figs/fig1_main.png)

**Question:** Does RL with a cost per tool call teach a policy which problems need the tool, or does it only move one global call rate?

**Result:** The cost keeps and sharpens per-problem selectivity that the supervised start already has (cost 0.3: call rates 0.13 where the model can answer alone against 1.00 where it cannot), but from starts without it the policy ends calling on all or no problems (39 of 48 runs) or calls almost everywhere (selectivity below 0.08 in 118 of 119 runs, also with need-aware costs and tool-free answers in the group).

[Read the paper (PDF)](PAPER.pdf) · [Next experiments](direction/IDEAS.md) · [Closest papers](direction/LITERATURE.md) · [Baselines](baselines/README.md)

## Take this starter

Click **Fork** at the top right. The copy is yours to run, change and write up. [See who else is working on it](https://github.com/vukrosic/tool-call-cost-conf-starter/forks).

## Start in 60 seconds

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/vukrosic/tool-call-cost-conf-starter?quickstart=1)

This opens the repo in your browser with everything installed. Then run `./reproduce.sh` in the terminal.

On your own computer:

```bash
git clone https://github.com/vukrosic/tool-call-cost-conf-starter
cd tool-call-cost-conf-starter
pip install -r requirements.txt
./reproduce.sh
```

## Your first experiment

Each run takes 6.5-10 s on one CPU thread. Base command: `python3 testbed/grpo.py --tool 1 --sft 1000 --sft_tool_frac 0.5 --sft_known 0.5 --sft_mask 1 --lr 3e-4 --tool_cost 0.3 --neval 500 --keval 4 --tag NAME --out runs/ideas.jsonl`.

**Does the one selective run grow?** Tool-free answers at learning rate 1e-3, cost 0.5 reached selectivity 0.82 from the masked start: rerun with `--nc_group 2 --lr 1e-3 --tool_cost 0.5 --steps 300` from all four masked starts; does it appear in more than 1 of 4?

Write down which result you expect before you run it. More questions: [direction/IDEAS.md](direction/IDEAS.md).

## Paste this into your AI

```text
I am working on the research starter in this repo: "A Tool-Call Cost Keeps but Does Not Create Selective Tool Use".
1. Read README.md, PAPER.md, direction/DIRECTION.md and direction/IDEAS.md.
2. Run ./reproduce.sh and check that every run matches its expected result. If one does not, stop and tell me.
3. Explain the main result to me in 3 plain sentences and show the main table.
4. Take question 1 from direction/IDEAS.md. Before running anything, write down which result would support it and which would reject it.
5. Run it on CPU, each run 10 seconds or less. Save the rows to runs/ideas.jsonl. Do not change the settings that grid.jsonl uses.
6. Show me the new numbers next to the paper's numbers in one table, and tell me in one sentence what we learned.
```

## About this starter

<!-- starter-top:end -->
An 84k-parameter transformer learns two-digit addition with a calculator tool by GRPO, with a reward minus a per-call cost (0-0.5), from supervised starts that do or do not already call less where they can answer alone. From a start that calls at one rate everywhere, the cost flips the policy to calling on all or no problems. When only problems with a ≥ 50 need the tool and the start can already answer alone below 50, neither a per-call cost (OTC), a need-aware cost (AKBE), tool-free answers in the group (EAPO) nor both make the call rate follow that rule in 118 of 119 runs. From a start that is already selective, cost 0.3 keeps and sharpens the selectivity, and costs of 0.1 or less erase it. Paper: `PAPER.pdf` (source `PAPER.md`).

Simple one sentence explanation: charging a small agent for each tool call makes it call less everywhere or keeps a habit it already had of calling only when needed, but it does not teach that habit.

| Path | What it is |
|---|---|
| `testbed/game.py` | Two-digit addition prompts, tokens, tool layout (decision token C/N, 4-token slot with the calculator's answer, final answer) and exact-match reward. |
| `testbed/grpo.py` | Small transformer, cached supervised start (`--sft` steps, `--sft_tool_frac` share of call examples, `--sft_known 0.5` selective start, `--sft_mask 1` masked start), GRPO with PPO clip; `--tool_cost` per-call cost, `--need_aware N` cost scaled by the tool-free pass rate from N forced no-call answers, `--nc_group N` last N answers of each group forced to no call. One JSON row per run with pass and call rates by region (`call_known` a < 50, `call_unknown` a ≥ 50), forced-call and forced-no-call pass rates, values of fixed rules and timings; fields ending in 0 are before RL. |
| `runs/new.jsonl` | All 264 runs (4 over 10 s are dropped by the analysis), listed in `runs/jobs1.jsonl` (uniform and selective starts), `runs/jobs2.jsonl` (masked starts) and `runs/jobs3.jsonl` (need-aware and tool-free arms). `runs/over10.jsonl` holds the first attempts of 68 runs that took over 10 s when run two at a time; they were rerun one at a time. `runs/warm*.jsonl` are checkpoint warm-up runs, not used. |
| `runs/summary.json` | Every number in the paper, written by `analysis/summary.py`. |
| `analysis/` | `run_many.py` (runs a job list), `summary.py`, `figs.py` (Figures 1-2), `make_grid.py`, `check_repro.py`. |
| `baselines/README.md` | The 5 published methods and their scores. |
| `direction/` | `DIRECTION.md`, `IDEAS.md` (next runs with commands), `LITERATURE.md` (closest papers). |
| `reproduce.sh` | Reruns the 12 runs of `grid.jsonl` and checks each pass rate. |

```bash
pip install -r requirements.txt
./reproduce.sh                                    # 12 runs, about 1 min (first run builds the supervised checkpoints)
python3 analysis/run_many.py runs/jobs1.jsonl runs/new.jsonl --procs 1   # likewise jobs2, jobs3; about 45 min in all
python3 analysis/summary.py && python3 analysis/figs.py
python3 paper/build_pdf.py "$PWD"                 # PAPER.md -> PAPER.pdf
```

Small scale: 84k parameters, 2-digit sums, a calculator that is always right, 500 report problems with 4 samples per run, one CPU thread per run.

<!-- starter-footer:start -->

## Talk to others working on it

- Free AI researcher Discord: https://discord.gg/6AbXGpKTwN
- AI Research School on Skool: https://www.skool.com/become-ai-researcher-2669

<!-- starter-footer:end -->
