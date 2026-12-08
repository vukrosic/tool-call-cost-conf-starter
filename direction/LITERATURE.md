# Closest published work

Closest paper: Chen et al. 2026, arXiv id: 2606.02132 (Learning When Not to Act: Mitigating Tool Abuse in Agentic Reinforcement Learning): EAPO adds tool-free trajectories to the GRPO group with difficulty-aware shaping, and argues that uniform tool-call penalties suppress useful exploration; it reports fewer calls at equal or better accuracy on agent benchmarks.

Gap this starter takes: Chen et al. 2026 (arXiv 2605.26952, AKBE, need-aware cost from tool-free rollouts), Wang et al. 2025 (arXiv 2504.14870, OTC, per-call cost), Qian et al. 2025 (arXiv 2502.11435, SMART, selective supervised data), Li et al. 2025 (arXiv 2503.23383, ToRL), Qian et al. 2025 (arXiv 2504.13958, ToolRL), Zeng et al. 2026 (arXiv 2604.19749, tool-overuse illusion) and Kumar et al. 2026 (arXiv 2605.27788, CARL) report call counts and accuracy after training from one start. None separates whether the cost creates per-problem selectivity or only keeps what the supervised start already had, by varying the start's selectivity while holding the need for the tool fixed and learnable.

Verdict: PARTLY KNOWN. That uniform penalties lower calls indiscriminately is claimed by EAPO and AKBE; that need-aware costs and tool-free answers also fail to create selectivity from a non-selective start, and that the cost only keeps a selective start above a threshold, are not reported.
