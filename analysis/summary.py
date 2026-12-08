"""All numbers in the paper, from runs/new.jsonl. Writes runs/summary.json.

    python3 analysis/summary.py

Starts (all with 500 or 1,000 SFT steps and 20% or 50% tool-call examples):
  uniform     no-call examples from every problem (k1.0)
  selective   no-call examples only where a < 50, so the start already calls less there (k0.5)
  masked      no-call examples from every problem, but answers trained only where a < 50 (k0.5m):
              the start calls at one rate everywhere while it can answer alone only where a < 50
Selectivity = call rate where a >= 50 minus call rate where a < 50 (only the first region needs the tool).
"""
import json, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = {}
for l in open(os.path.join(ROOT, "runs", "new.jsonl")):
    d = json.loads(l)
    if d["wall_s"] <= 10: D[d["tag"]] = d
SFT = (500, 1000); F = (0.2, 0.5); LR = (0.0003, 0.001); C = (0, 0.05, 0.1, 0.2, 0.3, 0.5)
r3 = lambda x: round(float(x), 3)
tag = lambda s, f, k, lr, c, arm="": f"s{s}-f{f}-{k}-lr{lr}-c{c}" + (f"-{arm}" if arm else "")
sel = lambda d: d["call_unknown"] - d["call_known"]
sel0 = lambda d: d["call_unknown0"] - d["call_known0"]
val = lambda d, c: d["pass"] - c * d["call_rate"]          # value of the trained policy at cost c


def known_rule(d, c):  # call only where a >= 50, with the trained model's forced pass rates
    return d["value_known_rule"] if d["args"]["tool_cost"] == c else None


out = {"runs": len(D), "wall_min": min(d["wall_s"] for d in D.values()), "wall_max": max(d["wall_s"] for d in D.values()),
       "over_10s_dropped": sum(1 for l in open(os.path.join(ROOT, "runs", "new.jsonl")) if json.loads(l)["wall_s"] > 10)}

# starts
st = {}
for k in ("k1.0", "k0.5", "k0.5m"):
    for s in SFT:
        for f in F:
            d = D[tag(s, f, k, 0.0003, 0)]
            e = {"pass0": d["pass0"], "call0": d["call_rate0"], "pass_call0": d["pass_force_call0"], "pass_nocall0": d["pass_force_nocall0"],
                 "gain0": r3(d["pass_force_call0"] - d["pass_force_nocall0"]), "call_need0_0": d["call_need00"], "call_easy0_0": d["call_easy00"]}
            if k != "k1.0": e.update(call_known0=d["call_known0"], call_unknown0=d["call_unknown0"], pn_known0=d["pn_known0"], pn_unknown0=d["pn_unknown0"], sel0=r3(sel0(d)))
            st[f"{k}-s{s}-f{f}"] = e
out["starts"] = st

# 1. uniform start: all or none
uni = [D[tag(s, f, "k1.0", lr, c)] for s in SFT for f in F for lr in LR for c in C]
out["uniform"] = {"runs": len(uni), "all_or_none": sum(d["call_rate"] < 0.05 or d["call_rate"] > 0.95 for d in uni),
                  "middle": [(d["tag"], d["call_rate"]) for d in uni if 0.05 <= d["call_rate"] <= 0.95],
                  "max_need_minus_easy": r3(max(abs(d["call_need0"] - d["call_easy0"]) for d in uni)),
                  "max_need_minus_easy_middle": r3(max([abs(d["call_need0"] - d["call_easy0"]) for d in uni if 0.05 <= d["call_rate"] <= 0.95] or [0]))}
flip = {}
for s in SFT:
    for f in F:
        for lr in LR:
            cs = [c for c in C if D[tag(s, f, "k1.0", lr, c)]["call_rate"] < 0.5]
            flip[f"s{s}-f{f}-lr{lr}"] = {"first_cost_calls_below_half": min(cs) if cs else None, "gain0": st[f"k1.0-s{s}-f{f}"]["gain0"],
                                       "calls": [D[tag(s, f, "k1.0", lr, c)]["call_rate"] for c in C]}
out["uniform_flip"] = flip
gap = [d["value_oracle"] - d["value_policy"] for d in uni if d["args"]["tool_cost"] > 0]
out["uniform_gap_to_oracle"] = {"mean": r3(np.mean(gap)), "min": r3(min(gap)), "max": r3(max(gap)), "of": len(gap)}

# 2. selective start: low cost erases, high cost sharpens
selr = {}
for lr in LR:
    for c in C:
        ds = [D[tag(s, f, "k0.5", lr, c)] for s in SFT for f in F]
        selr[f"lr{lr}-c{c}"] = {"sel0_mean": r3(np.mean([sel0(d) for d in ds])), "sel_mean": r3(np.mean([sel(d) for d in ds])),
                                "call_known_mean": r3(np.mean([d["call_known"] for d in ds])), "call_unknown_mean": r3(np.mean([d["call_unknown"] for d in ds])),
                                "policy_minus_rule": r3(np.mean([d["value_policy"] - d["value_known_rule"] for d in ds])),
                                "policy_minus_always": r3(np.mean([d["value_policy"] - d["value_always"] for d in ds])),
                                "policy_minus_oracle": r3(np.mean([d["value_policy"] - d["value_oracle"] for d in ds]))}
out["selective"] = selr

# 3. masked start: structured need, no selectivity at the start
mk = [D[tag(s, f, "k0.5m", lr, c)] for s in SFT for f in F for lr in LR for c in C]
out["masked"] = {"runs": len(mk), "sel0_range": [r3(min(sel0(d) for d in mk)), r3(max(sel0(d) for d in mk))],
                 "sel_range": [r3(min(sel(d) for d in mk)), r3(max(sel(d) for d in mk))],
                 "call_rate_min": min(d["call_rate"] for d in mk)}
mrule = {}
for c in (0.2, 0.3, 0.5):
    ds = [D[tag(s, f, "k0.5m", 0.0003, c)] for s in SFT for f in F]
    mrule[f"c{c}"] = {"policy": r3(np.mean([d["value_policy"] for d in ds])), "always": r3(np.mean([d["value_always"] for d in ds])),
                      "rule": r3(np.mean([d["value_known_rule"] for d in ds])), "oracle": r3(np.mean([d["value_oracle"] for d in ds])),
                      "s1000_policy": r3(np.mean([D[tag(1000, f, "k0.5m", 0.0003, c)]["value_policy"] for f in F])),
                      "s1000_rule": r3(np.mean([D[tag(1000, f, "k0.5m", 0.0003, c)]["value_known_rule"] for f in F]))}
out["masked_values_lr3e-4"] = mrule

# 4. need-aware cost (na), tool-free answers in the group (nc), both (nanc)
arms = {}
for arm in ("na", "nc", "nanc"):
    m = [D[t] for t in (tag(s, f, "k0.5m", lr, c, arm) for s in SFT for f in F for lr in LR for c in (0.2, 0.3, 0.5)) if t in D]
    sv = [D[t] for t in (tag(s, f, "k0.5", 0.0003, c, arm) for s in SFT for f in F for c in (0.05, 0.1, 0.2, 0.3)) if t in D]
    base = [D[tag(s, f, "k0.5", 0.0003, c)] for s in SFT for f in F for c in (0.05, 0.1, 0.2, 0.3)]
    arms[arm] = {"masked_runs": len(m), "masked_sel_range": [r3(min(sel(d) for d in m)), r3(max(sel(d) for d in m))] if m else None,
                 "masked_policy_minus_plain": r3(np.mean([d["value_policy"] - D[d["tag"].rsplit("-", 1)[0]]["value_policy"] for d in m])) if m else None,
                 "selective_runs": len(sv),
                 "selective_sel_mean": r3(np.mean([sel(d) for d in sv])) if sv else None, "selective_plain_sel_mean": r3(np.mean([sel(d) for d in base])),
                 "selective_sel_by_cost": {c: r3(np.mean([sel(D[tag(s, f, "k0.5", 0.0003, c, arm)]) for s in SFT for f in F if tag(s, f, "k0.5", 0.0003, c, arm) in D] or [np.nan])) for c in (0.05, 0.1, 0.2, 0.3)},
                 "selective_value_minus_plain": r3(np.mean([d["value_policy"] - D[d["tag"].rsplit("-", 1)[0]]["value_policy"] for d in sv])) if sv else None}
out["arms"] = arms
out["plain_selective_sel_by_cost"] = {c: r3(np.mean([sel(D[tag(s, f, "k0.5", 0.0003, c)]) for s in SFT for f in F])) for c in (0.05, 0.1, 0.2, 0.3)}

# 5. Table 1: SFT 1,000, 50% call examples, lr 3e-4, cost 0.3
T = {}
for name, arm, c in (("1. no cost", "", 0), ("2. call cost", "", 0.3), ("3. need-aware cost", "na", 0.3), ("4. tool-free answers + need-aware", "nanc", 0.3),
                     ("tool-free answers only", "nc", 0.3)):
    row = {}
    for k in ("k0.5m", "k0.5"):
        t = tag(1000, 0.5, k, 0.0003, c, arm)
        if t not in D: continue
        d = D[t]; row[k] = {"call_known": d["call_known"], "call_unknown": d["call_unknown"], "value_at_0.3": r3(val(d, 0.3))}
    T[name] = row
for k in ("k0.5m", "k0.5"):
    d = D[tag(1000, 0.5, k, 0.0003, 0.3)]
    T.setdefault("5. call only where it helps", {})[k] = {"value_at_0.3": d["value_oracle"]}
    T.setdefault("call where a >= 50", {})[k] = {"value_at_0.3": d["value_known_rule"]}
    T.setdefault("always call", {})[k] = {"value_at_0.3": d["value_always"]}
    T.setdefault("start", {})[k] = {"call_known": d["call_known0"], "call_unknown": d["call_unknown0"], "value_at_0.3": d["value_policy0"]}
out["table1"] = T
json.dump(out, open(os.path.join(ROOT, "runs", "summary.json"), "w"), indent=1)
if __name__ == "__main__": print(json.dumps(out, indent=1))
