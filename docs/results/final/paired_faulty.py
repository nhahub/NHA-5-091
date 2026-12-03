import json, sys, collections, random
rows = [json.loads(l) for l in open(sys.argv[1])]
faulty = [r for r in rows if r["variant"] in ("V1", "V2")]
def per_inst(rs, f):
    d = collections.defaultdict(list)
    for r in rs: d[(r["instance_id"], r["config_id"])].append(f(r))
    return {k: sum(v) / len(v) for k, v in d.items()}
bad = per_inst(faulty, lambda r: bool(r["accepted"] and r["invalid"]))
insts = sorted({i for i, _ in bad})
rng = random.Random(0)
def ci(diffs):
    m = sum(diffs) / len(diffs); bs = []
    for _ in range(2000):
        s = [rng.choice(diffs) for _ in diffs]; bs.append(sum(s) / len(s))
    bs.sort(); return m, bs[49], bs[1949]
print("share of runs ending with an accepted invalid model, faulty instances:")
for c in ["C0", "C0g", "C1", "C2", "C3", "C4", "C5"]:
    v = [bad[(i, c)] for i in insts if (i, c) in bad]
    print(f"  {c}: {sum(v)/len(v):.3f} ({len(v)} instances)")
print("paired differences (95% bootstrap over instances):")
for a, b in [("C3","C2"),("C4","C3"),("C4","C2"),("C5","C2"),("C4","C5"),("C0g","C0")]:
    d = [bad[(i, a)] - bad[(i, b)] for i in insts if (i, a) in bad and (i, b) in bad]
    m, lo, hi = ci(d)
    eff = "effect" if hi < 0 or lo > 0 else "no detectable difference"
    print(f"  {a}-{b}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}] n={len(d)}  {eff}")
