"""Every derived figure in ARTICLE-2, computed from the raw runs.
    python3 runs/part2-summary/summarize.py > runs/part2-summary/summary.txt      (from the repository root)"""
import collections, csv, json, math, statistics as st
L = lambda f: [json.loads(l) for l in open("runs/" + f)]
geo = lambda v: math.exp(st.mean(math.log(x) for x in v))
def speed(rows):
    by = collections.defaultdict(list)
    for r in rows: by[r["prompt"]].append(r["decode_tps"])
    return geo([st.median(v) for v in by.values()])

print("## Accuracy with and without --backend-sampling, stock 615.78.08, per-question timings")
for t in ("gsm8k", "bfcl_simple"):
    d = {a: {r["id"]: r for r in L(f"accuracy-bs-3050oem/{t}-{a}.jsonl")} for a in ("nobs", "bs")}
    ids = sorted(d["bs"]); assert ids == sorted(d["nobs"])
    same = sum(d["bs"][i]["text"] == d["nobs"][i]["text"] and d["bs"][i].get("calls") == d["nobs"][i].get("calls") for i in ids)
    print(f"{t}: {len(ids)} questions, {same} identical answers")
    rate, secs = {}, {}
    for a in d:
        n = sum(d[a][i]["timings"]["predicted_n"] for i in ids); ms = sum(d[a][i]["timings"]["predicted_ms"] for i in ids)
        rate[a], secs[a] = 1000 * n / ms, sum(d[a][i]["seconds"] for i in ids)
        right = sum(d[a][i]["right"] for i in ids)
        print(f"  {a}: right {right} of {len(ids)} = {100*right/len(ids):.1f}%, {n} tokens, {rate[a]:.1f} tok/s, {secs[a]/60:.1f} minutes in requests")
    print(f"  bs / nobs: generation {rate['bs']/rate['nobs']:.3f}x, request time saved {100*(1-secs['bs']/secs['nobs']):.1f}%")
n = sum("backend sampling is not compatible with grammar" in l for l in open("runs/accuracy-bs-3050oem/server-bs.log"))
print(f"requests where llama-server logged 'backend sampling is not compatible with grammar, disabling': {n}")

print("\n## Memory offset through NVML on stock 615.78.08, no drafter, no --backend-sampling, greedy")
R = L("stock-nvml-memoc-3050oem/results.jsonl"); base = None
for k in range(len(R) // 24):
    s = R[24*k:24*k+24]; v = speed([r for r in s if r["mode"] == "greedy"]); base = base or v
    print(f"offset {s[0]['offset']}: {v:.1f} tok/s, {v/base:.3f}x, {sum(r['same_as_ref'] for r in s)} / {len(s)} identical")

print("\n## Memory offset with --backend-sampling on stock")
arms = json.load(open("runs/stock-soak-3050oem/speed/summary.json"))["arms"]; sp = {}
for tag in ("plain", "drafter"):
    z = [a["tok_s"] for a in arms if a["arm"] == tag and a["offset"] == 0]; o = [a["tok_s"] for a in arms if a["arm"] == tag and a["offset"] == 2000][0]
    sp[tag] = o; print(f"{tag}: offset 0 {z[0]:.1f} and {z[1]:.1f}, offset 2000 {o:.1f} tok/s, {o/st.mean(z):.3f}x")

print("\n## All settings against stock defaults measured in the same-boot comparison")
ab = {}
for name, arm in (("plain", "plain"), ("drafter", "draft")):
    ab[name] = st.mean(r["geo"] for d in ("1-stock", "3-stock") for r in L(f"deepdive-3050oem/ab/{d}/serve.jsonl") if r["arm"] == arm)
rs = {r["arm"]: r["geo"] for r in L("deepdive-3050oem/sampling/mem2000.out")}
rs = {"plain": rs["plain-bs-m2000"], "drafter": rs["n2-bs-m2000"]}
for t in ab:
    print(f"{t}: stock default {ab[t]:.1f}; stock + bs + 2000 {sp[t]:.1f} = {sp[t]/ab[t]:.3f}x; nvdriver P0 + bs + 2000 {rs[t]:.1f} = {rs[t]/ab[t]:.3f}x; nvdriver / stock {rs[t]/sp[t]:.3f}")

print("\n## Same-boot serving comparison, mean of two runs per driver")
sv = {(d, a): st.mean(r["geo"] for k in ks for r in L(f"deepdive-3050oem/ab/{k}/serve.jsonl") if r["arm"] == a)
      for d, ks in (("stock", ("1-stock", "3-stock")), ("nvdriver", ("2-rs", "4-rs"))) for a in ("plain", "plain-bs", "draft", "draft-bs")}
for d in ("stock", "nvdriver"):
    for a in ("plain", "draft"):
        print(f"{d} {a}: {sv[d, a]:.2f}, with bs {sv[d, a + '-bs']:.2f} tok/s, gain {sv[d, a + '-bs']/sv[d, a]:.3f}x = {sv[d, a + '-bs']/sv[d, a]:.2f}x")
print("against stock drafter default: " + ", ".join(f"{d} {a} {sv[d, a]/sv['stock', 'draft']:.3f}x" for d in ("stock", "nvdriver") for a in ("draft", "draft-bs")))
print("largest serving difference between drivers: %.2f%%" % max(100*abs(sv["nvdriver", a]/sv["stock", a]-1) for a in ("plain", "plain-bs", "draft", "draft-bs")))
print(f"all settings, drafter: stock {sp['drafter']/ab['drafter']:.2f}x, nvdriver {rs['drafter']/ab['drafter']:.2f}x")

print("\n## One-hour runs, drafter and --backend-sampling, greedy, six prompts")
for name, d in (("stock +0", "stock-soak-3050oem/soak-0"), ("stock +1000", "stock-soak-3050oem/soak-1000"), ("stock +2000", "stock-soak-3050oem/soak-2000"), ("nvdriver +2000", "soak-3050oem")):
    s = [r for r in L(d + "/passes.jsonl") if r["phase"] == "soak"]; bad = [r for r in s if not r["same_as_ref"]]
    c = []
    for r in list(csv.reader(open(f"runs/{d}/clocks.csv")))[1:]:
        if len(r) == 6 and float(r[4].split()[0]) > 70: c.append((r[1].strip(), int(r[3].split()[0]), float(r[4].split()[0]), int(r[5])))
    mem = collections.Counter(x[1] for x in c).most_common(1)[0][0]; ps = collections.Counter(x[0] for x in c).most_common(1)[0][0]
    print(f"{name}: {len(s)} responses, {len(bad)} changed, {speed(s):.1f} tok/s, {ps}, memory {mem} MHz, mean {st.mean(x[2] for x in c):.1f} W, max {max(x[3] for x in c)} C"
          + "".join(f"; changed: {r['prompt']} at minute {(r['t']-s[0]['t'])/60:.1f}" for r in bad))
