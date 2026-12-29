"""Stock NVIDIA driver, --backend-sampling, memory offset through NVML; greedy output checked byte for byte.
    python3 stocksoak.py speed RIG_DIR OUT_DIR             plain and drafter at offsets 0 2000 0, 3 reps, medians
    python3 stocksoak.py soak  RIG_DIR OUT_DIR OFFSET MIN  reference at offset 0, MIN minutes at OFFSET, final pass at 0
Six prompts, 256 tokens, prompt cache off, -c 8192 --parallel 1. The full text of every reference and every
changed response goes to texts.jsonl. A changed response or a new Xid/fault line is recorded and the run goes on."""
import collections, hashlib, json, math, os, re, signal, statistics, subprocess, sys, time, urllib.request

MODE, RIG, OUT = sys.argv[1:4]
HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(OUT, exist_ok=True)
env = {}
for line in open(os.path.join(RIG, "tpu.env")):
    line = line.strip()
    if line and not line.startswith("#") and "=" in line:
        k, v = line.split("=", 1)
        env[k] = v.strip('"')
PROMPTS = {
    "code": "Write a Python function that checks whether a number is prime, with a docstring and two doctests.",
    "chat": "I just moved to a new city and feel a bit lonely. Any advice?",
    "story": "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "explain": "Explain how a refrigerator works to a ten-year-old.",
    "facts": "List the planets of the solar system with one fact about each.",
    "summary": "Summarize the causes of the French Revolution in one paragraph.",
}


def set_offset(mhz):
    r = subprocess.run(["sudo", "python3", os.path.join(HERE, "nvml-mem.py"), "set", str(mhz)], capture_output=True, text=True)
    print("nvml", mhz, r.stdout.replace("\n", " | "), r.stderr, flush=True)
    if r.returncode or "Success" not in r.stdout:
        raise RuntimeError("offset not set")
    time.sleep(2)


def kernel_errors():
    log = subprocess.run(["sudo", "dmesg"], capture_output=True, text=True).stdout
    return [l for l in log.splitlines() if re.search(r"\b(xid|fault)\b", l, re.I)]


def smi(q):
    return subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()


def post(body):
    req = urllib.request.Request("http://127.0.0.1:8099/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=300))


def start(tag, drafter):
    cmd = [env["LLAMA_SERVER_BIN"], "-m", env["MODEL_PATH"], "--host", "127.0.0.1", "--port", "8099", "-ngl", "99",
           "-c", "8192", "-ctk", "f16", "-ctv", "f16", "-fa", "1", "-t", "6", "-tb", "12", "--parallel", "1",
           "--reasoning", "off", "-ot", env["OVERRIDE_TENSORS"], "--backend-sampling"]
    if drafter:
        cmd += ["-md", env["SPEC_DRAFT_MODEL"], "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "-ngld", "99"]
    srv = subprocess.Popen(cmd, stdout=open(os.path.join(OUT, f"server-{tag}.log"), "w"), stderr=subprocess.STDOUT)
    for _ in range(180):
        if srv.poll() is not None:
            raise RuntimeError("server exited")
        try:
            urllib.request.urlopen("http://127.0.0.1:8099/health", timeout=2)
            break
        except Exception:
            time.sleep(1)
    post({"messages": [{"role": "user", "content": "Hello"}], "max_tokens": 16})
    return srv


def stop(srv):
    srv.send_signal(signal.SIGTERM)
    try:
        srv.wait(timeout=30)
    except subprocess.TimeoutExpired:
        srv.kill()
        srv.wait()


out = open(os.path.join(OUT, "passes.jsonl"), "w")
texts = open(os.path.join(OUT, "texts.jsonl"), "w")


def one_pass(label, n, ref):
    rows = []
    for name, prompt in PROMPTS.items():
        d = post({"messages": [{"role": "user", "content": prompt}], "max_tokens": 256, "temperature": 0, "cache_prompt": False})
        text = d["choices"][0]["message"]["content"]
        sha = hashlib.sha256(text.encode()).hexdigest()[:16]
        new = name not in ref
        if new:
            ref[name] = sha
        same = ref[name] == sha
        row = {"phase": label, "pass": n, "prompt": name, "t": round(time.time(), 1),
               "decode_tps": d["timings"]["predicted_per_second"], "sha": sha, "same_as_ref": same}
        rows.append(row)
        out.write(json.dumps(row) + "\n"); out.flush()
        if new or not same:
            texts.write(json.dumps({**row, "is_ref": new, "text": text}) + "\n"); texts.flush()
    return rows


def geo(rows):
    by = collections.defaultdict(list)
    for r in rows:
        by[r["prompt"]].append(r["decode_tps"])
    return round(math.exp(statistics.mean(math.log(statistics.median(v)) for v in by.values())), 2)


changed = lambda rows: sum(not r["same_as_ref"] for r in rows)
summary = {"mode": MODE, "driver": smi("driver_version"), "started": time.strftime("%FT%T%z")}
errors_before = kernel_errors()
srv = None
mon = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,pstate,clocks.sm,clocks.mem,power.draw,temperature.gpu",
                        "--format=csv", "-l", "1"], stdout=open(os.path.join(OUT, "clocks.csv"), "w"))
try:
    set_offset(0)
    if MODE == "speed":
        summary["arms"] = []
        for drafter in (False, True):
            tag = "drafter" if drafter else "plain"
            srv = start(tag, drafter)
            ref = {}
            for i, off in enumerate((0, 2000, 0)):
                set_offset(off)
                one_pass(f"{tag}-warm{i}", off, ref)
                rows = [r for k in range(3) for r in one_pass(f"{tag}-{i}", k, ref)]
                arm = {"arm": tag, "offset": off, "max_mem": smi("clocks.max.mem"), "tok_s": geo(rows),
                       "changed": changed(rows), "responses": len(rows)}
                summary["arms"].append(arm); print(json.dumps(arm), flush=True)
            stop(srv); srv = None
    else:
        off, minutes = int(sys.argv[4]), float(sys.argv[5])
        srv = start("soak", True)
        ref = {}
        summary.update({"offset": off, "minutes": minutes, "ref_changed": changed(one_pass("ref", 0, ref) + one_pass("ref", 1, ref))})
        set_offset(off)
        summary["max_mem_at_offset"] = smi("clocks.max.mem")
        t_end, n, rows = time.time() + 60 * minutes, 0, []
        while time.time() < t_end:
            n += 1
            rows += one_pass("soak", n, ref)
            print(f"pass {n} changed so far {changed(rows)}/{len(rows)}", flush=True)
            summary.update({"passes": n, "responses": len(rows), "changed": changed(rows), "tok_s": geo(rows)})
        set_offset(0)
        summary["changed_after_reset"] = changed(one_pass("final0", 0, ref))
except Exception as e:
    summary["error"] = repr(e)
finally:
    if srv:
        stop(srv)
    try:
        set_offset(0)
    except Exception as e:
        summary["reset_error"] = repr(e)
    mon.terminate(); mon.wait()
summary["new_kernel_errors"] = [l for l in kernel_errors() if l not in errors_before][:10]
json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
print(json.dumps(summary))
sys.exit("error" in summary)
