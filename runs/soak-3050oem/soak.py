"""One hour at a memory clock offset on nvidia_rs, as the rig would serve, checked byte for byte.
    python3 soak.py RIG_DIR OUT_DIR OFFSET MINUTES
One llama-server with the rig's serving flags at -c 8192 --parallel 1, the exact Q4_0 drafter at 2 tokens and
--backend-sampling. Six prompts, greedy, 256 tokens, prompt cache off. A pass at offset 0 gives the reference
text; then the offset is set and passes repeat for MINUTES, each response compared with the reference; then
offset 0 again for one final pass. nvidia-smi logs clocks at 1 Hz. Writes passes.jsonl (one line per response),
summary.json, clocks.csv, server.log. A changed response or a new kernel Xid/fault line is recorded, and the
soak carries on so the count covers the whole hour."""
import hashlib, json, os, re, signal, subprocess, sys, time, urllib.request

RIG, OUT, OFFSET, MINUTES = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
PARAM = "/sys/module/nvidia_rs/parameters/mem_clk_offset_mhz"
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
    subprocess.run(["sudo", "tee", PARAM], input=f"{mhz}\n", text=True, check=True, capture_output=True)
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


out = open(os.path.join(OUT, "passes.jsonl"), "a")


def one_pass(label, n, ref):
    bad = 0
    for name, prompt in PROMPTS.items():
        d = post({"messages": [{"role": "user", "content": prompt}], "max_tokens": 256, "temperature": 0, "cache_prompt": False})
        sha = hashlib.sha256(d["choices"][0]["message"]["content"].encode()).hexdigest()[:16]
        if ref is not None and name not in ref:
            ref[name] = sha
        same = ref is None or ref.get(name) == sha
        bad += not same
        out.write(json.dumps({"phase": label, "pass": n, "prompt": name, "t": round(time.time(), 1),
                              "decode_tps": d["timings"]["predicted_per_second"], "sha": sha, "same_as_ref": same}) + "\n")
        out.flush()
    return bad


set_offset(0)
errors_before = len(kernel_errors())
mon = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,pstate,clocks.sm,clocks.mem,power.draw,temperature.gpu",
                        "--format=csv", "-l", "1"], stdout=open(os.path.join(OUT, "clocks.csv"), "w"))
cmd = [env["LLAMA_SERVER_BIN"], "-m", env["MODEL_PATH"], "--host", "127.0.0.1", "--port", "8099", "-ngl", "99",
       "-c", "8192", "-ctk", "f16", "-ctv", "f16", "-fa", "1", "-t", "6", "-tb", "12", "--parallel", "1",
       "--reasoning", "off", "-ot", env["OVERRIDE_TENSORS"], "--backend-sampling",
       "-md", env["SPEC_DRAFT_MODEL"], "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "-ngld", "99"]
srv = subprocess.Popen(cmd, stdout=open(os.path.join(OUT, "server.log"), "w"), stderr=subprocess.STDOUT)
summary = {"offset": OFFSET, "minutes": MINUTES}
try:
    for _ in range(180):
        try:
            urllib.request.urlopen("http://127.0.0.1:8099/health", timeout=2); break
        except Exception:
            time.sleep(1)
    post({"messages": [{"role": "user", "content": "Hello"}], "max_tokens": 16})
    ref = {}
    one_pass("ref0", 0, ref)
    set_offset(OFFSET)
    summary["max_mem_at_offset"] = smi("clocks.max.mem")
    t_end = time.time() + 60 * MINUTES
    n, bad, responses = 0, 0, 0
    while time.time() < t_end:
        n += 1
        bad += one_pass("soak", n, ref)
        responses += len(PROMPTS)
        print(f"pass {n} changed so far {bad}/{responses}", flush=True)
    summary.update({"passes": n, "responses": responses, "changed": bad})
    set_offset(0)
    summary["changed_after_reset"] = one_pass("final0", 0, ref)
except Exception as e:
    summary["error"] = repr(e)
finally:
    set_offset(0)
    srv.send_signal(signal.SIGTERM)
    try:
        srv.wait(timeout=30)
    except subprocess.TimeoutExpired:
        srv.kill()
    mon.terminate(); mon.wait()
summary["new_kernel_errors"] = kernel_errors()[errors_before:][:10]
json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
print(json.dumps(summary))
