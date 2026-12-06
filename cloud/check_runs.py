"""One status line per live pod run; prefix ALERT when something needs action."""
import json, os, sys, time

RUNS = sys.argv[1:] or ["oct16", "oct8"]
alerts, lines = [], []
for pod in RUNS:
    d = f"runs/pods/{pod}"
    out = open(f"{d}.out").read() if os.path.exists(f"{d}.out") else ""
    tl = open(f"{d}/run/train.log", errors="ignore").read() if os.path.exists(f"{d}/run/train.log") else ""
    out = out[out.rfind("\nstarted"):] if "\nstarted" in out else out
    if "stopped " in out:
        lines.append(f"{pod}: STOPPED ({out.split('stopped ')[-1].splitlines()[0][:80]})"); continue
    if "Traceback" in tl or "Error" in tl.split("UserWarning")[-1][-3000:]:
        alerts.append(f"{pod}: error in train.log: {tl.strip().splitlines()[-1][:150]}"); continue
    p = f"{d}/run/log.jsonl"
    if not os.path.exists(p):
        age = time.time() - os.path.getmtime(f"{d}.out") if os.path.exists(f"{d}.out") else 0
        (alerts if age > 1500 else lines).append(f"{pod}: no log yet ({int(age)}s since launch output)"); continue
    R = [json.loads(l) for l in open(p)]
    T = [r for r in R if "loss" in r]; V = [r for r in R if "val" in r]
    if not T:
        lines.append(f"{pod}: no steps logged yet"); continue
    age = int(time.time() - os.path.getmtime(p)); l = T[-1]; w = T[-40:]
    gmax = max(x["gnorm"] for x in w); ml = sum(x["loss"] for x in w) / len(w)
    bad = []
    if age > 600: bad.append(f"log stale {age}s")
    if any(x["loss"] != x["loss"] for x in w): bad.append("NaN")
    gmed = sorted(x["gnorm"] for x in w)[len(w) // 2]
    if l["step"] > 3000 and gmax > 6 * gmed: bad.append(f"gnorm spike {gmax:.2f} (median {gmed:.2f})")
    if len(V) > 1 and V[-1]["val"] > V[-2]["val"] * 1.03: bad.append(f"val rose {V[-2]['val']:.4f}->{V[-1]['val']:.4f}")
    lr_val = l.get("lr", l.get("lr_scale", 0.0))
    lr_lbl = "lr" if "lr" in l else "lr_scale"
    s = f"{pod}: step {l['step']} loss {ml:.4f} gn {gmax:.3f} {lr_lbl} {lr_val:.3g} {l['s_per_step']:.2f}s/st"
    if V: s += f" val {V[-1]['val']:.4f}@{V[-1]['step']}"
    (alerts if bad else lines).append(("ALERT " + "; ".join(bad) + " | " if bad else "") + s)
for x in alerts + lines:
    print(x, flush=True)
