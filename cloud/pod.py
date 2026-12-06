"""Runpod pods for OctAR training (Runpod REST API v2).

  python cloud/pod.py launch NAME --hours 3            # create pod (4090 community by default)
  python cloud/pod.py setup NAME                       # push code, install deps, download the pack
  python cloud/pod.py train NAME -- <vm.train args>    # start training (nohup) on the pod
  python cloud/pod.py supervise NAME &                 # pull every minute; delete the pod when done
  python cloud/pod.py status | ssh NAME CMD | stop NAME

Safety: the pod self-terminates at 10x the planned hours (so a sleeping host
never loses a run); the supervisor deletes it as soon as training prints DONE and the
checkpoints are pulled, or at 1.5x the planned hours after a final pull. Spend is recorded in
runs/pods/ledger.json against VM_BUDGET. Keys come from the environment or VM_SECRETS and are never printed; the HF read
token goes to the pod over ssh stdin, not into the pod's environment.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SECRETS = Path(os.environ.get("VM_SECRETS", ROOT / ".secrets"))  # KEY=value lines: RUNPOD_API_KEY, HF_TOKEN_READ
PODS = ROOT / "runs" / "pods"
LEDGER = PODS / "ledger.json"
BUDGET_USD = float(os.environ.get("VM_BUDGET", 20))  # the supervisor stops every pod near this total
GUARD_FACTOR = 10            # pod self-termination at 10x planned hours
BUDGET_MARGIN = 0.40          # supervisor stops (after a final pull) this close to the budget
STOP_FACTOR = 1.5            # supervisor stops an unfinished run at 1.5x planned hours
IMAGE = "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404"
DATASET = os.environ.get("VM_DATASET", "hekec/voxel-grids")  # optional HF dataset holding data packs
PACK = os.environ.get("VM_PACK", "pack-0-3")  # pack-all = shards 00-08 (551k objects)
UA = "voxelmodel-pods/1.0"


def secret(name):
    if os.environ.get(name):
        return os.environ[name]
    if not SECRETS.exists():
        raise SystemExit(f"{name} missing from env and {SECRETS}")
    for raw in SECRETS.read_text().splitlines():
        if "=" in raw and not raw.strip().startswith("#"):
            k, v = raw.split("=", 1)
            if k.strip() == name:
                return v.strip().strip('"').strip("'")
    raise SystemExit(f"{name} missing from secrets file")


def rest(method, path, payload=None):
    req = urllib.request.Request("https://api.runpod.io/v2" + path, method=method,
                                 data=json.dumps(payload).encode() if payload is not None else None,
                                 headers={"Authorization": "Bearer " + secret("RUNPOD_API_KEY"),
                                          "Content-Type": "application/json", "User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            raw = r.read()
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"RunPod HTTP {e.code}: {e.read().decode(errors='ignore')[:300]}") from None


def graphql(q):
    req = urllib.request.Request("https://api.runpod.io/graphql?" + urllib.parse.urlencode({"api_key": secret("RUNPOD_API_KEY")}),
                                 data=json.dumps({"query": q}).encode(),
                                 headers={"Content-Type": "application/json", "User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as r:
        d = json.load(r)
    if d.get("errors"):
        raise RuntimeError(json.dumps(d["errors"])[:300])
    return d["data"]


def ledger():
    return json.loads(LEDGER.read_text()) if LEDGER.exists() else {"budget_usd": BUDGET_USD, "pods": []}


def ledger_update(fn):
    """Read-modify-write under an exclusive lock (pods launch in parallel)."""
    import fcntl
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with open(LEDGER.with_suffix(".lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        l = ledger()
        fn(l)
        save_ledger(l)


def save_ledger(l):
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    tmp = LEDGER.with_suffix(".tmp")
    tmp.write_text(json.dumps(l, indent=2))
    tmp.replace(LEDGER)


def spent(l=None, now=None):
    l, now = l or ledger(), now or time.time()
    return sum(((p.get("ended_at") or now) - p["started_at"]) / 3600 * p["usd_per_hour"] for p in l["pods"])


def sd(name):
    return PODS / name


def record(name):
    f = sd(name) / "pod.json"
    return json.loads(f.read_text()) if f.exists() else None


def live(name):
    r = record(name)
    if not r:
        return None, None
    try:
        return r, rest("GET", "/pods/" + r["id"])
    except RuntimeError as e:
        if "404" in str(e):
            return r, None
        raise


def ssh_base(name, pod):
    direct = ((pod.get("ssh") or {}).get("direct") or {})
    host, port = direct.get("host"), direct.get("port")
    if not host or not port:
        return None
    s = sd(name)
    return ["ssh", "-i", str(s / "ssh_key"), "-p", str(port), "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
            "-o", "StrictHostKeyChecking=accept-new", "-o", f"UserKnownHostsFile={s / 'known_hosts'}", f"root@{host}"]


# "GPU@CLOUD", tried in order: community first, then the cheapest secure cards
# Community-cloud pods only (cheaper than secure); launch() skips secure candidates.
GPU_ORDER = ["NVIDIA GeForce RTX 4090@COMMUNITY", "NVIDIA GeForce RTX 3090@COMMUNITY",
             "NVIDIA RTX A5000@COMMUNITY", "NVIDIA L4@COMMUNITY", "NVIDIA RTX A6000@COMMUNITY"]


def launch(name, hours, gpus, max_rate, default_cloud):
    s = sd(name)
    if (s / "pod.json").exists():
        raise SystemExit(f"{name} already has a pod")
    l = ledger()
    s.mkdir(parents=True, exist_ok=True)
    priv = s / "ssh_key"
    if not priv.exists():
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(priv)], check=True)
    pub = priv.with_suffix(".pub").read_text().strip()
    pod = gpu = rate = None
    tries = []  # a community host may have no public IP: try it up to 3 times, then the next GPU
    for cand in gpus:
        tries += [cand] * (3 if cand.upper().endswith("@COMMUNITY") else 1)
    for cand in tries:
        gpu, cloud = cand.split("@") if "@" in cand else (cand, default_cloud)
        if cloud.upper() != "COMMUNITY":
            print(f"skip {gpu} {cloud}: community pods only")
            continue
        cat = rest("GET", "/catalog/gpus/" + urllib.parse.quote(gpu) + "?include=AVAILABILITY&product=POD")
        rate = float((cat.get("price") or {}).get(cloud.lower()) or 99)
        if rate > max_rate:
            print(f"skip {gpu} {cloud}: ${rate}/h > ${max_rate}/h")
            continue
        if spent(l) + rate * hours > l["budget_usd"]:
            print(f"skip {gpu}: plan ${rate*hours:.2f} + spent ${spent(l):.2f} > budget ${l['budget_usd']}")
            continue
        started = time.time()
        deadline = started + hours * GUARD_FACTOR * 3600
        payload = make_payload(name, gpu, cloud, pub, deadline)
        for attempt in range(2):  # stock flickers; a refused create costs nothing
            try:
                pod = rest("POST", "/pods", payload)
                break
            except RuntimeError as e:
                print(f"{gpu} {cloud} ${rate}/h attempt {attempt+1}: {str(e)[30:110]}", flush=True)
                time.sleep(5)
        if not pod:
            continue
        actual = float(pod.get("cost") or rate)
        rec = dict(id=pod["id"], name=name, gpu=gpu, cloud=cloud, started_at=started, planned_hours=hours,
                   pack=PACK, guard_deadline=deadline, usd_per_hour=actual)
        (s / "pod.json").write_text(json.dumps(rec, indent=2))
        ledger_update(lambda L: L["pods"].append(dict(id=pod["id"], name=name, gpu=gpu, started_at=started,
                              usd_per_hour=actual + 40 * 0.10 / (30 * 24), planned_hours=hours)))
        if cloud.upper() == "COMMUNITY" and not has_direct_ssh(name):
            stop(name, "no public IP (proxy SSH only)")
            pod = None
            continue
        break
    if pod is None:
        raise SystemExit("no pod created on any candidate GPU")
    if actual > max_rate:
        stop(name, "price above max")
        raise SystemExit(f"actual ${actual}/h above max; deleted")
    print(json.dumps(dict(rec, spent_total=round(spent(), 3)), indent=2))


def has_direct_ssh(name, wait=360):
    """Community hosts can come up with proxy SSH only (no scp/rsync). Wait for ssh.direct."""
    t0 = time.time()
    while time.time() - t0 < wait:
        _, pod = live(name)
        if pod and ((pod.get("ssh") or {}).get("direct") or {}).get("host"):
            return True
        time.sleep(15)
    return False


def make_payload(name, gpu, cloud, pub, deadline):
    guard = ('import json,os,time,urllib.request,urllib.parse\n'
             'd=float(os.environ["VM_DEADLINE"]);p=os.environ["RUNPOD_POD_ID"];k=os.environ["RUNPOD_API_KEY"]\n'
             'while time.time()<d: time.sleep(30)\n'
             'while True:\n'
             ' try:\n'
             '  r=urllib.request.Request("https://api.runpod.io/v2/pods/"+p,method="DELETE",'
             'headers={"Authorization":"Bearer "+k,"User-Agent":"voxelmodel-guard/1.0"})\n'
             '  urllib.request.urlopen(r,timeout=20); break\n'
             ' except Exception:\n'
             '  try:\n'
             '   r=urllib.request.Request("https://api.runpod.io/graphql?"+urllib.parse.urlencode({"api_key":k}),'
             'data=json.dumps({"query":"mutation {podTerminate(input:{podId:%s})}"%json.dumps(p)}).encode(),'
             'headers={"Content-Type":"application/json","User-Agent":"voxelmodel-guard/1.0"})\n'
             '   res=json.load(urllib.request.urlopen(r,timeout=20))\n'
             '   if not res.get("errors"): break\n'
             '  except Exception: pass\n'
             '  time.sleep(20)\n')
    start = "\n".join([
        f"printf %s {shlex.quote(guard)} > /root/guard.py", "nohup python3 /root/guard.py >/root/guard.log 2>&1 &",
        "chown root:root /root; chmod 755 /root; mkdir -p /root/.ssh /run/sshd",
        'printf "%s\\n" "$SSH_PUBLIC_KEY" > /root/.ssh/authorized_keys',
        "chmod 700 /root/.ssh; chmod 600 /root/.ssh/authorized_keys",
        "which sshd >/dev/null 2>&1 || (apt-get update -qq; DEBIAN_FRONTEND=noninteractive apt-get install -y -qq openssh-server)",
        'printf "StrictModes no\\nPermitRootLogin prohibit-password\\nPubkeyAuthentication yes\\n" >> /etc/ssh/sshd_config',
        "ssh-keygen -A", "/usr/sbin/sshd -E /root/sshd.log",
        "(apt-get update -qq; DEBIAN_FRONTEND=noninteractive apt-get install -y -qq rsync) >/root/apt.log 2>&1 &",
        "sleep infinity"])
    return dict(name=f"voxelmodel-{name}", cloud=cloud,
                   gpu=dict(id=gpu, count=1, minRamPerGpu=15, minVcpuCountPerGpu=4),
                   image=IMAGE, disk=40, ports=["22/tcp"],
                   entrypoint=["/bin/bash", "-lc"], cmd=[start],
                   env={"SSH_PUBLIC_KEY": pub, "PUBLIC_KEY": pub, "VM_DEADLINE": str(deadline)})


def wait_ssh(name, timeout=900):
    t0 = time.time()
    while time.time() - t0 < timeout:
        r, pod = live(name)
        base = ssh_base(name, pod) if pod else None
        if base and subprocess.run(base + ["true"], capture_output=True).returncode == 0:
            return base
        time.sleep(10)
    raise SystemExit("pod not reachable over ssh")


def code_tgz(name="code"):
    out = PODS / f"code_{name}.tgz"  # one per pod: parallel setups must not swap tarballs
    PODS.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out, "w:gz") as t:
        for p in sorted((ROOT / "vm").glob("*.py")):
            t.add(p, arcname=f"vm/{p.name}")
        t.add(ROOT / "v1" / "caption_filter.py", arcname="v1/caption_filter.py")
        for p in sorted((ROOT / "data").glob("palette*.npy")):  # direct-token palettes (vm.voxtok)
            t.add(p, arcname=f"data/{p.name}")
        if os.environ.get("VM_SHIP"):  # prebuilt data shipped with the code (e.g. data/lowres tokens)
            skip = {s.strip() for s in os.environ.get("VM_SHIP_SKIP", "").split(",") if s.strip()}
            t.add(ROOT / os.environ["VM_SHIP"], arcname=os.environ["VM_SHIP"],
                  filter=(lambda ti: None if Path(ti.name).name in skip else ti) if skip else None)
        if os.environ.get("VM_INIT"):  # checkpoint to fine-tune from; train with --init init.pt
            t.add(os.environ["VM_INIT"], arcname="init.pt")
    return out


def setup(name):
    base = wait_ssh(name)
    cudacheck = ("python -c \"import torch; assert torch.cuda.is_available(), 'CUDA not usable on this host'; "
                 "torch.zeros(1).cuda(); print('cuda ok')\" || { echo CUDA_FAIL_$1; "
                 "python -c \"import ctypes; l=ctypes.CDLL('libcuda.so.1'); print('cuInit returned', l.cuInit(0))\"; "
                 "nvidia-smi -q | grep -iE 'xid|pending|retired|reset' | head; uptime; exit 1; }")
    # Check CUDA and host speed BEFORE uploading code.tgz so broken/throttled hosts fail in 3s, not 15m.
    preflight = f"""set -e
check() {{ {cudacheck}; }}
check early
python -c "import time, torch, numpy as np; t0=time.time(); x=np.arange(1000000,dtype=np.float32); [x.sum() for _ in range(50)]; cdt=time.time()-t0; a=torch.randn(2048,2048,device='cuda',dtype=torch.bfloat16); torch.cuda.synchronize(); t1=time.time(); [a@a for _ in range(50)]; torch.cuda.synchronize(); gdt=time.time()-t1; print('bench cpu=%.0fms gpu=%.0fms' % (cdt*1000, gdt*1000)); assert cdt < 3.0 and gdt < 1.5, 'host throttled'"
"""
    if subprocess.run(base + ["bash -s"], input=preflight.encode()).returncode:
        raise SystemExit("setup failed")
    tgz = code_tgz(name)
    port = base[base.index("-p") + 1]
    host = base[-1]
    scp = ["scp", "-i", base[2], "-P", port, "-o", "BatchMode=yes", "-o", f"UserKnownHostsFile={sd(name) / 'known_hosts'}"]
    subprocess.run(scp + [str(tgz), f"{host}:/workspace/code.tgz"], check=True)
    # optional HF token over stdin -> HF cache file on the pod (never in the pod env or CLI)
    if PACK != "none":
        subprocess.run(base + ["mkdir -p /root/.cache/huggingface && cat > /root/.cache/huggingface/token && chmod 600 /root/.cache/huggingface/token"],
                       input=secret("HF_TOKEN_READ").encode(), check=True)
    fetch = ("true  # no pack: the data ships with the code (VM_SHIP)" if PACK == "none" else
             f"python -c \"import huggingface_hub as h; h.snapshot_download('{DATASET}', repo_type='dataset', "
             f"allow_patterns=['{PACK}/*'], local_dir='/workspace/data')\"")
    script = f"""set -e
check() {{ {cudacheck}; }}
mkdir -p /workspace/vm && cd /workspace/vm && tar xzf /workspace/code.tgz
pip install -q --break-system-packages transformers safetensors huggingface_hub scipy pillow > /workspace/pip.log 2>&1 || (tail -20 /workspace/pip.log; exit 1)
{fetch}
python -c "from transformers import CLIPTextModel, CLIPTokenizer as T; T.from_pretrained('openai/clip-vit-base-patch32'); CLIPTextModel.from_pretrained('openai/clip-vit-base-patch32')" 2>/dev/null
ls -la /workspace/data/{PACK} /workspace/vm/data 2>/dev/null || true; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
check late
echo SETUP_OK
"""
    res = subprocess.run(base + ["bash -s"], input=script.encode())
    if res.returncode:
        raise SystemExit("setup failed")


def train(name, args):
    _, pod = live(name)
    base = ssh_base(name, pod)
    pack = (record(name) or {}).get("pack", PACK)  # the pack this pod downloaded, not this shell's env
    cmd = ("cd /workspace/vm && mkdir -p runs; nohup python -u -m vm.train --device cuda --data /workspace/data/"
           f"{pack} {' '.join(shlex.quote(a) for a in args)} > runs/train.log 2>&1 < /dev/null &")
    subprocess.run(base + [cmd], check=True)
    print("started")


def run(name, script):
    """Start an arbitrary shell pipeline on the pod (nohup), logging to runs/train.log like train()."""
    _, pod = live(name)
    base = ssh_base(name, pod)
    pack = (record(name) or {}).get("pack", PACK)
    cmd = (f"cd /workspace/vm && mkdir -p runs; export VM_DATA=/workspace/data/{pack}; "
           f"nohup bash -c {shlex.quote(script)} > runs/train.log 2>&1 < /dev/null &")
    subprocess.run(base + [cmd], check=True)
    print("started")


def pull(name, base, run_name):
    local = sd(name) / "run"
    local.mkdir(parents=True, exist_ok=True)
    e = " ".join(shlex.quote(x) for x in base[:-1])
    subprocess.run(["rsync", "-az", "--timeout=60", "-e", e, f"{base[-1]}:/workspace/vm/runs/train.log", str(local / "train.log")],
                   capture_output=True, timeout=300)
    if run_name:
        subprocess.run(["rsync", "-az", "--timeout=120", "-e", e, f"{base[-1]}:/workspace/vm/runs/{run_name}/", str(local) + "/"],
                       capture_output=True, timeout=1800)
    return local


def stop(name, reason="manual"):
    r, pod = live(name)
    if r and pod:
        rest("DELETE", "/pods/" + r["id"])
    if r:
        def end(l):
            for p in l["pods"]:
                if p["id"] == r["id"] and not p.get("ended_at"):
                    p.update(ended_at=time.time(), reason=reason)
        ledger_update(end)
        (sd(name) / "pod.json").rename(sd(name) / f"pod-{r['id']}.json")
    print(f"stopped {name}: {reason}; total spent ${spent():.2f} of ${BUDGET_USD}")


def supervise(name, run_name):
    log = sd(name) / "supervisor.log"
    def note(m):
        with log.open("a") as f:
            f.write(f"{time.strftime('%H:%M:%S')} {m}\n")
    while True:
        try:
            r, pod = live(name)
            if not r:
                return
            if pod is None:
                stop(name, "pod gone"); return
            base = ssh_base(name, pod)
            if base:
                local = pull(name, base, run_name)
                tl = (local / "train.log").read_text(errors="ignore") if (local / "train.log").exists() else ""
                done = "\nDONE" in tl or tl.startswith("DONE")
                crashed = "Traceback" in tl or "train.py: error:" in tl  # usage errors left pods idle once
                if done or crashed:
                    pull(name, base, run_name)
                    stop(name, "training finished" if done else "training crashed"); return
            if time.time() - r["started_at"] > r["planned_hours"] * STOP_FACTOR * 3600:
                if base:
                    pull(name, base, run_name)
                stop(name, "1.5x planned time"); return
            if spent() > BUDGET_USD - BUDGET_MARGIN:
                if base:
                    pull(name, base, run_name)
                stop(name, "budget reached"); return
            note(f"ok spent ${spent():.2f}")
        except Exception as e:
            note(f"{type(e).__name__}: {str(e)[:200]}")
        time.sleep(60)


def status():
    l = ledger()
    out = []
    for d in sorted(PODS.glob("*/pod.json")):
        r = json.loads(d.read_text())
        out.append(dict(name=r["name"], gpu=r["gpu"], hours=round((time.time() - r["started_at"]) / 3600, 2),
                        usd_per_hour=r["usd_per_hour"]))
    print(json.dumps(dict(pods=out, spent_usd=round(spent(l), 3), budget_usd=l["budget_usd"]), indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("name", nargs="?")
    ap.add_argument("--hours", type=float, default=3)
    ap.add_argument("--gpu", default=",".join(GPU_ORDER), help="comma-separated, tried in order")
    ap.add_argument("--max-rate", type=float, default=0.90)
    ap.add_argument("--cloud", default="COMMUNITY")
    ap.add_argument("--run", default=None, help="run name to pull (vm.train --name)")
    a, rest_args = ap.parse_known_args()
    if a.cmd == "launch":
        launch(a.name, a.hours, a.gpu.split(","), a.max_rate, a.cloud)
    elif a.cmd == "setup":
        setup(a.name)
    elif a.cmd == "train":
        train(a.name, [x for x in rest_args if x != "--"])
    elif a.cmd == "run":
        run(a.name, " ".join(x for x in rest_args if x != "--"))
    elif a.cmd == "supervise":
        supervise(a.name, a.run)
    elif a.cmd == "stop":
        stop(a.name)
    elif a.cmd == "status":
        status()
    elif a.cmd == "ssh":
        _, pod = live(a.name)
        sys.exit(subprocess.run(ssh_base(a.name, pod) + [" ".join(rest_args)]).returncode)
