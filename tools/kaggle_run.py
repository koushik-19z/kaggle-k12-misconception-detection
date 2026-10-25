"""Push a Kaggle kernel folder, wait for it to finish, fetch its output + log.

Usage:
  python kaggle_run.py push  <kernel_dir>                      # push only (prints the kernel ref)
  python kaggle_run.py wait  <owner/slug> [poll_s=120]         # block until complete/error, print status changes
  python kaggle_run.py fetch <owner/slug> <dest_dir>           # download output files + log, print log tail
  python kaggle_run.py run   <kernel_dir> <dest_dir> [poll_s]  # push + wait + fetch
Needs KAGGLE_API_TOKEN in the environment. Only one notebook should run at a time (user rule): `wait` enforces nothing,
so always wait for the previous run before pushing the next one.
"""
import json, os, subprocess, sys, time, pathlib

assert os.environ.get("KAGGLE_API_TOKEN"), "set KAGGLE_API_TOKEN"
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def sh(*args, check=True, retries=6):
    """Run a kaggle CLI command; retry on transient network errors (DNS failures, resets, 5xx)."""
    for attempt in range(retries):
        r = subprocess.run(["kaggle", *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
        out = (r.stdout or "") + (r.stderr or "")
        out = "\n".join(l for l in out.splitlines() if "outdated `kaggle` version" not in l)
        transient = any(k in out for k in ("getaddrinfo failed", "NameResolutionError", "Connection aborted", "ConnectionResetError", "Max retries exceeded", "502", "503", "504", "timed out"))
        if r.returncode == 0 or not transient or attempt == retries - 1:
            break
        print(f"  transient network error on `kaggle {' '.join(args[:2])}`, retry {attempt + 1}/{retries} in {20 * (attempt + 1)}s", flush=True)
        time.sleep(20 * (attempt + 1))
    if check and r.returncode != 0:
        raise RuntimeError(out)
    return out


def push(kernel_dir):
    meta = json.load(open(pathlib.Path(kernel_dir) / "kernel-metadata.json"))
    print(sh("kernels", "push", "-p", kernel_dir).strip(), flush=True)
    return meta["id"]


def status(ref):
    out = sh("kernels", "status", ref, check=False)
    for tok in ("COMPLETE", "ERROR", "CANCEL", "RUNNING", "QUEUED", "NEW"):
        if tok in out.upper():
            return tok, out.strip()
    return "UNKNOWN", out.strip()


def wait(ref, poll_s=120):
    t0, last = time.time(), None
    while True:
        st, raw = status(ref)
        if st != last:
            print(f"[{(time.time() - t0) / 60:6.1f} min] {ref}: {st}", flush=True)
            last = st
        if st in ("COMPLETE", "ERROR", "CANCEL"):
            return st
        time.sleep(poll_s)


def fetch(ref, dest):
    pathlib.Path(dest).mkdir(parents=True, exist_ok=True)
    print(sh("kernels", "output", ref, "-p", dest).strip(), flush=True)
    logs = sorted(pathlib.Path(dest).glob("*.log"))
    for lg in logs:
        try:
            data = json.loads(lg.read_text(encoding="utf-8", errors="replace"))
            lines = [d.get("data", "") for d in data if isinstance(d, dict)]
            txt = "".join(lines)
        except Exception:
            txt = lg.read_text(encoding="utf-8", errors="replace")
        (pathlib.Path(dest) / (lg.stem + ".txt")).write_text(txt, encoding="utf-8")
        print(f"--- log tail ({lg.name}) ---\n" + "\n".join(txt.splitlines()[-60:]), flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "push":
        print(push(sys.argv[2]))
    elif cmd == "wait":
        print(wait(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 120))
    elif cmd == "fetch":
        fetch(sys.argv[2], sys.argv[3])
    elif cmd == "run":
        ref = push(sys.argv[2])
        time.sleep(30)
        st = wait(ref, int(sys.argv[4]) if len(sys.argv) > 4 else 120)
        fetch(ref, sys.argv[3])
        print("FINAL STATUS:", st)
