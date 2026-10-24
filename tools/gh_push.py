"""Push a directory snapshot to a GitHub repo via the REST Git Data API (no local git needed).

Usage:  set GITHUB_TOKEN, then
        python gh_push.py <repo_dir> <owner/repo> "<commit message>" [branch=main]
Each run creates one commit whose tree is the full snapshot of <repo_dir> (ignored patterns below are skipped),
so deletions are reflected automatically.
"""
import base64, fnmatch, json, os, sys, pathlib, time, urllib.request, urllib.error

TOKEN = os.environ.get("GITHUB_TOKEN")
assert TOKEN, "set GITHUB_TOKEN"
API = "https://api.github.com"
IGNORE_DIRS = {"data", "images", "__pycache__", ".git", "outputs", ".ipynb_checkpoints", "models", "adapters", "logs", ".cache"}
IGNORE_GLOBS = ["*.tar", "*.zip", "*.jpg", "*.jpeg", "*.png", "*.pkl", "*.pyc", "*.token", ".env", "kaggle.json", "*.log", "*.safetensors", "*.bin", "*.pt"]
MAX_BYTES = 40 * 1024 * 1024
TEXT_EXT = {".py", ".md", ".json", ".txt", ".csv", ".ipynb", ".yaml", ".yml", ".toml", ".cfg", ".ini", ".sh", ".ps1", ".gitignore", ".js"}


def req(method, url, data=None, retries=5):
    body = json.dumps(data).encode() if data is not None else None
    for attempt in range(retries):
        r = urllib.request.Request(url, data=body, method=method, headers={
            "Authorization": f"Bearer {TOKEN}", "Accept": "application/vnd.github+json",
            "User-Agent": "gh_push", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(r, timeout=120) as resp:
                return json.loads(resp.read() or b"{}"), resp.status
        except urllib.error.HTTPError as e:
            txt = e.read().decode(errors="replace")
            if e.code in (404, 409, 422):
                return json.loads(txt or "{}"), e.code
            print("HTTP", e.code, txt[:300], "retrying", flush=True)
            time.sleep(2 * (attempt + 1))
        except Exception as e:  # connection resets etc.
            print("network error", repr(e)[:200], "retrying", flush=True)
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"failed {method} {url}")


def iter_files(root: pathlib.Path):
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        if any(part in IGNORE_DIRS for part in rel.parts[:-1]):
            continue
        if any(fnmatch.fnmatch(p.name, g) for g in IGNORE_GLOBS):
            continue
        if p.stat().st_size > MAX_BYTES:
            print("skipping large file", rel.as_posix(), p.stat().st_size // 1_000_000, "MB", flush=True)
            continue
        yield p, rel.as_posix()


def main():
    root, repo, msg = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    branch = sys.argv[4] if len(sys.argv) > 4 else "main"
    files = list(iter_files(root))
    print(f"{len(files)} files to push", flush=True)
    # an empty repository rejects Git Data API blobs: bootstrap it with one file through the Contents API
    ref0, st0 = req("GET", f"{API}/repos/{repo}/git/ref/heads/{branch}")
    if st0 != 200:
        boot = base64.b64encode(b"# bootstrap\n").decode()
        r, st = req("PUT", f"{API}/repos/{repo}/contents/.bootstrap", {"message": "bootstrap", "content": boot, "branch": branch})
        assert st in (200, 201), r
        print("bootstrapped empty repository", flush=True)
    tree = []
    for i, (p, rel) in enumerate(files):
        raw = p.read_bytes()
        if p.suffix.lower() in TEXT_EXT or p.name == ".gitignore":
            try:
                payload = {"content": raw.decode("utf-8"), "encoding": "utf-8"}
            except UnicodeDecodeError:
                payload = {"content": base64.b64encode(raw).decode(), "encoding": "base64"}
        else:
            payload = {"content": base64.b64encode(raw).decode(), "encoding": "base64"}
        blob, st = req("POST", f"{API}/repos/{repo}/git/blobs", payload)
        assert "sha" in blob, (rel, blob)
        tree.append({"path": rel, "mode": "100644", "type": "blob", "sha": blob["sha"]})
        if i % 20 == 0:
            print(f"  blobs {i + 1}/{len(files)}", flush=True)
    ref, st = req("GET", f"{API}/repos/{repo}/git/ref/heads/{branch}")
    parent = ref.get("object", {}).get("sha") if st == 200 else None
    t, st = req("POST", f"{API}/repos/{repo}/git/trees", {"tree": tree})
    assert "sha" in t, t
    commit_payload = {"message": msg, "tree": t["sha"], "parents": [parent] if parent else []}
    c, st = req("POST", f"{API}/repos/{repo}/git/commits", commit_payload)
    assert "sha" in c, c
    if parent:
        r, st = req("PATCH", f"{API}/repos/{repo}/git/refs/heads/{branch}", {"sha": c["sha"], "force": False})
    else:
        r, st = req("POST", f"{API}/repos/{repo}/git/refs", {"ref": f"refs/heads/{branch}", "sha": c["sha"]})
    assert st in (200, 201), r
    print("pushed commit", c["sha"][:10], "->", f"https://github.com/{repo}/tree/{branch}")


if __name__ == "__main__":
    main()
