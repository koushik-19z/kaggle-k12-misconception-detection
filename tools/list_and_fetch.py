"""Paginate the full competition file list via the Kaggle API; optionally download selected prefixes.

Usage:
  python list_and_fetch.py list   <out.csv>
  python list_and_fetch.py fetch  <out.csv> <dest_dir> <prefix1> [<prefix2> ...]
"""
import os, sys, csv, time, pathlib

assert os.environ.get("KAGGLE_API_TOKEN"), "set KAGGLE_API_TOKEN in the environment first"
from kaggle.api.kaggle_api_extended import KaggleApi

COMP = "misconception-detection-in-k-12-student-math-workings"
api = KaggleApi()
api.authenticate()


def list_all(out_csv):
    rows, token = [], None
    while True:
        res = api.competition_list_files(COMP, page_token=token, page_size=200)
        files = getattr(res, "files", None) or res
        for f in files:
            rows.append((f.name, getattr(f, "size", None) or getattr(f, "total_bytes", None)))
        token = getattr(res, "next_page_token", None) or getattr(res, "nextPageToken", None)
        print(f"...{len(rows)} files", flush=True)
        if not token:
            break
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["name", "size"])
        w.writerows(rows)
    print("TOTAL", len(rows))


def fetch(list_csv, dest, prefixes):
    dest = pathlib.Path(dest)
    with open(list_csv, encoding="utf-8") as fh:
        names = [r["name"] for r in csv.DictReader(fh)]
    todo = [n for n in names if any(n.startswith(p) for p in prefixes)]
    print("to fetch:", len(todo))
    for i, n in enumerate(todo):
        target = dest / n
        if target.exists() and target.stat().st_size > 0:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(4):
            try:
                api.competition_download_file(COMP, n, path=str(target.parent), quiet=True)
                break
            except Exception as e:  # noqa
                print("retry", n, e)
                time.sleep(2 * (attempt + 1))
        if i % 25 == 0:
            print(f"{i}/{len(todo)}", flush=True)
    print("done")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "list":
        list_all(sys.argv[2])
    elif cmd == "fetch":
        fetch(sys.argv[2], sys.argv[3], sys.argv[4:])
