"""Print completed review/judge results from a workflow journal."""
import json, sys

for line in open(sys.argv[1], encoding="utf-8"):
    j = json.loads(line)
    if j.get("type") != "result":
        continue
    r = j.get("result") if "result" in j else j.get("value")
    if isinstance(r, dict) and "findings" in r:
        print("=== REVIEW ===")
        for f in r["findings"]:
            if f["severity"] != "ok":
                print(f"[{f['severity']}] {f['file'].split(chr(92))[-1]} {f.get('line_hint', '')}: {f['claim'][:320]}")
                print(f"    fix: {f['fix'][:260]}")
        print("TRUST:", r["overall_trust"][:1000]); print()
    elif isinstance(r, dict) and "do_first" in r:
        print("=== JUDGE ==="); print("do_first:", r["do_first"])
        for x in r["ranked"][:8]:
            print(f"  {x['score']:>5} {x['name']}: {x.get('expected_gain_map3', '')} | {x['verdict'][:220]}")
        print("rejected:", r["rejected"][:6])
