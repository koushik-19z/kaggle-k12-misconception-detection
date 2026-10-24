"""Rebuild the design-workflow outputs from its journal.jsonl (agent return values) and write a readable summary."""
import json, sys

journal, out_json, out_txt = sys.argv[1:4]
plans, judges, final, verdicts, research, notebooks = [], [], None, [], [], []
for line in open(journal, encoding="utf-8"):
    j = json.loads(line)
    if j.get("type") != "result":
        continue
    r = j.get("result") if "result" in j else j.get("value")
    if not isinstance(r, dict):
        continue
    if "kaggle_notebooks" in r:
        final = r
    elif "assumption_id" in r:
        verdicts.append(r)
    elif "scores" in r and "best_plan" in r:
        judges.append(r)
    elif "thesis" in r:
        plans.append(r)
    elif "findings" in r:
        research.append(r)
    elif "slug" in r:
        notebooks.append(r)
json.dump(dict(plans=plans, judges=judges, final=final, verdicts=verdicts, research=research, notebooks=notebooks),
          open(out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
out = []
P = lambda *a: out.append(" ".join(str(x) for x in a))
P(f"plans {len(plans)} judges {len(judges)} final {final is not None} verdicts {len(verdicts)} research {len(research)} notebooks {len(notebooks)}")
P("=== JUDGES ===")
for jd in judges:
    for s in jd["scores"]:
        P(f"  {s['plan'][:44]:44s} exp {s['expected_score']} feas {s['feasibility']} rules {s['rule_compliance']} risk {s['risk_robustness']} total {s['total']}")
    P("  best:", jd["best_plan"]); P("  fatal:", " || ".join(jd["fatal_flaws"])[:1500]); P("  grafts:", " || ".join(jd["graft_ideas"])[:1500]); P()
if final:
    pl = final["plan"]
    P("=== FINAL PLAN:", pl["name"]); P("THESIS:", pl["thesis"]); P()
    for s in pl["pipeline_steps"]:
        P(f"- [{s['where']} ~{s['gpu_hours']}h] {s['step']}"); P("    ", s["details"]); P()
    P("VALIDATION:", pl["validation_protocol"]); P("EXPECTED:", pl["expected_public_map3"]); P("SUB1:", pl["submission_1"]); P("SUB2:", pl["submission_2"])
    P("GPU-h total", pl["total_gpu_hours"], "days", pl["calendar_days"]); P("RULES:", pl["rule_compliance_notes"])
    P("RISKS:")
    for r in pl["risks"]:
        P("  -", r["risk"], "=>", r["mitigation"])
    P(); P("=== NOTEBOOKS ===")
    for n in final["kaggle_notebooks"]:
        P(f"  {n['name']} [{n['accelerator']} ~{n['est_runtime_h']}h]: {n['purpose']} ; in: {n['inputs']} ; out: {n['outputs']}")
    P(); P("=== WEEK BY WEEK ===")
    for w in final["week_by_week"]:
        P("  ", w)
    P(); P("=== FIRST 48H ===")
    for a in final["first_48h_actions"]:
        P("  ", a)
    P(); P("=== ASSUMPTIONS + VERIFICATION ===")
    for a in final["assumptions"]:
        vs = [v for v in verdicts if v["assumption_id"] == a["id"]]
        P(f"[{a['id']}] refuted {sum(v['refuted'] for v in vs)}/{len(vs)}: {a['statement']}")
        for vd in vs:
            P(f"    - refuted={vd['refuted']} ({vd['confidence']}): {vd['reasoning'][:900]}")
            P(f"      fix: {vd['fix_if_refuted'][:500]}")
P(); P("=== PLANS ===")
for p in plans:
    P(f"  {p['name']}: {p['expected_public_map3'][:500]} | gpu-h {p['total_gpu_hours']} days {p['calendar_days']}")
open(out_txt, "w", encoding="utf-8").write("\n".join(out))
print(len("\n".join(out)))
