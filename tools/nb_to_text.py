"""Dump code + markdown cells of every .ipynb under a root into sibling .txt files (outputs stripped)."""
import json, sys, pathlib

root = pathlib.Path(sys.argv[1])
for nb_path in root.rglob("*.ipynb"):
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    out = []
    for i, c in enumerate(nb.get("cells", [])):
        src = "".join(c.get("source", []))
        out.append(f"\n##### CELL {i} [{c.get('cell_type')}] #####\n{src}\n")
        if c.get("cell_type") == "code":
            for o in c.get("outputs", [])[:3]:
                txt = ""
                if "text" in o:
                    txt = "".join(o["text"])
                elif "data" in o and "text/plain" in o["data"]:
                    txt = "".join(o["data"]["text/plain"])
                if txt:
                    out.append("----- output -----\n" + txt[:1500] + "\n")
    txt_path = nb_path.with_suffix(".txt")
    txt_path.write_text("".join(out), encoding="utf-8")
    print(txt_path, len("".join(out)))
