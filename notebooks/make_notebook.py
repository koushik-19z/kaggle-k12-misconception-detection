"""Builds notebooks/k12_dgx_vlm_experiment.ipynb (executed afterwards with nbconvert on the DGX)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
nb.cells = [
    md("# K-12 misconception detection: end-to-end Qwen3-VL-8B diagnoser on a DGX Spark (GB10)\n\n"
       "This notebook records the DGX experiment: a bf16 LoRA fine-tune of **Qwen3-VL-8B-Instruct** that reads the student's photo, "
       "transcribes it, checks the answer, explains the first major error and classifies the ROOT misconception with a 76-way head. "
       "It is then blended with the CPU stack from sub03 (prior + public-baseline members + (question, answer) memory + TF-IDF + answer gate).\n\n"
       "GPU steps (run from the shell, see `dgx/`):\n"
       "```\n"
       "python dgx/train_vlm.py --fold 0  --out runs/f0     # held-out fold 0 (300 rows)\n"
       "python dgx/train_vlm.py --fold -1 --out runs/full   # all 1,500 rows\n"
       "python dgx/merge_lora.py runs/<run>                  # LoRA -> merged weights for vLLM\n"
       "python dgx/gen_vllm.py --run runs/<run> --split val|test     # vLLM greedy generation up to 'ROOT |'\n"
       "python dgx/infer_vlm.py --run runs/<run> --split val|test --gen_csv runs/<run>/<split>_gen.csv  # head pass\n"
       "```\n"
       "GB10 note: the Qwen3-VL patch-embed Conv3d runs ~5 s/image through cuDNN on sm_121; `fast_patch_embed` swaps it for the "
       "identical matmul (7x faster training)."),
    code("import os, sys, re, json, numpy as np, pandas as pd\n"
         "ROOT = os.path.expanduser('~/Desktop/competitions/k12-misconception')\n"
         "sys.path.insert(0, os.path.join(ROOT, 'repo/src'))\n"
         "from common import make_folds, map3, top3_from_proba\n"
         "D = os.path.join(ROOT, 'data/competition_data')\n"
         "tr = pd.read_csv(f'{D}/train.csv'); te = pd.read_csv(f'{D}/test.csv'); tax = pd.read_csv(f'{D}/taxonomy_v1.csv')\n"
         "classes = sorted(set(tax.id) | {'NONE'}); NONE = classes.index('NONE')\n"
         "va = make_folds(tr, 5, 42)[0][1]; y = list(tr.root_code.iloc[va])\n"
         "fac = tr.final_answer_correct.astype(str).str.lower().isin(['true','1']).values[va]\n"
         "print(len(tr), len(te), len(classes), 'val rows', len(va))"),
    md("## Training curves"),
    code("for run in ['f0', 'f1', 'full']:\n"
         "    p = os.path.join(ROOT, 'runs', run, 'train.log')\n"
         "    if os.path.exists(p):\n"
         "        L = [l.split() for l in open(p) if l.startswith('step')]\n"
         "        df = pd.DataFrame({'step': [int(l[1].split('/')[0]) for l in L], 'lm': [float(l[5]) for l in L], 'head': [float(l[7]) for l in L]})\n"
         "        print(run, 'steps', df.step.max(), '| last-10 mean lm %.3f head %.3f' % (df.lm.tail(10).mean(), df['head'].tail(10).mean()))"),
    md("## Held-out fold 0: members and blend"),
    code("def lsm(s):\n"
         "    s = s - s.max(1, keepdims=True); return s - np.log(np.exp(s).sum(1, keepdims=True))\n"
         "Ls = lsm(np.load(f'{ROOT}/stack_sub03/scores_nested_oof.npy')[va])\n"
         "Lv = np.log(np.clip(np.load(f'{ROOT}/runs/f0/val_probs.npy'), 1e-6, 1))\n"
         "gen = pd.read_csv(f'{ROOT}/runs/f0/val_gen.csv').gen\n"
         "M = gen.map(lambda s: 1.0 if 'MATCH | YES' in s else (-1.0 if 'MATCH | NO' in s else 0.0)).values\n"
         "E = np.eye(len(classes))[NONE]\n"
         "m3 = lambda S: map3(y, top3_from_proba(S, classes))\n"
         "print('stack (sub03, nested OOF) %.4f | VLM head %.4f | MATCH acc %.3f' % (m3(Ls), m3(Lv), ((M > 0) == fac).mean()))\n"
         "grid = pd.DataFrame([(w, g, m3(w*Lv + (1-w)*Ls + g*M[:, None]*E)) for w in np.arange(0, 1.01, 0.05) for g in [0, .25, .5, 1, 2]], columns=['w','g','map3'])\n"
         "print(grid.pivot(index='w', columns='g', values='map3').round(4).to_string())"),
    md("## Generated text example (held-out row)"),
    code("print(gen.iloc[3][:900])"),
    md("## Submissions built from these runs"),
    code("for f in sorted(os.listdir(f'{ROOT}/repo/submissions')):\n"
         "    if f.endswith('_report.json'):\n"
         "        print(f, json.load(open(f'{ROOT}/repo/submissions/{f}')))"),
]
nbf.write(nb, "notebooks/k12_dgx_vlm_experiment.ipynb")
print("written")
