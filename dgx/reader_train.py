"""Reader training on the DGX (bf16 LoRA, plain HF + PEFT, SDPA). Also runs on CPU in --smoke mode for dry runs.

Learns image -> gold "L# | ..." transcript + "FINAL | <student answer>" + "MATCH | YES/NO", and an fp32 76-way classification head on the
hidden state of the last prompt token (image-aware root-code member). Jobs:
  rf0 | rf1 | rf2 : train on the other two thirds (rfold split, seed 7); the held-out third is transcribed by reader_infer.py (OOF)
  star            : train on all 1,500 rows (the model used for test / unlabelled inference)

  python dgx/reader_train.py --job rf0 --data data/competition_data
  python dgx/reader_train.py --job rf0 --smoke 4 --model <tiny local model> --max-pixels 65536     # CPU dry run
Resumable per epoch (adapters/<job>/epoch.json).
"""
from __future__ import annotations

import argparse, json, math, sys, time, pathlib
import numpy as np, pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from reader_lib import (ROOT, load_classes, rfold_split, target_text, load_image, user_msg, load_base, hidden_size, make_head,  # noqa: E402
                        autocast_ctx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, choices=["rf0", "rf1", "rf2", "star"])
    ap.add_argument("--data", default=str(ROOT / "data" / "competition_data"))
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--adapters", default=str(ROOT / "adapters"))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--head-weight", type=float, default=0.5)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--ga", type=int, default=8)
    ap.add_argument("--max-pixels", type=int, default=768 * 768)
    ap.add_argument("--smoke", type=int, default=0, help="use N train rows, 1 epoch (CPU dry run)")
    ap.add_argument("--no-head", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    import torch
    from peft import LoraConfig, get_peft_model, PeftModel
    torch.manual_seed(a.seed); rng = np.random.RandomState(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"; dtype = torch.bfloat16 if device == "cuda" else torch.float32
    adir = pathlib.Path(a.adapters) / a.job; adir.mkdir(parents=True, exist_ok=True)
    if (adir / "train_log.json").exists() and not a.smoke:
        print(f"[{a.job}] already trained ({adir}/train_log.json) - delete it to retrain"); return
    t0 = time.time()
    train = pd.read_csv(f"{a.data}/train.csv"); classes = load_classes(a.data); c2i = {c: i for i, c in enumerate(classes)}
    train["rfold"] = rfold_split(train)
    tr = train if a.job == "star" else train[train.rfold != int(a.job[-1])]
    if a.smoke:
        tr = tr.head(a.smoke); a.epochs = 1; a.ga = min(a.ga, 2)
    print(f"[{a.job}] device {device} dtype {dtype} | train rows {len(tr)} | model {a.model}", flush=True)
    model, proc = load_base(a.model, device, dtype, a.max_pixels)
    hidden = hidden_size(model)
    print(f"[{a.job}] loaded in {time.time() - t0:.0f}s | hidden {hidden}", flush=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.enable_input_require_grads()
    freq = np.bincount(tr.root_code.map(c2i), minlength=len(classes)) + 0.5     # head bias = smoothed log class frequencies
    head = None if a.no_head else make_head(hidden, len(classes), np.log(freq / freq.sum())).to(device)
    start_epoch = 0
    if (adir / "epoch.json").exists() and not a.smoke:
        start_epoch = json.load(open(adir / "epoch.json"))["epoch"]
        model = PeftModel.from_pretrained(model, str(adir), is_trainable=True)
        if head is not None and (adir / "head.pt").exists():
            head.load_state_dict(torch.load(adir / "head.pt", map_location=device))
        print(f"[{a.job}] resumed after epoch {start_epoch}", flush=True)
    else:
        cfg = LoraConfig(r=a.r, lora_alpha=a.alpha, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], exclude_modules=r".*(visual|vision|merger).*")
        model = get_peft_model(model, cfg)
    for n, p in model.named_parameters():
        if p.requires_grad: p.data = p.data.float()
    lora_params = [p for p in model.parameters() if p.requires_grad]
    groups = [{"params": lora_params, "lr": a.lr}] + ([{"params": list(head.parameters()), "lr": a.head_lr}] if head is not None else [])
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(tr) / a.ga); total = max(1, steps_per_epoch * a.epochs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10) * max(0.05, 0.5 * (1 + math.cos(math.pi * min(s, total) / total))))
    for _ in range(start_epoch * steps_per_epoch):
        sched.step()
    ce_head = torch.nn.CrossEntropyLoss(label_smoothing=0.05)
    nans, log = 0, []
    for ep in range(start_epoch, a.epochs):
        model.train(); order = rng.permutation(len(tr)); t1 = time.time(); losses, hlosses = [], []
        for i, idx in enumerate(order):
            r = tr.iloc[idx]
            msgs = user_msg(r) + [{"role": "assistant", "content": [{"type": "text", "text": target_text(r)}]}]
            full = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            prompt = proc.apply_chat_template(user_msg(r), tokenize=False, add_generation_prompt=True)
            img = load_image(f"{a.data}/images/train/{r.image_file}", a.max_pixels)
            enc = proc(text=[full], images=[img], return_tensors="pt")
            p_len = proc(text=[prompt], images=[img], return_tensors="pt")["input_ids"].shape[1]
            labels = enc["input_ids"].clone(); labels[:, :p_len] = -100
            enc = {kk: v.to(device) for kk, v in enc.items()}
            with autocast_ctx(device, dtype):
                fwd = model(**enc, labels=labels.to(device), output_hidden_states=head is not None)
                loss = fwd.loss
                if head is not None:
                    hl = head(fwd.hidden_states[-1][:, p_len - 1, :])       # last prompt token, same position as at inference
                    hloss = ce_head(hl, torch.tensor([c2i[r.root_code]], device=device))
                    loss = loss + a.head_weight * hloss; hlosses.append(hloss.item())
            if not torch.isfinite(loss):
                nans += 1; opt.zero_grad(set_to_none=True); continue
            (loss / a.ga).backward(); losses.append(fwd.loss.item())
            if (i + 1) % a.ga == 0 or i == len(order) - 1:
                gn = torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0).item()
                if not math.isfinite(gn): nans += 1
                opt.step(); opt.zero_grad(set_to_none=True); sched.step()
                step = (i + 1) // a.ga
                if step % 10 == 0 or a.smoke:
                    el = time.time() - t1
                    mem = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0
                    print(f"[{a.job}] ep {ep} step {step}/{steps_per_epoch} lm {np.mean(losses[-a.ga * 10:]):.3f} head {np.mean(hlosses[-a.ga * 10:]) if hlosses else 0:.3f} "
                          f"gnorm {gn:.2f} nans {nans} | {el / (i + 1):.2f} s/sample | tokens {enc['input_ids'].shape[1]} | "
                          f"ETA epoch {el / (i + 1) * (len(order) - i - 1) / 60:.0f} min | peak {mem:.1f} GB", flush=True)
        model.save_pretrained(str(adir))
        if head is not None: torch.save(head.state_dict(), adir / "head.pt")
        json.dump({"epoch": ep + 1, "lm_loss": float(np.mean(losses[-50:])) if losses else None, "nans": nans, "classes": classes, "hidden": hidden,
                   "model": a.model, "max_pixels": a.max_pixels, "r": a.r}, open(adir / "epoch.json", "w"))
        log.append(dict(epoch=ep + 1, lm_loss=float(np.mean(losses)) if losses else None, head_loss=float(np.mean(hlosses)) if hlosses else None,
                        s_per_sample=(time.time() - t1) / len(order)))
        print(f"[{a.job}] epoch {ep + 1} done: lm {np.mean(losses) if losses else float('nan'):.3f} | {(time.time() - t1) / 60:.1f} min", flush=True)
    json.dump(dict(job=a.job, log=log, nans=nans, args=vars(a), minutes=(time.time() - t0) / 60), open(adir / "train_log.json", "w"), indent=1)
    print(f"[{a.job}] finished in {(time.time() - t0) / 60:.1f} min -> {adir}", flush=True)


if __name__ == "__main__":
    main()
