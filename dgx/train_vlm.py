"""bf16 LoRA fine-tune of Qwen3-VL on the DGX: LM loss on transcription/MATCH/ERROR text + 76-way head CE at the "ROOT |" token.

Usage: python train_vlm.py --fold 0 --out runs/f0        (train on the other 4 folds, fold 0 held out)
       python train_vlm.py --fold -1 --out runs/full     (all 1,500 rows)
"""
import argparse, json, math, os, random, sys, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration, get_cosine_schedule_with_warmup

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import vlm_data
from vlm_data import load_frames, build_hints, hint_text, messages, fast_patch_embed
from common import make_folds

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
ap.add_argument("--fold", type=int, default=0)
ap.add_argument("--out", required=True)
ap.add_argument("--epochs", type=float, default=2.0)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--head_lr", type=float, default=1e-3)
ap.add_argument("--rank", type=int, default=32)
ap.add_argument("--accum", type=int, default=8)
ap.add_argument("--head_w", type=float, default=1.0)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--max_side", type=int, default=1024, help="longest side of the student photo in px")
ap.add_argument("--vision_lora", action="store_true", help="also adapt the vision tower and patch merger")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
vlm_data.MAX_SIDE = args.max_side  # handwriting needs resolution; gen/infer read this back from meta.json

tr, te, tax, classes, names = load_frames()
c2i = {c: i for i, c in enumerate(classes)}
folds = make_folds(tr, 5, 42)
trn_idx = np.arange(len(tr)) if args.fold < 0 else folds[args.fold][0]
ref = tr.iloc[trn_idx]
by_q, by_t = build_hints(ref)
rows = [tr.iloc[i] for i in trn_idx]
if args.limit:
    rows = rows[:args.limit]

proc = AutoProcessor.from_pretrained(args.model)
proc.tokenizer.padding_side = "right"
model = Qwen3VLForConditionalGeneration.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()
tm = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
if args.vision_lora:  # patch_embed stays out: it is the Conv3d replaced by fast_patch_embed
    tm += r"|.*visual\.(blocks\.\d+\.(attn\.(qkv|proj)|mlp\.linear_fc[12])|merger\.linear_fc[12])"
lcfg = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, target_modules=tm)
fast_patch_embed(model)
model = get_peft_model(model, lcfg)
model.print_trainable_parameters()
hidden = model.config.text_config.hidden_size
head = nn.Linear(hidden, len(classes)).cuda().float()


def encode(row):
    hint = hint_text(row, by_q, by_t, names, exclude_self=True)
    full = proc.apply_chat_template(messages(row, "train", hint, True), tokenize=True, return_dict=True, return_tensors="pt")
    prompt = proc.apply_chat_template(messages(row, "train", hint, False), tokenize=True, return_dict=True,
                                      return_tensors="pt", add_generation_prompt=True)
    ids = full["input_ids"][0]
    # trailing template tokens after "ROOT |" (<|im_end|>\n) are dropped so the last token is the head position
    text_ids = ids.tolist()
    end = len(text_ids)
    im_end = proc.tokenizer.convert_tokens_to_ids("<|im_end|>")
    while end > 0 and text_ids[end - 1] != im_end:
        end -= 1
    end -= 1  # position of <|im_end|> -> keep tokens before it
    batch = {k: v for k, v in full.items()}
    batch["input_ids"] = ids[:end][None]; batch["attention_mask"] = full["attention_mask"][0][:end][None]
    labels = batch["input_ids"].clone(); labels[:, :prompt["input_ids"].shape[1]] = -100
    batch["labels"] = labels
    batch["y"] = torch.tensor([c2i[row.root_code]])
    return batch


params = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": args.lr, "weight_decay": 0.0},
          {"params": head.parameters(), "lr": args.head_lr, "weight_decay": 0.01}]
opt = torch.optim.AdamW(params, betas=(0.9, 0.99))
n_steps = math.ceil(len(rows) * args.epochs / args.accum)
sched = get_cosine_schedule_with_warmup(opt, max(1, int(0.05 * n_steps)), n_steps)
order = []
for e in range(math.ceil(args.epochs)):
    perm = list(range(len(rows))); random.shuffle(perm); order += perm
order = order[: int(len(rows) * args.epochs)]

model.train(); t0 = time.time(); acc_lm = acc_h = 0.0; step = 0
log = open(os.path.join(args.out, "train.log"), "a")
for it, ri in enumerate(order):
    b = encode(rows[ri])
    y = b.pop("y").cuda(); labels = b.pop("labels").cuda()
    b = {k: v.cuda() for k, v in b.items()}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model.base_model.model.model(**b)
        h = out.last_hidden_state  # [1, T, H]
        logits = model.base_model.model.lm_head(h[:, :-1])
        lm = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1), ignore_index=-100)
    hl = head(h[:, -1].float())
    hc = F.cross_entropy(hl, y, label_smoothing=0.05)
    loss = (lm + args.head_w * hc) / args.accum
    loss.backward()
    acc_lm += lm.item(); acc_h += hc.item()
    if (it + 1) % args.accum == 0 or it == len(order) - 1:
        torch.nn.utils.clip_grad_norm_([p for g in params for p in g["params"]], 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
        if step % 5 == 0 or step == 1:
            msg = f"step {step}/{n_steps} it {it+1} lm {acc_lm/args.accum:.3f} head {acc_h/args.accum:.3f} {time.time()-t0:.0f}s"
            print(msg, flush=True); log.write(msg + "\n"); log.flush()
        acc_lm = acc_h = 0.0

model.save_pretrained(os.path.join(args.out, "lora"))
torch.save(head.state_dict(), os.path.join(args.out, "head.pt"))
json.dump({"classes": classes, "fold": args.fold, "args": vars(args), "secs": time.time() - t0},
          open(os.path.join(args.out, "meta.json"), "w"))
print("saved", args.out, f"{time.time()-t0:.0f}s")
