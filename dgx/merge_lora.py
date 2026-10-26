"""Merge a run's LoRA into the base Qwen3-VL weights so vLLM can serve it.  Usage: python merge_lora.py runs/f0"""
import json, os, sys

import torch
from peft import PeftModel
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

run = sys.argv[1]
base = json.load(open(os.path.join(run, "meta.json")))["args"]["model"]
m = Qwen3VLForConditionalGeneration.from_pretrained(base, dtype=torch.bfloat16)
m = PeftModel.from_pretrained(m, os.path.join(run, "lora")).merge_and_unload()
m.save_pretrained(os.path.join(run, "merged"), max_shard_size="5GB")
AutoProcessor.from_pretrained(base).save_pretrained(os.path.join(run, "merged"))
print("merged ->", os.path.join(run, "merged"))
