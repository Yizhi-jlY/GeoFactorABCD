"""GPU-only supervised LoRA with explicit prompt masking.

JSONL rows: {"images":[...], "prompt":str, "target":obj, "split":"train"}.
Guard/test labels are never used; the script refuses non-train rows.
"""
import argparse
import json
import time
from pathlib import Path


def _apply_template(proc, messages, add_generation_prompt):
    kw = dict(tokenize=True, return_dict=True, return_tensors="pt")
    try:
        return proc.apply_chat_template(messages, add_generation_prompt=add_generation_prompt,
                                        enable_thinking=False, **kw)
    except TypeError:
        return proc.apply_chat_template(messages, add_generation_prompt=add_generation_prompt, **kw)


def main():
    import torch
    from PIL import Image
    from transformers import AutoProcessor, AutoModelForImageTextToText
    from peft import LoraConfig, get_peft_model
    ap = argparse.ArgumentParser()
    ap.add_argument("train")
    ap.add_argument("out")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--root", default=".", help="image root for relative paths in JSONL")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-pixels", type=int, default=640 * 480)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    proc = AutoProcessor.from_pretrained(args.model, revision=args.revision,
                                         max_pixels=args.max_pixels)
    model = AutoModelForImageTextToText.from_pretrained(args.model, revision=args.revision,
                                                        torch_dtype=torch.bfloat16, device_map="auto")
    target_modules = ["q_proj", "v_proj", "k_proj", "o_proj"]
    present = {n.split(".")[-1] for n, _ in model.named_modules()}
    target_modules = [m for m in target_modules if m in present]
    model = get_peft_model(model, LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r,
                                             lora_dropout=0.05, target_modules=target_modules,
                                             task_type="CAUSAL_LM"))
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(trainable, lr=args.lr)
    rows = [json.loads(line) for line in Path(args.train).read_text(encoding="utf8").splitlines() if line.strip()]
    if any(r.get("split") != "train" for r in rows):
        raise ValueError("training requires train-only rows")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    start = time.time()
    losses = []
    with (out / "loss.jsonl").open("w", encoding="utf8") as log, torch.cuda.amp.autocast(dtype=torch.bfloat16):
        for step in range(args.steps):
            total = 0.0
            for _ in range(args.grad_accum):
                r = rows[step % len(rows)]
                content = [{"type": "image", "image": Image.open(Path(args.root) / i).convert("RGB")}
                           for i in r["images"]]
                content.append({"type": "text", "text": r["prompt"]})
                prompt = [{"role": "user", "content": content}]
                full = prompt + [{"role": "assistant",
                                  "content": [{"type": "text", "text": json.dumps(r["target"], ensure_ascii=False)}]}]
                a0 = _apply_template(proc, prompt, True)
                a1 = _apply_template(proc, full, False)
                n = a0["input_ids"].shape[1]
                if not torch.equal(a0["input_ids"], a1["input_ids"][:, :n]):
                    raise ValueError("chat template mismatch; inspect assistant boundary for this model")
                a1 = a1.to(model.device)
                labels = a1["input_ids"].clone()
                labels[:, :n] = -100
                if not (labels != -100).any():
                    raise ValueError("empty supervised target")
                loss = model(**a1, labels=labels).loss / args.grad_accum
                loss.backward()
                total += float(loss.detach()) * args.grad_accum
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optim.step()
            optim.zero_grad()
            mem = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0.0
            rec = {"step": step, "loss": total / args.grad_accum, "gpu_peak_gib": round(mem, 2),
                   "elapsed_s": round(time.time() - start, 1)}
            losses.append(rec["loss"])
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(rec)
    model.save_pretrained(out / "adapter")
    proc.save_pretrained(out / "processor")
    (out / "config.json").write_text(json.dumps({**vars(args),
                                                 "trainable_params": sum(p.numel() for p in trainable),
                                                 "first_loss": losses[0] if losses else None,
                                                 "last_loss": losses[-1] if losses else None}, indent=2))


if __name__ == "__main__":
    main()
