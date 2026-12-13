"""Generate a patch from a base model or a PEFT adapter and score held-out pairs."""

import argparse
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from world import SEEDS, compact, examples, messages, score

BASE = "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16"
REV = "dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f"


def load_model(name=BASE, rev=REV, adapter=None):
    tokenizer = AutoTokenizer.from_pretrained(name, revision=rev, trust_remote_code=False, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.unk_token or tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        name, revision=rev, dtype=torch.bfloat16, trust_remote_code=False, device_map="cuda:0"
    )
    if adapter is not None and adapter != BASE:
        model = PeftModel.from_pretrained(model, adapter)
    return model.eval(), tokenizer


@torch.inference_mode()
def generate(engine, dialogs, limit=48, batch=24):
    model, tok = engine
    answers = []
    for offset in range(0, len(dialogs), batch):
        prompts = [
            tok.apply_chat_template(x, add_generation_prompt=True, tokenize=False, enable_thinking=False)
            for x in dialogs[offset : offset + batch]
        ]
        inputs = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        pred = model.generate(**inputs, do_sample=False, max_new_tokens=limit, pad_token_id=tok.pad_token_id)
        answers.extend(
            x.strip() for x in tok.batch_decode(pred[:, inputs.input_ids.size(1) :], skip_special_tokens=True)
        )
    return answers


def evaluate(engine, seed, save=None):
    rows = examples("test", seed, 48)
    outputs = generate(engine, [messages(r) for r in rows])
    if save:
        save.mkdir(exist_ok=True, parents=True)
        (save / f"{seed}.json").write_text(compact(outputs))
    summary = score(rows, outputs)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=BASE, help="Base ID, adapter directory or adapter Hub ID")
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    engine = load_model(adapter=args.model)
    reports = []
    for seed in args.seed or SEEDS:
        summary = evaluate(engine, seed, args.save)
        sys.stdout.write(f"RESULT {seed} {compact(summary)}\n")
        reports.append(summary)
    rates = {
        k: sum(r[k] for r in reports) / sum(r[den] for r in reports)
        for k, den in [("both", "pairs"), ("exact", "cases"), ("collateral", "cases"), ("invalid", "cases")]
    }
    sys.stdout.write(f"MEAN {compact(rates)}\n")


if __name__ == "__main__":
    main()
