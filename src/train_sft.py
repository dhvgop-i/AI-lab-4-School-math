"""LoRA SFT of Gemma-3-4B-it / MamayLM-4B on verified teacher solutions (Unsloth, one T4).

    python -m src.train_sft --model gemma --data runs/sft/A.jsonl --out runs/ft/gemma_A [--load-4bit] [--max-steps 5]

Unsloth is used because it handles Gemma 3's float16 overflow on the T4 (no bfloat16 there).
LoRA on all linear layers of the language model (vision tower frozen), loss on the assistant turn only.
Saves the adapter (runs/ft/<name>/adapter), the training log (train_log.json) and the config.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.prompts import KAGGLE_MODEL_IDS  # noqa: E402

CONFIG = dict(r=16, lora_alpha=32, lora_dropout=0.0, lr=2e-4, epochs=2, batch=4, grad_accum=4,
              warmup_ratio=0.03, scheduler="cosine", max_seq_len=1024, weight_decay=0.01, seed=42)


def to_text(messages: list[dict], tok) -> str:
    # the trainer adds <bos> itself, so drop the one from the chat template
    return tok.apply_chat_template(messages, tokenize=False).removeprefix(tok.bos_token or "<bos>")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemma", choices=["gemma", "mamay"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--load-4bit", action="store_true", help="QLoRA fallback if 16-bit LoRA does not fit")
    ap.add_argument("--max-steps", type=int, default=-1, help="smoke test")
    ap.add_argument("--epochs", type=float, default=CONFIG["epochs"])
    args = ap.parse_args()

    import unsloth  # noqa: F401  (must be imported before transformers/trl)
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastModel
    from unsloth.chat_templates import train_on_responses_only

    cfg = dict(CONFIG, epochs=args.epochs, load_in_4bit=args.load_4bit, base_model=KAGGLE_MODEL_IDS[args.model],
               data=args.data)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    model, tok = FastModel.from_pretrained(cfg["base_model"], max_seq_length=cfg["max_seq_len"],
                                           load_in_4bit=args.load_4bit, full_finetuning=False)
    model = FastModel.get_peft_model(
        model, finetune_vision_layers=False, finetune_language_layers=True, finetune_attention_modules=True,
        finetune_mlp_modules=True, r=cfg["r"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"],
        bias="none", random_state=cfg["seed"])
    text_tok = getattr(tok, "tokenizer", tok)

    rows = [json.loads(line) for line in open(args.data)]
    ds = Dataset.from_list([{"text": to_text(r["messages"], text_tok)} for r in rows]).shuffle(seed=cfg["seed"])
    trainer = SFTTrainer(
        model=model, tokenizer=tok, train_dataset=ds,
        args=SFTConfig(dataset_text_field="text", per_device_train_batch_size=cfg["batch"],
                       gradient_accumulation_steps=cfg["grad_accum"], num_train_epochs=cfg["epochs"],
                       max_steps=args.max_steps, learning_rate=cfg["lr"], lr_scheduler_type=cfg["scheduler"],
                       warmup_ratio=cfg["warmup_ratio"], weight_decay=cfg["weight_decay"], optim="adamw_8bit",
                       logging_steps=5, seed=cfg["seed"], report_to="none", output_dir=str(out / "ckpt"),
                       save_strategy="no", dataset_num_proc=1))  # max length comes from FastModel
    trainer = train_on_responses_only(trainer, instruction_part="<start_of_turn>user\n",
                                      response_part="<start_of_turn>model\n")
    stats = trainer.train()
    model.save_pretrained(str(out / "adapter"))
    tok.save_pretrained(str(out / "adapter"))
    cfg.update(examples=len(rows), train_runtime_s=round(time.time() - t0), train_loss=stats.training_loss,
               steps=stats.global_step)
    (out / "train_log.json").write_text(json.dumps(trainer.state.log_history, indent=1))
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    print("TRAIN DONE", json.dumps(cfg))


if __name__ == "__main__":
    main()
