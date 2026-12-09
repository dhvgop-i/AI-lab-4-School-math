"""Batched, resumable generation with two engines.

  engine="vllm" : fast engine for Kaggle GPUs
  engine="hf"   : plain transformers; CPU smoke tests and GPU fallback

Several strategies can be run with one model load (``--strategy P1,P3,P4``); ``{strategy}`` in
``--out`` is replaced by each strategy name. Results are appended to a JSONL cache (one line per
id x sample); re-running the same command skips finished ids, so a restarted job resumes.

Note on Kaggle T4: vLLM refuses float16 for Gemma 3 (numerical instability) and its default Triton
attention kernel needs more shared memory than a T4 has in float32, so Gemma runs either in vLLM
float32 with FLEX_ATTENTION (``--attn-backend FLEX_ATTENTION``) or in transformers float32.

Example:
  python -m src.infer --model mamay --strategy P2,P4 --split val --engine hf --dtype float32 \
      --out "runs/val/mamay__{strategy}__hf_fp32.jsonl"
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import data  # noqa: E402
from src.prompts import KAGGLE_MODEL_IDS, MODELS, STRATEGIES  # noqa: E402


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


@dataclass
class Sampling:
    n: int = 1
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    max_new_tokens: int = 512


def load_rows(split: str, limit: int | None) -> list[dict]:
    if split == "val":
        df, _ = data.get_split()
    elif split == "test":
        df = data.load_test()
    elif split == "pool":
        _, df = data.get_split()
    elif split == "synth":  # our own synthetic problems (src/synth/generate.py)
        import pandas as pd
        df = pd.read_json(os.environ.get("HW4_SYNTH", data.ROOT / "runs/synth/problems.jsonl"), lines=True,
                          dtype={"answer": str})
    else:
        raise ValueError(split)
    if limit:
        # first `limit` rows round-robin over skills, so small runs cover all skills
        df = df.assign(_r=df.groupby("skill").cumcount()).sort_values(["_r", "skill"]).head(limit)
    return df[["id", "skill", "statement"]].to_dict("records")


def read_done(path: Path) -> set[tuple[str, int]]:
    if not path.exists():
        return set()
    with path.open() as f:
        return {(r["id"], r["sample"]) for r in map(json.loads, f) if r.get("text") is not None}


class HFEngine:
    def __init__(self, model_id: str, dtype: str, adapter: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        kw = {"device_map": "auto" if torch.cuda.is_available() else "cpu"}
        if torch.cuda.device_count() > 1:
            # split weights evenly and leave room for activations / KV cache on every GPU
            cap = os.environ.get("HW4_GPU_MEM", "9GiB")
            kw["max_memory"] = {i: cap for i in range(torch.cuda.device_count())} | {"cpu": "30GiB"}
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=getattr(torch, dtype), **kw).eval()
        if adapter:  # fine-tuned LoRA: merge it into the (fp32) base weights
            from peft import PeftModel
            n_before = sum(p.double().sum().item() for n, p in self.model.named_parameters() if "q_proj" in n)
            peft = PeftModel.from_pretrained(self.model, adapter)
            n_lora = sum(1 for n, _ in peft.named_modules() if n.endswith("lora_A"))
            self.model = peft.merge_and_unload().eval()
            n_after = sum(p.double().sum().item() for n, p in self.model.named_parameters() if "q_proj" in n)
            print(f"merged adapter {adapter}: {n_lora} LoRA modules, q_proj checksum change {n_after - n_before:.4g}",
                  flush=True)
            if n_lora == 0 or n_after == n_before:
                raise RuntimeError("adapter did not change the model (module names do not match?)")

    def generate(self, prompt_ids: list[list[int]], sp: Sampling) -> list[list[tuple[str, int]]]:
        """Generate for a batch; on CUDA out-of-memory split the batch in halves and retry."""
        try:
            return self._generate(prompt_ids, sp)
        except self.torch.OutOfMemoryError:
            if len(prompt_ids) == 1:
                raise
            self.torch.cuda.empty_cache()
            half = len(prompt_ids) // 2
            print(f"  OOM at batch {len(prompt_ids)} -> {half} + {len(prompt_ids) - half}", flush=True)
            return self.generate(prompt_ids[:half], sp) + self.generate(prompt_ids[half:], sp)

    def _generate(self, prompt_ids: list[list[int]], sp: Sampling) -> list[list[tuple[str, int]]]:
        torch = self.torch
        pad = self.tok.pad_token_id
        width = max(map(len, prompt_ids))
        ids = torch.tensor([[pad] * (width - len(p)) + p for p in prompt_ids])
        mask = (torch.arange(width)[None, :] >= torch.tensor([width - len(p) for p in prompt_ids])[:, None]).long()
        kw = dict(max_new_tokens=sp.max_new_tokens, num_return_sequences=sp.n, pad_token_id=pad)
        if sp.temperature > 0:
            kw.update(do_sample=True, temperature=sp.temperature, top_p=sp.top_p, top_k=sp.top_k or None)
        else:
            kw.update(do_sample=False, top_p=None, top_k=None, temperature=None)
        with torch.no_grad():
            out = self.model.generate(input_ids=ids.to(self.model.device),
                                      attention_mask=mask.to(self.model.device), **kw)
        gen = out[:, width:].cpu()
        res = []
        for i in range(len(prompt_ids)):
            samples = []
            for j in range(sp.n):
                seq = gen[i * sp.n + j]
                n_tok = int((seq != pad).sum())
                samples.append((self.tok.decode(seq, skip_special_tokens=True), n_tok))
            res.append(samples)
        return res


class VLLMEngine:
    def __init__(self, model_id: str, dtype: str, tp: int, max_model_len: int, attn_backend: str | None):
        from vllm import LLM

        kw = dict(model=model_id, dtype=dtype, tensor_parallel_size=tp, max_model_len=max_model_len,
                  gpu_memory_utilization=0.90, seed=0)
        if "qwen" not in model_id.lower():
            kw["limit_mm_per_prompt"] = {"image": 0}
        if attn_backend:
            os.environ["VLLM_ATTENTION_BACKEND"] = attn_backend
            try:
                self.llm = LLM(**kw, attention_config={"backend": attn_backend})
                return
            except TypeError:
                log("attention_config not accepted, relying on VLLM_ATTENTION_BACKEND")
        self.llm = LLM(**kw)

    def generate(self, prompt_ids: list[list[int]], sp: Sampling) -> list[list[tuple[str, int]]]:
        from vllm import SamplingParams

        params = SamplingParams(n=sp.n, temperature=sp.temperature, top_p=sp.top_p, top_k=sp.top_k or -1,
                                max_tokens=sp.max_new_tokens, seed=0 if sp.temperature > 0 else None)
        outs = self.llm.generate([{"prompt_token_ids": p} for p in prompt_ids], params, use_tqdm=False)
        return [[(c.text, len(c.token_ids)) for c in o.outputs] for o in outs]


def render(tok, messages: list[dict], model_id: str) -> list[int]:
    """Chat template -> token ids with exactly one BOS (the template already contains it)."""
    kw = {"enable_thinking": False} if "qwen" in model_id.lower() else {}
    text = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, **kw)
    return tok(text, add_special_tokens=False)["input_ids"]


def run_strategy(engine, tok, model_id: str, args, strategy: str, rows: list[dict], sp: Sampling) -> None:
    out = Path(args.out.replace("{strategy}", strategy))
    out.parent.mkdir(parents=True, exist_ok=True)
    done = read_done(out)
    todo = [r for r in rows if any((r["id"], s) not in done for s in range(sp.n))]
    log(f"strategy={strategy} rows={len(rows)} todo={len(todo)} n={sp.n} T={sp.temperature} -> {out}")
    if not todo:
        return
    build = STRATEGIES[strategy]
    chunk_size = max(1, args.chunk // sp.n) if args.engine == "hf" else args.chunk
    total_tok, t0 = 0, time.time()
    for start in range(0, len(todo), chunk_size):
        chunk = todo[start:start + chunk_size]
        prompt_ids = [render(tok, build(r), model_id) for r in chunk]
        results = engine.generate(prompt_ids, sp)
        with out.open("a") as f:
            for r, samples in zip(chunk, results):
                for s, (text, n_tok) in enumerate(samples):
                    total_tok += n_tok
                    f.write(json.dumps({"id": r["id"], "sample": s, "model": args.model, "strategy": strategy,
                                        "text": text, "n_tokens": n_tok}, ensure_ascii=False) + "\n")
        el = time.time() - t0
        log(f"  {strategy} [{min(start + chunk_size, len(todo))}/{len(todo)}] gen_tok={total_tok} "
            f"tok/s={total_tok / max(el, 1e-9):.0f} elapsed={el:.0f}s")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="gemma / mamay / qwen, or a HF id / local path")
    ap.add_argument("--strategy", default="P2", help="comma-separated strategy names")
    ap.add_argument("--split", default="val", choices=["val", "test", "pool", "synth"])
    ap.add_argument("--engine", default="vllm", choices=["vllm", "hf"])
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--attn-backend", default=None)
    ap.add_argument("--n", type=int, default=1, help="samples per problem")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--max-model-len", type=int, default=3072)
    ap.add_argument("--chunk", type=int, default=256, help="rows per generate call (heartbeat/resume)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--kaggle-ids", action="store_true", help="use ungated mirrors of model ids")
    ap.add_argument("--adapter", default=None, help="LoRA adapter dir to merge (HF engine only)")
    ap.add_argument("--out", required=True, help="output path; may contain {strategy}")
    args = ap.parse_args(argv)

    strategies = args.strategy.split(",")
    unknown = [s for s in strategies if s not in STRATEGIES]
    if unknown:
        raise SystemExit(f"unknown strategies: {unknown}")
    model_id = (KAGGLE_MODEL_IDS if args.kaggle_ids else MODELS).get(args.model, args.model)
    rows = load_rows(args.split, args.limit)
    sp = Sampling(args.n, args.temperature, args.top_p, args.top_k, args.max_new_tokens)

    pending = [s for s in strategies
               if any((r["id"], k) not in read_done(Path(args.out.replace("{strategy}", s)))
                      for r in rows for k in range(sp.n))]
    log(f"model={model_id} split={args.split} engine={args.engine} dtype={args.dtype} tp={args.tp} "
        f"attn={args.attn_backend} strategies={strategies} pending={pending}")
    if not pending:
        log("nothing to do")
        return

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    t0 = time.time()
    engine = (VLLMEngine(model_id, args.dtype, args.tp, args.max_model_len, args.attn_backend)
              if args.engine == "vllm" else HFEngine(model_id, args.dtype, args.adapter))
    log(f"engine ready in {time.time() - t0:.0f}s")
    for s in pending:
        run_strategy(engine, tok, model_id, args, s, rows, sp)
    log("done")


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
