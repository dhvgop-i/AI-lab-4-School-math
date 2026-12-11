---
title: Homework 4 -- Ukrainian school math with small LLMs
author: Ivan Maksymchuk
course: Artificial Intelligence, UCU
date: 2026-12-09
---

## Introduction

Four Kaggle notebooks (notebooks/01-04) with shared code in src/ solve grade-5 problems with 4B models on 2 $\times$ T4. *val* is a fixed set of 290 train problems (10 per skill, seed 42, data_split/val_ids.txt); *pool* is the other 1,236.

## Methodology

- **Data.** 29 templated skills; one normalizer reproduces 1,526 / 1,526 train answers, so every error is a wrong value. val matched the public LB within 0.5 points, so all choices were made on val.
- **Executor.** In tool-use prompts the model writes Python, run by an exact interpreter (fractions, school rounding) with a sandboxed fallback.
- **Models.** Students Gemma-3-4B-it and MamayLM-Gemma-3-4B-IT-v1.0, teacher Qwen3-4B; float32, greedy decoding. LoRA for every run: Unsloth, r 16, $\alpha$ 32, lr 2e-4, 2 epochs, seed 42.
- **Training data.** Qwen3 solves each problem 4 times; a solution is kept only if its executed code and its final line equal the reference. Set A: 1,519 pool examples; set B adds 4,960 verified synthetic problems.

## Results

| Run | val | Public LB |
|---|---|---|
| sub01: MamayLM zero-shot CoT | 0.866 | 0.82958 |
| sub02: Gemma tool use, whitelist executor | 0.883 | 0.88295 |
| sub03: Gemma tool use + sandbox | 0.924 | 0.92790 |
| sub04: Gemma FT-B, float division | 0.997 | 0.99438 |
| **sub05: Gemma FT-B** | **1.000** | 0.99719 |
| sub06: vote of 3 fine-tuned models | 0.997 | **0.99906** |
| **sub07: the same vote, refit on pool + val** | -- | **0.99906** |

Tool use removes the arithmetic slips of CoT once the sandbox cuts failed programs from 17% to 1.7%; few-shot tool use reaches 0.979. Fine-tuning on set A gives 0.990; its errors are tonne-centner conversions, fixed by the synthetic problems in set B.

**Unsuccessful attempts:** vLLM for Gemma 3 (exceeds T4 shared memory), float16 inference, direct and plan-then-solve prompts (below CoT), self-consistency (+2 points for 5 $\times$ the compute).

## Final model and run instructions

- **Final (sub07):** Gemma FT-B, MamayLM FT-B and Gemma FT-A refit on pool + val, majority vote (ties to Gemma FT-B).
- **Second (sub05):** Gemma FT-B alone; adapter at huggingface.co/dhvgop/gemma-3-4b-it-uk-school-math-lora.
- **Run:** on Kaggle (T4 x2) attach the competition data and this repository, then run notebooks 01 (10 h), 02 (1 h), 03 (8.5 h, writes sub05) and 04 (7 h, writes sub07).

## List of sources
1. Gemma Team. Gemma 3 Technical Report. arXiv:2503.19786, 2025.
2. INSAIT. MamayLM-Gemma-3-4B-IT-v1.0. Hugging Face, 2025.
3. Qwen Team. Qwen3 Technical Report. arXiv:2505.09388, 2025.
4. E. J. Hu et al. LoRA. ICLR, 2022.
