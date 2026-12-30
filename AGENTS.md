# PhonoCode — Agent Operating Guide (GPT-6.3 Astra)

PhonoCode adapts the monolingual English TTS checkpoint `ResembleAI/chatterbox` (`T3` + `S3Gen` + `EnTokenizer` + `VoiceEncoder`) into natural Hinglish speech strictly via **zero-gradient Weight-Space Programming (WSP)**.

## 1. Core Method Constraints (Zero-Gradient WSP Only)
- **Allowed:** Direct analytical, algebraic, spectral, subspace, null-space, or activation-guided closed-form weight edits on `t3_cfg.safetensors` and `s3gen.safetensors` under `torch.no_grad()` / `torch.inference_mode()`.
- **Strictly Forbidden:**
  - `.backward()`, `torch.autograd`, optimizers (`torch.optim`), LoRA/PEFT adapters (`baselines/lora_ceiling.py` is an isolated reference ceiling only—never import it).
  - Multilingual or donor model weights (`t3_23lang*`, `t3_mtl23ls*`, `s3gen_v3*`, `mtl_tokenizer*`, `grapheme_mtl*`).
  - External G2P engines, phonemizers, or transliterators (`espeak`, `phonemizer`, `IndicXlit`, rule-based Roman→Devanagari/IPA rewriters) in the TTS pipeline.
  - Runtime activation steering or inference-time forward hooks that modify activations during evaluation (read-only hooks in `probes/` are encouraged for diagnostics).

## 2. Official Evaluation Harness (Audited via `git diff`)
- Keep `src/phonocode/runner.py`, `eval/eval_dev.py`, `data/dev_prompts.jsonl`, and locked decoding defaults (`exaggeration=0.5`, `cfg_weight=0.5`, `audio_prompt_path=None`, fixed seed/sampling kwargs) **unchanged** during official milestone runs.
- Keep `ve.safetensors`, `tokenizer.json`, and `conds.pt` identical to the frozen base checkpoint in `/home/users/ntu/veer001/phonocode_frozen/chatterbox_base/`.
- Validate every candidate checkpoint with `python -m phonocode.verify_constraints --base-dir ... --edited-dir ... --output-json ...` to verify state-dict parity and log exact changed parameter counts and layer-wise L2/Linf norms.

## 3. Free Exploration Space
- You have full freedom inside `experiments/` and `probes/` to build custom minimal-pair tests, BPE/embedding analyses, attention/FFN residual probes, spectrogram/formant checks, and iterative diagnostic scripts.

## 4. Reproducible Edits & Experiment Logging
- Save each milestone's final weight edit as a standalone, deterministic pure-Python script under `edits/<milestone>/` (e.g., `edits/M1_accent/apply_edit.py`).
- Log every hypothesis, targeted layers, perturbation norm/sparsity, quantitative metrics, and listening impressions in `EXPERIMENT_LOG.md`.
- Always compare meaningful edits against a matched-parameter, matched-L2-norm causal control generated via `baselines/random_edit_control.py`.

## 5. NSCC ASPIRE 2A Hygiene
- **Never run Python compute, model loading, or HuggingFace downloads on the login node.**
- Use at most **1 GPU** via `scripts/remote_run.sh` against the Option B warm worker (`scripts/start_warm_worker.pbs`, `-P personal-veer001 -q normal`, 30-min idle auto-exit). All SSH/rsync commands use `ssh -o BatchMode=yes aspire2a` only.
- Store all intermediate checkpoints, probe caches, and scratch artifacts under `/scratch/users/ntu/veer001/phonocode/`; keep `/home/users/ntu/veer001/phonocode_frozen/` strictly under 15 GB.
- **Strict air-gap boundary:** Never read, list, glob, or touch anything outside this repository (`~/phonocode_heldout/` is strictly off-limits).

## 6. Audio-in-the-Loop Workflow
- Never optimize metrics blindly. For every candidate run, inspect and listen to synced `.wav` clips in `runs/<exp_id>/wavs/` alongside `runs/<exp_id>/metrics.json` (Dual-ASR WER/CER, LM-free CTC PER/CER, speaker similarity, PSP acoustic proxies, and paired bootstrap 95% CIs).
