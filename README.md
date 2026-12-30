# PhonoCode

**PhonoCode** transforms the monolingual English TTS checkpoint `ResembleAI/chatterbox` (~0.5B: `T3` Transformer + `S3Gen` 24 kHz decoder + `EnTokenizer` + `VoiceEncoder`) into a natural Hinglish (Hindi–English code-switched) TTS model strictly via **zero-gradient Weight-Space Programming (WSP)**.

## Strict Research & HPC Constraints

1. **Monolingual Base Only:** Only the 5 pinned files from `ResembleAI/chatterbox` (`ve.safetensors`, `t3_cfg.safetensors`, `s3gen.safetensors`, `tokenizer.json`, `conds.pt`) are permitted. All multilingual files (`mtl_*`, `t3_23lang*`, `t3_mtl23ls_*`) are explicitly rejected.
2. **Air-Gapped Held-Out Set:** Never read, inspect, list, or touch `~/phonocode_heldout/`. All development and diagnostics run exclusively on the disjoint 48-utterance dev suite in `data/dev_prompts.jsonl`.
3. **NSCC ASPIRE 2A Policy:** Zero compute, pip builds, model loading, or large HuggingFace downloads on the login node. All remote commands use `ssh -o BatchMode=yes aspire2a` and `rsync -e "ssh -o BatchMode=yes"`.
4. **Storage Hygiene:**
   - `/home/users/ntu/veer001/phonocode_frozen/` — Frozen base checkpoint (5 pinned files + `MANIFEST.sha256`) and approved milestone deltas only (`<15 GB`).
   - `/scratch/users/ntu/veer001/phonocode/` — Python 3.11 venv, HF/pip/torch caches, Lustre warm-worker RPC queues, candidate deltas, probes, and eval artifacts.

## Repository Layout

- `config/hpc.yaml`, `hpc/`, `scripts/`: ASPIRE 2A Option B persistent 1-GPU warm-worker, Lustre JSON RPC, 1-CPU asset download job, and local `remote_run.sh` client.
- `src/phonocode/`: Pinned monolingual Chatterbox wrapper, locked deterministic decoding (`exaggeration=0.5`, `cfg_weight=0.5`), and constraint verifier.
- `data/`, `eval/`: 48-utterance disjoint Hinglish/English dev suite (`M1`–`M4` + `R0`) and evaluation suite (ASR WER/CER, speaker similarity, PSP acoustic diagnostics, paired bootstrap 95% CIs).
- `baselines/`, `probes/`: Matched-parameter/matched-norm random-edit baseline, strictly isolated Swarlekha-style `T3` LoRA ceiling, and read-only `T3` + `S3Gen` PyTorch forward-hook probes.
