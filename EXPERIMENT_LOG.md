# PhonoCode Experiment Log

Record hypotheses, targeted modules, perturbation norms/sparsity, dev metrics (Dual-ASR, LM-free CTC, speaker similarity, PSP proxies), and listening notes for every milestone edit.

| Date (UTC) | Exp ID | Milestone | Edit Script | Changed Params / L2 | Key Dev Metrics (`n=48`) | Listening Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 2026-12-30 | `stage0_base` | Stage 0 Baseline | _None (frozen monolingual base `5bb1f6ee`)_ | `0 / 0.0` | `R0` EN WER `1.7%` (IPA PER `13.0%`); `M1` EN WER `2.0%` (IPA PER `46.6%`, nPVI `52.9`); `M2` HI WER `62.9%` (IPA PER `51.5%`); `M3` HI WER `68.1%` (IPA PER `58.3%`); `M4` HI WER `47.3%` (homograph pair acc `0/4 = 0.0%`, silent trans `25.0%`); speaker sim `1.000`; sanity `48/48` | 15-clip packet exported to `stage0_listen/` (`stage0_listen/MANIFEST.md`); `EnTokenizer` audit in `runs/stage0_base/tokenizer_audit.json` (1.48 chars/tok Hindi vs 1.74 English) |
