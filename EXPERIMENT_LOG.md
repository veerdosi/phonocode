# PhonoCode Experiment Log

Record hypotheses, targeted modules, perturbation norms/sparsity, dev metrics (Dual-ASR, LM-free CTC, speaker similarity, CTC-IPA phonological metrics, nPVI), and listening notes for every milestone edit.

| Date (UTC) | Exp ID | Milestone | Edit Script | Changed Params / L2 | Key Dev Metrics (`n=48`, rescored) | Listening Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 2026-12-30 | `stage0_base` | Stage 0 Baseline | _None (frozen monolingual base `5bb1f6ee`)_ | `0 / 0.0` | `R0` EN WER `0.0%` (IPA PER `12.9%`, diph `70.8%`, flap `17.0%`); `M1` EN WER `0.0%` (IPA PER `46.5%`, diph `55.2%`, flap `18.7%`, nPVI `52.9`); `M2` HI WER `62.9%` / CTC HI CER `41.5%` / `m2_target_ipa_per` `51.5%`; `M3` HI WER `68.1%` / CTC HI CER `39.6%` / v3 CER `27.9%`; `M4` HI WER `49.4%` / CTC HI CER `38.8%` / `m4_homograph_acc` `37.5%` (`0/4` pairs); halluc `0.0%`; speaker sim `1.000` | 15-clip packet in `stage0_listen/` (`stage0_listen/MANIFEST.md`); `EnTokenizer` audit in `runs/stage0_base/tokenizer_audit.json` (1.48 chars/tok Hindi vs 1.74 English) |
