# M4 reproducibility notes

Start with the [blind packet](../../m4_hg_review/index.html) before reading the [outcome](../../m4_hg_review/SUMMARY.md) or [lab log](../../EXPERIMENT_LOG.md). The research checkpoint is D3. The intervention is entirely in the weights. All spoken calibration examples come from this frozen English model and its built-in speaker.

## Reconstruct the checkpoint

The [standalone edit](../../edits/m4_homographs/apply_m4_hg.py) needs Python, PyTorch and safetensors. It requires a new output directory and authenticates all five frozen files, edits six matrices on CPU, checks the changed count and verifies every output file digest. The frozen section contains float32 row/column values rendered with nine significant digits. The code that derived them is here so that the exact applied matrices and their mathematical origin can be inspected separately. Application requires no WAV, feature cache, prompt, scorer or text conversion.

These are the CLI calls made **inside a compute allocation** by [build.py](build.py). On ASPIRE use the warm worker below. Do not run them on the login node.

```sh
python edits/m4_homographs/apply_m4_hg.py --base-dir "$BASE" --output-dir "$EDIT"
python -m phonocode.verify_constraints --base-dir "$BASE" --edited-dir "$EDIT" --output-json "$REPORT"
python baselines/random_edit_control.py --base-dir "$BASE" --output-dir "$RANDOM_DIR" \
  --metadata runs/m4_random_control/matched_layers.json --seed 1337
python -m phonocode.verify_constraints --base-dir "$BASE" --edited-dir "$RANDOM_DIR" --output-json "$CONTROL_REPORT"
```

`matched_layers.json` contains just the changed entries of the candidate's verifier report. The random baseline samples fresh positions within each of these tensors and matches changed counts and L2 by tensor. It does not promise the same coordinates or L∞. [rebuild.py](rebuild.py) created two independent packages and checked them against the original search checkpoint, including file digests, tensor names, types and exact values. See [replication.json](../../runs/m4_final/replication.json) and each arm's `audit.json` and `constraints.json`.

## Worker and evaluation

From the repository root, with an active BatchMode socket and the existing offline environment, sync the code and start one worker only if the queue is empty.

```sh
experiments/m4_hg/sync.sh
ssh -o BatchMode=yes aspire2a 'cd /scratch/users/ntu/veer001/phonocode/repo && test -z "$(qstat -u veer001)" && qsub scripts/start_warm_worker.pbs'
```

After the new PBS job ID appears in the worker status, send one request at a time. The worker dispatches only operations listed in [worker.py](worker.py). Example for a fresh scratch checkpoint name, with Stage 0 already present on scratch.

```sh
scripts/remote_run.sh --no-sync --task probe --exp-id m4_repeat \
  --payload '{"target":"m4_hg","operation":"build"}'
scripts/remote_run.sh --no-sync --task probe --exp-id m4_repeat_random \
  --payload '{"target":"m4_hg","operation":"build","control_for":"m4_repeat"}'
for run in m4_repeat m4_repeat_random
do
  scripts/remote_run.sh --no-sync --task probe --exp-id "$run" --timeout 2400 --poll-interval 15 \
    --payload '{"target":"m4_hg","operation":"evaluate","group":"full"}'
done
scripts/remote_run.sh --no-sync --task probe --exp-id m4_repeat_comparison \
  --payload '{"target":"m4_hg","operation":"comparison","arms":[["m4_repeat","stage0_base","m4_repeat_random"]]}'
```

For confirmation use group `unseen` with checkpoint `base`, `m4_final` and `m4_random_control` in separate runs `m4_unseen_base`, `m4_unseen_final`, `m4_unseen_random` in that order. For a repeat, change both edited checkpoint names to the fresh names. The base run supplies the per-utterance reference WAVs. The two development pairs use `screen` instead. [contexts.py](contexts.py) writes separate supplementary inputs with the same two target definitions as dev. The Devanagari references are scoring metadata. Only the literal Roman input goes into TTS. No supplementary row is added to the official file.

[evaluate.py](evaluate.py) authenticates the checkpoint, confirms that each resident tensor to be replaced equals its base, then copies each complete changed tensor from disk. It verifies lossless loading, calls the existing `backend.eval_dev` once with no hooks, and restores the base in a finally block. Using the named state tensors avoids reloading extra runtime modules registered by Chatterbox after generation. Full evaluation supplies no prompt override. The frozen 48-row comparator is the archived Stage 0 WAV rescore. Its original per-utterance records are in [evidence](evidence/stage0_scored.jsonl). Confirmation uses live synthesis for all arms.

A supplementary `m4_live_base` run uses `{"target":"m4_hg","operation":"evaluate","group":"full","checkpoint":"base"}`. It checks the effect of scoring the in-memory generated audio instead of rereading PCM. Its comparison is stored separately in `runs/m4_final/paired_live.json`. The original Stage 0 comparator remains in `paired.json`. Neither changes the blind packet.

Use `scripts/remote_run.sh --no-sync --task shutdown --exp-id m4_shutdown` and verify `ssh -o BatchMode=yes aspire2a 'qstat -u veer001'` is empty. If walltime expires, wait for the old allocation to exit before resubmitting. A new job can reuse completed checkpoints and traces.

## Derivation and provenance

The steps below document the completed search. Rebuilding the selected edit from the pinned base does not repeat the search.

1. [trace.py](trace.py) captured read-only native inputs, token IDs and 25 Hz speech codes. The scratch caches and their named groups are listed below. [features.py](features.py) defines the hand-checked vowel landmarks and SVD projection. [geometry.py](geometry.py), [diagnose.py](diagnose.py) and [attention.py](attention.py) inspect frozen representations. The two S pairs were available for diagnostic screens. The U pairs were reserved for confirmation.
2. Each trial used operation `trial`, IDs `M4_01`, `M4_02`, `R0_03`, and `config.kind` from the [checkpoint ledger](evidence/checkpoints.csv). [construct.py](construct.py) implements the plan and sustain edits and dispatches B, C and D. [response.py](response.py) replayed the evaluated A1 checkpoint `m4_plan_a` for `M4_02` as `m4_response_a`. Its emitted history, read by the frozen model, contributes three nuisance directions to the A2 gate used in D2/D3. Early unguarded *diagnostic* proposals in the log were superseded by the guarded construction before any checkpoint was built.
3. [binding.py](binding.py) tests a lexical attention key. [flow.py](flow.py) reads unaltered S3Gen encoder states for `m4_flow` (trace and calibration) and `m4_flow_extra` (also carriers). [segments.py](segments.py) and [transition.py](transition.py) construct the three acoustic edits. [alignment.py](alignment.py) and [convolution.py](convolution.py) check frame alignment.
4. [bridge.py](bridge.py) chooses ordinary in-range IDs. [relay.py](relay.py) uses the bottom eigenvector of the summed second moments of scaled residuals and readout rows. [sequence.py](sequence.py) assembles natural carrier prefixes with a short native speech history for offline algebra. [continuation.py](continuation.py) constructs D3. The positive carrier set contains the dev Hindi event and h1–h6, and no U or S events. The detector is specific to this lexical neighborhood. No training loop or corpus fit is involved.
5. [export.py](export.py) proves that the chosen slices reconstruct **every** changed tensor before serializing them. On the local side, `python3 -m experiments.m4_hg.freeze runs/m4_export_i/export.json --check` verifies the shipped constants against that export. Scratch traces, checkpoints, the intermediate export and raw trial runs are left out of git. [ledger.py](ledger.py) reduces the paired search runs to the evidence CSVs. [layers.csv](evidence/layers.csv) covers each changed matrix, [screens.csv](evidence/screens.csv) the individual observations, and [intervals.csv](evidence/intervals.csv) the paired screen estimates.

| Trace run | Names passed to the trace operation |
| --- | --- |
| m4_trace | M4_01 M4_02 S1E S1H S2E S2H face price dress open front nasal negative R0_03 |
| m4_cal | h1 h2 h3 e1 e2 e3 eng decoy word end |
| m4_carriers | h4 h5 h6 e4 e5 |

## Auditing the evidence

[comparison.py](comparison.py) aligns IDs and checks texts. Each `paired.json` contains paired percentile intervals from the repository bootstrap, with 2,000 draws at seed 42. The `paired_prompts` analysis samples utterances. The supplementary `by_pair` analysis keeps the two senses together and samples words on dev or sentence pairs on U. `strict` requires both votes to be correct and `mean` gives half credit for one. The search and the small number of clusters limit what the intervals can establish.

[routing.py](routing.py) independently replays the unchanged native generation with read-only hooks. Every traced file must match the original WAV digest. A separate diagnostic substitutes only the text prefill while keeping the speech history from either member fixed. It reads raw classifier-free guidance logits for code 4621 against the best ordinary in-range row other than the six edited IDs. The five-frame window starts near the first /m/ CTC landmark. Fields `controlled_histories`, `frozen_histories` and `random_histories` contain D3, base and random results respectively, indexed first by the source of the fixed speech embeddings and then by the text. The controlled inputs are held identical across arms, including at positions where the random history embedding would otherwise differ. Frames singled out in the report are the first free-generation code differences between D3 and base on the respective prompt, or the first E/H divergence on S2. The windows were examined after selection. This diagnostic creates no audio and does not model the sampling filters. [acoustics.py](acoustics.py) measures short-interval F1/F2 movement under two Burg ceilings. A small movement cannot establish nasalization.

To check the packet in a clean checkout, use the standard library from the repo root. To regenerate it, all original WAVs must also be synced to their local run directories.

```sh
python3 -m experiments.m4_hg.review --check
(cd m4_hg_review && shasum -a 256 -c SHA256SUMS)
```

[Worker test results](evidence/tests.json) include the source hashes of the 40 experiment and edit modules. The CPU checks ran inside the allocation. The single isolated adapter-ceiling test was excluded so its module would never be imported.

The first command verifies run metadata, control matching, archived votes, packet order, answer key, every copied WAV and the hashes of any additional synced originals. The second checks the standalone packet's page and audio. Omitting `--check` rebuilds the page, PCM copies, manifest and [source digests](evidence/source_sha256.json). The order is randomized with a fixed seed across the six permutations, counterbalanced within each set. Labels remain hidden until requested. The local answer key is for blinding during listening, not access control.
