# M1 experiment guide

The production transform lives in [apply_m1.py](../../edits/m1_accent/apply_m1.py). Only the diagnostic variants need these probe files. Use the [experiment log](../../EXPERIMENT_LOG.md) for interpretation and [screens.csv](screens.csv) for the English per-prompt results. The CSV has the changed count, L2 and L∞ for each edited tensor, the experimental configuration, transcripts and acoustic measures. Rows with a random suffix refer to the matched perturbation of the corresponding candidate. A rest or full suffix reuses an already verified checkpoint.

## Running on ASPIRE

Use one Option B worker with the code from this branch and the pinned monolingual checkpoint. All commands below are for the local repository shell. Start only when the worker is idle. RPCs run under the project account on the allocated compute node. Give new experimental builds unique names. An existing output directory is never overwritten.

```sh
bash scripts/remote_run.sh --task probe --exp-id m1_example \
  --payload '{"target":"m1","operation":"trial","config":{"strength":0,"tap_axis":10},"ids":["M1_04","M1_08","R0_03"]}'
```

The sample builds and verifies an experimental tap edit, runs the original harness on the listed prompts, builds a norm- and count-matched random control, verifies it, and repeats the evaluation. The ordinary RPC pull covers the experiment's directory. Retrieve the corresponding sibling folder with the project SSH settings.

```sh
mkdir -p runs/m1_example_random
rsync -az -e 'ssh -o BatchMode=yes' aspire2a:/scratch/users/ntu/veer001/phonocode/runs/m1_example_random/ runs/m1_example_random/
python3 experiments/m1/report.py m1_example m1_example_random
```

Listen to the WAVs in both folders. The report columns after each ID are English WER, IPA PER, speaker similarity, duration, nPVI, diphthong rate, tap rate, CTC sequence and, for a recognition error, the Whisper transcript. Missing denominators are shown as a dash. The seed, text, conditioning files and generation settings remain those of the harness.

## From read-only probes to static parameters

- `trace.py` records the generated speech suffix and the actual residual stream. Use the default lines, then the lines in `vowels.json` and `connected.json`, under experiment IDs `m1_trace_aligned`, `m1_vowels` and `m1_connected`. Positions are approximate 25 Hz indices derived from 50 Hz CTC spikes. The fixed prompt prefix is excluded. `anchors.json` records the original contrast lists and indices.
- `check.py`, `lens.py`, `gates.py` and `directions.py` inspect the T3 dictionaries, next-code probabilities, signed SwiGLU responses and the final RMSNorm-scaled readout. `timing.py` and `tempo.py` inspect the attention to text in short and paced contrasts. `native.py` and `text_basis.py` distinguish learned symbols from placeholder-like rows.
- `trajectory.py`, `measure.py`, `nucleus.py`, `flow_features.py`, `flow_gates.py` and `spectral.py` inspect vowel nuclei and decoder representations. The transfer vectors come from explicitly labeled phonetic regions. `pivot.py`, `tap_key.py`, `flat.py` and `flow_axis.py` use projections onto orthogonal complements of protected phonetic categories. `export.py` checks the stored diagnostic constants against the corresponding synced reports.
- `variants.py` is the offline transform for the screens. Parameter updates are arithmetic on frozen tensors. The base model stays in memory during verification. `diagnose.py` reloads each changed tensor from disk and checks it bit-for-bit before invoking the original evaluation harness. It restores the base in a finally block. No probe hooks are registered for evaluation.
- `build.py` calls the project checkpoint verifier, checks the edit source separately using the project's forbidden-symbol list, and compares immutable files by SHA-256. `comparison.py` applies the same paired bootstrap to final versus random. `transfer.py` is the separate, post-selection check with six new sentences. These do not enter the 48-prompt statistics.

The activation caches live in project scratch. No calibration speech, learned adapter or runtime intervention is needed to apply the final edit.

## Additional checks

- `coordinates.py` records inputs to the T3 MLPs from the same short lists, after checking the generated code IDs. `selectivity.py` and `vowel_selectivity.py` calculate responses of the candidate detectors. `subspaces.py` exports the requested coordinates. Use `phases: true` for whole, early and tail keys. `refine.py` compares the two factors in the original gated units. The connected diagnostic utterances are scored separately from the isolated words that define the directions.
- `rhythm.py` compares duration and segment effects in the reference encoder mathematically. It never passes its diagnostic lists to synthesis. `coronals.json` is an ordinary trace request for the new t contrasts.
- `word_motion.py` and `burst.py` read existing WAVs on the worker. They return landmark measurements alongside the official results. `motion_report.py` pairs named words across all three arms. FACE and GOAT refer to the vowel families in “take” and “open”. An F1/F2 trajectory is a check on glide movement, subject to timing and formant-tracking errors. A detected burst does not establish a particular tongue position.
- `screen_ci.py` computes separate paired intervals for every completed short screen against Stage 0 and its own matched random control. `ledger.py --intervals <experiment_id>` updates the local per-prompt CSV and the interval CSV. Since many configurations were examined on the same development material, the intervals are descriptive.
- `replicate.py` independently recomputes the standalone transform on the worker, compares the frozen inputs before and after, and checks byte-level tensor equality with both the screened checkpoint and its final build. It also runs a scalar-buffer checksum regression test.

## More selective checks

- `acoustic_keys.py` measures the nonlinearity of each native S3Gen speech-encoder FFN. `release.py` uses the same read-only inputs to compare release frames. `acoustic_export.py` exports just the chosen contrast vectors. `register.py` checks the signs of T3 reference projection contributions across two isolated pairs, then across both ordinary projection calls with `shared` enabled.
- `countertrace.py` reuses the original short contrasts with a verified checkpoint. This separates the T3 code decision from the resulting IPA and release lag. `stress.py` tests consistency of the existing text-table stress directions. `ternary.py` checks the eight base-three digits of each acoustic ID against both the frozen dictionaries and the short-list LPC landmarks.
- The word-level analyses use the original 24 kHz outputs. To compare an additional checkpoint on the same valid word tracks, include its run in the `runs` field of the `word_motion` probe. To restrict a probe to a short screen, pass its exact prompt IDs. The worker always includes Stage 0 as the first arm.
