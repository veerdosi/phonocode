# M4 · Can the same spelling switch languages?

**Listen first.** Open [the blind page](index.html) with its audio folder beside it. Judge the highlighted word, the next word and the speaker separately. Save the ratings before revealing the labels. The notes below are my unblinded observations. No human panel has rated this packet.

## Finding

**Partial control of the speech codes. Reliable natural pronunciation remains unproven.** The static edit moves *main* in “Aaj shaam ko main office…” away from English *mine* while preserving “main branch” and all six English regressions byte for byte. I hear a more open, steady “mae” in the edited Hindi line. I cannot confirm a sustained nasal /ɛ̃ː/. The later *mein* in the English example still sounds like English *main*.

The scorer accepted 2/6 unseen pairs, compared with 0/6 for both references. The two new Hindi passes come with an audible loss of /ɡ/ in one sentence and an extra syllable in the other pair’s English sentence. **I judged 0/6 unseen pairs clean by ear** when requiring both senses and intact surrounding speech. The other three Hindi homographs are unchanged. Keep this checkpoint for inspection only.

## What changed

The model has already read the full text when it generates speech. In a development pair beginning “Subah main…”, the causal text state at *ain* is identical, yet the speech state diverges according to the completion. A change to a text embedding alone would apply to both senses. D3 instead gives the decoder optional speech codes for a different realization of this particular /m/ transition.

1. **Detect the context.** Two existing T3 block 16 MLP units, 26 and 1524, use a difference of SiLU responses. Their inputs combine the lexical neighborhood with a Hindi carrier contrast, projected away from English, adjacent phases, prompt and null-branch features. The opposed down columns send a bounded signal along a low-energy residual direction.
2. **Keep the speech history coherent.** Six existing in-range speech-head rows can win at the /m/, vowel and subsequent phases. Their history embeddings duplicate native codes, so an alternate output can feed T3 a familiar history. The original rows remain available. The continuation reads the preceding phase. The model can skip, shorten or misplace the sequence.
3. **Render a different vowel.** The same six S3Gen flow embedding rows use this model’s English /m/ and pre-nasal vowel transitions from “Please say men again” and “Many men went home”, with part of the original release. The edit has no text front end, runtime branch, hook or code substitution. The control changes the same count in each tensor at the same L2 norm, with independently randomized coordinates and values.

| Ordinary speech ID | 409 | 4621 | 418 | 328 | 2596 | 436 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| T3 history copied from | 1400 | 1949 | 5834 | 4795 | 2373 | 1499 |
| Flow row copied from | 4311 | 734 | 5108 | 737 | 2192 | 60% 2192 + 40% 1499 |

The six IDs were selected for low history-embedding norm and absence from the calibration histories. They have no reserved status. Specialization to a short sequence from M4_02 is a real source of overfitting. The experiment shows what this particular routing strategy can do on this speaker and seed.

## Official development evaluation

The four homographs account for **8 of the 12 M4 prompts** in the locked 48. The scorer combines an orthographic vote with an IPA vote and accepts a positive sum. Both search the whole utterance, so a hit need not indicate a natural target word. The table uses unmodified scorer outputs. A complete pair requires both senses to pass.

D3 passes the original *main* pair. It gets **4/8 readings and 1/4 complete pairs** against 3/8 and 0/4 on Stage 0 and 2/8 and 0/4 on random. The improved reading relative to Stage 0 is M4_02. Relative to random, D3 also retains English *sun*. No other pairs pass.

| Endpoint | n | Base | Random | Edit | Δ vs base [95% CI] | Δ vs random [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Correct readings | 8 | 0.375 | 0.250 | 0.500 | +0.125 [0.000, 0.375] | +0.250 [0.000, 0.625] |
| Readings, pair clusters | 4 | 0.375 | 0.250 | 0.500 | +0.125 [0.000, 0.375] | +0.250 [0.000, 0.500] |
| Both senses, pair clusters | 4 | 0.000 | 0.000 | 0.250 | +0.250 [0.000, 0.750] | +0.250 [0.000, 0.750] |
| M4 Hindi WER | 12 | 0.494 | 0.646 | 0.446 | -0.047 [-0.083, -0.013] | -0.199 [-0.266, -0.139] |
| M4 CTC Hindi CER | 12 | 0.388 | 0.389 | 0.369 | -0.018 [-0.051, 0.004] | -0.019 [-0.074, 0.036] |
| M4 IPA PER | 12 | 0.449 | 0.503 | 0.466 | +0.017 [-0.016, 0.067] | -0.037 [-0.097, 0.012] |
| M4 v3 CER | 12 | 0.594 | 0.495 | 0.580 | -0.014 [-0.046, 0.004] | +0.085 [-0.047, 0.227] |
| M4 speaker cosine | 12 | 1.000 | 0.948 | 0.989 | -0.011 [-0.023, 0.000] | +0.041 [0.033, 0.049] |
| M4 nPVI | 12 | 49.2 | 49.0 | 52.1 | +2.9 [-0.6, 7.7] | +3.1 [-4.6, 11.0] |
| R0 English WER | 6 | 0.000 | 0.015 | 0.000 | 0.000 [0.000, 0.000] | -0.015 [-0.045, 0.000] |
| R0 speaker cosine | 6 | 1.000 | 0.962 | 1.000 | 0.000 [0.000, 0.000] | +0.038 [0.024, 0.049] |
| M1 English WER | 10 | 0.000 | 0.000 | 0.000 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| M2 Hindi WER | 10 | 0.629 | 0.704 | 0.663 | +0.034 [-0.036, 0.105] | -0.040 [-0.149, 0.066] |
| M3 Hindi WER | 10 | 0.681 | 0.660 | 0.675 | -0.006 [-0.070, 0.058] | +0.015 [-0.095, 0.155] |
| Primary WER | 48 | 0.397 | 0.447 | 0.390 | -0.006 [-0.028, 0.018] | -0.057 [-0.103, -0.010] |
| Speaker cosine | 48 | 1.000 | 0.949 | 0.984 | -0.016 [-0.024, -0.009] | +0.035 [0.029, 0.041] |

The intervals are paired percentile bootstraps of edit minus reference, 2,000 draws with seed 42. Reading accuracy samples utterances. The pair rows resample entire reciprocal pairs, preserving the dependence between senses. Only four dev words and six supplementary pairs are available. These intervals describe the sampled prompts at a fixed seed. They do not account for model selection, multiple endpoints or speaker variation. The base speaker score is the harness self-reference. The edit and random control use each corresponding base WAV as the reference.

31/48 edited WAVs match Stage 0 exactly, including all R0, all four unpaired M4 lines and the Hindi *log*, *pal* and *sun* clips. Random matches 0/48. Its only English transcription error on R0 is “Naughton Lake” for “mountain lake” in R0_05. All dev clips in these arms pass audio sanity checks. No clipping, hallucination or silent translation flags were recorded. Mean voice similarity hides a low of .908 on M2_03 and a drop to .932 on M4_02.

**Scoring sensitivity.** A [fresh frozen run](../runs/m4_live_base/archive_comparison.json) produced all 48 archived WAVs byte for byte, including the dev *mine* error. Every homograph decision and vote was identical. The archived evaluation reads PCM from disk. The live evaluator scores the in-memory audio before PCM quantization. Whisper Hindi WER differed on exactly M4_01 and M4_10, even though D3 left both files untouched. The [like-for-like live comparison](../runs/m4_final/paired_live.json) puts base M4 WER at .473, D3 at .446, Δ −.026 [−.056, .000]. The interval now includes zero. The larger apparent gain against the archive overstates the evidence for a change in intelligibility. This has no effect on the homograph counts or their intervals.

### Target-by-target listening

| Dev rows | What I hear in the base and D3 | Matched random |
| --- | --- | --- |
| 01 / 02 · main | English “main branch” unchanged. Hindi /maɪn/ becomes a short, open “mae” flowing into *office*. Both Hindi recognizers recover मैं. IPA CTC gives /m aː/ and ties, speaker cosine .932. | “main mranch” with a damaged continuation, then high “meen office”. |
| 03 / 04 · log | “Error log” is plausible to my ear despite opposing votes. *Kaafi log* still has the English-like open vowel instead of /oː/. | I hear much the same open vowel in both uses. |
| 05 / 06 · pal | Friend in “college pal” sounds English. *Ek pal ruko* still runs together, with a weak or missing /l/. | Clear college pal, then a compressed “kay pa-ruko”. |
| 07 / 08 · sun | Clear “sun set”. The Hindi request still has little /ʊ/ rounding. | The vowel is more rounded in both, even in English “sun set”. |

No Hindi target here depends on a consonant absent from English. The nasal vowel in *main* is different from a vowel followed by /n/. The unaspirated stop and lateral of *pal* can still be accented. No attempt was made to change the wider consonant inventory.

## Confirmation on new contexts

The [six pairs](../experiments/m4_hg/contexts.json) were kept separate from two preliminary screen pairs, weight construction and candidate selection. U1–U3 match the entire prefix through *main*. U4 and U6 keep the next noun fixed. U5 contrasts an English entrance with the Hindi first-person reading. Only *main* is a target in the supplementary IPA references. Whole-sentence Hindi WER is particularly difficult to interpret on the English halves.

| Endpoint | n | Base | Random | Edit | Δ vs base [95% CI] | Δ vs random [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Correct readings | 12 | 0.500 | 0.500 | 0.667 | +0.167 [0.000, 0.417] | +0.167 [0.000, 0.417] |
| Readings, pair clusters | 6 | 0.500 | 0.500 | 0.667 | +0.167 [0.000, 0.333] | +0.167 [0.000, 0.333] |
| Both senses, pair clusters | 6 | 0.000 | 0.000 | 0.333 | +0.333 [0.000, 0.667] | +0.333 [0.000, 0.667] |
| Hindi WER | 12 | 0.778 | 0.713 | 0.760 | -0.019 [-0.069, 0.024] | +0.046 [-0.069, 0.169] |
| CTC Hindi CER | 12 | 0.488 | 0.420 | 0.503 | +0.015 [-0.035, 0.070] | +0.083 [-0.037, 0.220] |
| IPA PER | 12 | 0.479 | 0.521 | 0.396 | -0.083 [-0.146, -0.021] | -0.125 [-0.229, -0.021] |
| Speaker cosine | 12 | 1.000 | 0.894 | 0.928 | -0.072 [-0.118, -0.029] | +0.034 [-0.003, 0.064] |

| Pair | Frozen base | D3, heard in context | Random |
| --- | --- | --- | --- |
| U1 · Kal main… | Clear main road, then “meen” running into ghar | English unchanged. Hindi now has a clear **mine**, still wrong. | “Mean road”, then main with a closure. |
| U2 · Raat ko main… | Main gate, then “mahn gaana” | Both score. “Main gate” is compressed. I hear “mae aana” with the /ɡ/ of *gaana* lost. Hindi speaker cosine .792. | “Mun gate”, then mine with a broken transition. |
| U3 · Aaj main… | Tight vowel before speaker, then mine | Both score. English inserts “maesh” before “main speaker”. Hindi has a better opening vowel but runs through *sabse*. Cosines .841 and .846. | Main speaker is clear. Hindi sounds like “man”. |
| U4 · main hall | English main in both | English unchanged. Hindi sounds like “men hall”, then *mein* sounds like mine. | Main hall vs mine hall. |
| U5 · entrance / late | English main in both | English unchanged. “Shayad main late” still has English /eɪn/. | Both sound English on the target. |
| U6 · main button | English main in both | Both WAVs identical to the frozen base. | Both keep a separate final nasal. |

All arms get 6/6 English votes. The two new Hindi hits have orthographic vote +1 and IPA vote 0. The normalized target IPA error falls against both comparators, but this is a best substring match. The complete-pair intervals still include zero. High English vote accuracy masks a real insertion in U3E.

## Does right context move the decision?

**Yes in specific contexts.** In separate read-only replays the model’s generated WAVs had to match the scored files byte for byte. All 60 replays of the screen, confirmation and dev subsets passed that check. The code traces are zero-indexed. In M4_02 the decoder selects all six alternatives at frames 22–27. Mapping those IDs back to their native T3 history equivalents postpones the first difference from Stage 0 to frame 28. M4_01 uses none. In the other dev homographs only M4_05 selects an alternate, a single 2596 at frame 94 (3.76 s) near the *mein* after *hostel*, well after *pal*. M4_03 first differs at 4.60 s near *zaroori*, also after the target. No R0 prompt selects an alternate.

A second test fixes the exact speech inputs from either member of a base pair and changes only the text after *main*. Below is the raw logit of the alternate vowel onset (4621) minus the best unedited in-range code, after guidance and before sampling filters. Entries show English-ending → Hindi-ending, **at the same frame on the same history**. The control readouts use the same inputs and ID. No waveform or score is produced by this test.

| Text prefix and fixed history | Frame | Base | Random | D3 |
| --- | ---: | ---: | ---: | ---: |
| Subah main · either history | 13 | −18.29 → −17.76 | −18.40 → −17.84 | **−7.26 → +4.08** |
| Raat ko main · U2E history | 29 | −17.30 → −17.27 | −17.42 → −17.46 | **−7.27 → +1.13** |
| Raat ko main · U2H history | 18 | −16.95 → −17.45 | −17.05 → −17.61 | **−6.52 → +1.55** |
| Aaj main · U3E history | 12 | −15.75 → −15.88 | −15.87 → −15.94 | **+3.67 → +8.48** |
| Aaj main · U3H history | 17 | −16.57 → −16.94 | −16.55 → −17.02 | **−2.85 → +4.00** |

For S2, a **development screen**, both actual generations share their first 13 codes. The next decision separates *train* from *chai*. U2 is the strongest confirmation because the two text inputs also have equal length (26 tokens). The speech histories naturally diverge from the first code. Holding either history fixed still flips the margin at the first changed decision. At the very next frame on the U2H history even the English ending has a positive margin. This is a narrow effect. The test distinguishes sensitivity to the continuation from dependence only on past sound. Lexical or local coarticulation cues could explain it without a general language representation.

In free generation, U2H uses five alternate codes and U2E uses none. U3 uses all five vowel phases **in both languages**, explaining the English insertion. Neither U1 clip uses an alternate despite some logit movement. U4H uses a single late phase (2596), U4E and all U5/U6 clips use none. Changes without these codes are possible because two MLP units also changed. See the [screen](../experiments/m4_hg/evidence/screen_routing.json), [dev](../runs/m4_final/routing.json) and [confirmation traces](../runs/m4_unseen_final/routing.json) for the entire windows and missed cases.

### What the vowel measurements establish

At M4_02, F1/F2 movement over the first 70 ms of the CTC-anchored vowel falls from 4.68/5.59 Bark to 0.18/0.04 at 5/5.5 kHz formant ceilings. The two adjacent edited /m/ spikes are treated as one onset, taking the vowel after the last spike. Random also gives low movement (0.30/0.26 over 52 ms) but at a very different vowel. At the 5 kHz ceiling the edited vowel begins near 708/1582 Hz versus 278/2297 Hz for random. The U2H and U3H edits begin near 709/1545 and 682/1586 Hz. This supports a repeatable open vowel with little glide. Neither F1/F2 nor a missing /n/ establishes nasalization. [Dev](../runs/m4_final/acoustics.json) and [new-context](../runs/m4_unseen_final/acoustics.json) data retain the raw phone windows, including unusable landmarks such as the first /m/ of U3E.

## Why stop here?

| Attempt | Variants | Limiting observation |
| --- | ---: | --- |
| A · T3 vowel direction | 2 | An early change to generated history extinguished the signal before the final /n/. |
| B · T3 attention key and query | 1 | The model read the right text location but the output again decayed. English voice fidelity also fell. |
| C · S3Gen acoustic phases | 3 | Receptive-field alignment improved the original word, with a short n still audible. The effect disappeared on both development screens. |
| D · T3 and S3Gen speech codes | 3 | The code sequence sometimes transfers. Its vowel, release and neighboring word are unreliable, and the voice changes on the new sentences. |

D3 was selected before running the six confirmation pairs. It was the only tested edit to pass both original votes and change the targeted speech codes on both Hindi development screens while preserving both English screen files. The four-mechanism stop ended the search after nine distinct edits and nine matched controls. Counting two identical standalone builds and the repeated random control gives 21 checkpoint directories. The unedited comparison and later probes introduced no new variants.

## Audit trail

Frozen `ResembleAI/chatterbox` revision `5bb1f6ee`, seed 1337, built-in speaker, default decoding. [Standalone script](../edits/m4_homographs/apply_m4_hg.py) · [experiment log](../EXPERIMENT_LOG.md) · [methods and reproduction](../experiments/m4_hg/README.md).

- The [verifier report](../runs/m4_final/constraints.json) counts 21,504 changed scalars across six matrices out of 796,447,041. L2 34.79194147, L∞ 2.14227337. The [control](../runs/m4_random_control/constraints.json) has the same count, L2 34.79194148 and L∞ 2.13099170. All five files and 2,797 tensors match between the trial and two standalone builds [in the replication check](../runs/m4_final/replication.json).
- The [dev intervals](../runs/m4_final/paired.json) and [new-context intervals](../runs/m4_unseen_final/paired.json) include the remaining Dual-ASR, CTC, speaker and acoustic measurements. The search [ledger](../experiments/m4_hg/evidence/) retains the paired screens, changed layers and source clip hashes.
- [SHA256SUMS](SHA256SUMS) covers the offline page and 69 unaltered WAVs. Each prompt has its own A/B/C permutation. The review includes all eight dev homograph rows, R0_01, R0_03 and R0_06, plus all twelve confirmation sentences.
