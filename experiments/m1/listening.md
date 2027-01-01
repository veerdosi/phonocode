# M1 listening review · Indian English

[Open the blind A/B/C comparison](index.html) · [Word and pitch measurements](DETAILS.md) · [Full metric tables](#paired-comparisons)

**Keep the short-lag T3 edit for listening review.** Its strongest result is a clearer stop in place of the American tap. M1 timing also becomes more even on average. The voice remains recognizable, with audible US vowel glides and some rushed syllables. The evidence supports a partial accent change.

The [listening page](index.html) shuffles the three recordings independently for each sentence. Compare the voices before revealing names. The letters stay fixed when you reveal or hide the labels. Save notes before closing or reloading the page. The saved file includes each sentence’s answer key.

## What changed

- **Stops.** The average M1 tap rate fell from 0.1873 to 0.0250, versus 0.1766 under matched random edits. The paired difference was −0.1623 against Stage 0 and −0.1516 against random. Both 95% intervals exclude zero. In the original stop screen (M1_03, 04, 08, 09 and 10), **6 of 8** baseline taps became aligned stops with a detectable burst, versus **0 of 8** under random edits. Five became /t/ and one /d/. Across [all ten M1 prompts](DETAILS.md#original-tap-positions), the same test found **8 of 10** conversions versus **1 of 10** for random. “Updated” and “quarterly” retained tap labels in the edited run.
- **Rhythm.** M1 nPVI fell from 52.93 to 47.05, versus 53.14 for random. This measures variation between neighboring syllable intervals estimated from the audio envelope. The difference against Stage 0 was −5.88 [−10.35, −1.56]. Against random it was −6.09 [−12.16, +0.49]. The evidence for a timing shift is stronger against Stage 0. The M1 pitch span held near 12.8 semitones and phrase endings fell more. R0 nPVI moved in the opposite direction.
- **Voice and intelligibility.** English WER was zero on all ten M1 and six R0 prompts. Speaker cosine averaged 0.948 on M1 and 0.959 on R0. The M1 score trails random by 0.013 [0.007, 0.017]. On a separate diagnostic sentence, “Her daughter put a bottle of water on the table”, the edit compressed “put” enough for Whisper to hear “puts”. The official English scores miss this weakness.
- **Side effects.** On the full 48-prompt evaluation, primary WER rose from **0.629 to 0.825 on M2** and **0.494 to 0.578 on M4**. The respective increases were 19.6 percentage points [9.2, 29.0] and 8.5 points [1.9, 15.8]. M3 changed from 0.681 to 0.671. Keep Stage 0 as the reference for subsequent work.

## Listening notes

| Prompt | What to listen for |
|---|---|
| M1_01 | The final speaker pauses after “everyone”. “Take” still glides, “open” was already fairly steady and “your” gains a glide. The diphthong rate rises from 0.25 to 0.40. |
| M1_04 | “Forty” has a more distinct stop in the final clip. The end of “arrived” is abrupt. “Train” retains its glide and “Pune” still sounds like “Poona”. The random clip keeps the tap but has a clearer final vowel in “Pune”. |
| M1_08 | “Water bottle” has two clearly separated stops in the final clip, versus quick taps in both references. The vowel in “water” is brief and the line is faster, 2.68 seconds against 3.00 in Stage 0. The /l/ in “ceiling” is light. |
| R0_01 | The speaker is recognizable and the library sentence remains fluent. Listen to the glide through “stays open”. |
| R0_03 | “Autumn” gains a stop. “Scattered” still has a tap. The /v/ in “leaves” remains audible. |
| R0_06 | The bakery sentence remains clear. There is still movement in “loaves”, with no audible breakup in the closing phrase. |

Across the other M1 lines, “Saturday” has a firmer stop, “vegetable vendors” sounds rushed and the syllables in “afternoon” run together. The full R0 set was intelligible with no audible vocoder breakup. These are listening impressions from this review, pending independent human judgment.

**Six additional sentences.** The [separate check after selection](DETAILS.md#six-additional-english-sentences) also showed fewer taps (0.028 final, 0.272 base, 0.300 random). In “The waiter put a metal kettle on the tray”, the opening sounds compressed. Whisper heard “the way to put”. This one sentence raised mean per-sentence English WER to 0.037, versus zero in both references. Speaker cosine averaged 0.912 against 0.936 for random. The edited “editor” and “meeting” have more distinct stops. The rhythm comparison changed order on this set, with lower nPVI for random than for the final edit.

## Why the vowel edits were left out

The M1 diphthong rate moved from 0.5521 to 0.5083, versus 0.6083 for random. Both paired intervals include zero. Only eight prompts have a usable denominator. The six comparable M1 FACE vowels actually showed more average formant movement than either reference at both measurement settings. “Metro” acquired a steadier /oː/ label, while “take” and “train” kept /eɪ/. The metric also counts unrelated vowels, so an extra glide in “your” can shift a sentence score.

The late T3 changes that suppressed a glide most strongly could change vowel identity. In different screens “wait” approached “wet” and “near” sounded like “nayr”. A substitution can remove a diphthong from the count without producing the intended vowel. S3Gen could reduce movement within a vowel while weakening neighboring sounds.

**Best combined comparison.** [Pair C](../EXPERIMENT_LOG.md) added six S3Gen feed-forward columns to the short-lag T3 edit (8,192 values total, L2 28.110109). On the same 16 English prompts it had zero WER, M1 tap 0.0268, diphthong 0.4938, nPVI 44.87 and speaker cosine 0.9495. The extra rate change involved “your” and “near”. Movement on six common FACE vowels decreased relative to T3 alone, but the comparison with its own random control depended on the formant ceiling. The /l/ in “ceiling” sounded weak and R0 nPVI rose to 56.31. The review uses the simpler T3-only checkpoint.

**IPA vocabulary.** Both **/eː/ (ID 51)** and **/ʈ/ (ID 213)** are present in the [loaded CTC recognizer’s vocabulary](../experiments/m1/ipa_vocabulary.json). Neither appeared as a standalone phone in the 55 paired English screens or in the final M1 and R0 results. Token availability does not guarantee reliable detection. A burst supports a released stop. It cannot establish tongue position, and we have no solid evidence for consistent retroflexion or FACE monophthongization.

## What the edit does

Five T3 feed-forward features responded strongly at taps in isolated contrasts. The script computes a unit direction from the difference between nine short-lag stop codes following /s/ and eight tap codes in the frozen speech readout, scaled by the final RMSNorm weights. It adds this direction to the selected output columns with signed gains. Block 22 uses column 1113 (+10), block 24 uses 2205 (−10) and block 25 uses 2257 (−10), 1117 (−10) and 1627 (−5). The last feature responded early, so it gets half the magnitude.

The standalone rebuild matched all 292 T3 tensors in the selected screen bit for bit. S3Gen, voice encoder, tokenizer and conditioning files retained the frozen hashes. Only 0.000643% of editable scalars changed. All three evaluations use the original prompts, seed 1337, exaggeration 0.5, CFG weight 0.5 and no audio prompt. This is one matched random draw on a development set used for model selection.
