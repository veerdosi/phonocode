# M1 word checks and transfer

These checks supplement the [locked evaluation](SUMMARY.md). They do not alter the scores. All time measurements use the original 24 kHz WAVs.

## Vowel trajectories

Each cell shows the CTC vowel and the F1/F2 movement in Bark at Praat ceilings of 5,000 and 5,500 Hz. Lower values mean less movement. Smaller movement can also reflect a short or incorrectly placed vowel. The estimates start at the aligned CTC peak and end after 65% of the time to the next phone, capped at 70 ms. Very short segments, missing labels, substitutions outside the vowel family and invalid formant tracks are excluded from paired averages and marked with a dash. A large discrepancy between ceilings signals an unstable track.

The named words exclude unrelated vowels in words such as “forty” and “store” that can affect the overall rate. The same word and both ceilings must be available across all three recordings to count in the average.

### FACE

| Prompt | Word | Base | Final | Random |
|---|---|---:|---:|---:|
| M1_01 | take | eɪ · 2.064 / 2.124 | eɪ · — | eɪ · 1.242 / 1.663 |
| M1_02 | taking | eɪ · 2.034 / 2.055 | eɪ · 1.819 / 1.867 | eɪ · 1.690 / 1.807 |
| M1_03 | today | eɪ · 0.735 / 0.723 | eɪ · 0.639 / 0.759 | eɪ · 0.399 / 0.504 |
| M1_03 | updated | eɪ · 0.590 / 0.693 | eɪ · 1.298 / 1.507 | eɪ · 1.817 / 1.855 |
| M1_04 | train | eɪ · 2.988 / 3.378 | eɪ · — | eɪ · — |
| M1_06 | gate | eɪ · 0.994 / 1.136 | eɪ · 0.874 / 0.811 | eɪ · 0.530 / 0.476 |
| M1_06 | wait | eɪ · 1.845 / 1.085 | eɪ · 2.811 / 1.944 | eɪ · 1.562 / 1.065 |
| M1_09 | Saturday | eɪ · 2.605 / 2.551 | eɪ · 2.441 / 2.453 | eɪ · 1.972 / 1.568 |
| R0_01 | Thursday | eɪ · 1.623 / 1.600 | eɪ · 1.266 / 1.254 | eɪ · 1.267 / 1.212 |
| R0_01 | neighborhood | eɪ · 2.855 / 3.072 | eɪ · 2.857 / 2.861 | eɪ · 2.786 / 2.829 |
| R0_01 | stays | eɪ · 2.041 / 2.162 | eɪ · — | eɪ · — |
| R0_02 | gate | eɪ · 0.436 / 0.314 | eɪ · 0.764 / 0.535 | eɪ · 0.593 / 0.468 |
| R0_03 | maple | eɪ · — | eɪ · 2.705 / 2.616 | eɪ · 2.910 / 2.575 |
| R0_04 | baseline | eɪ · — | eɪ · 1.579 / 1.561 | eɪ · — |
| R0_04 | calibrated | eɪ · 1.224 / 1.210 | eɪ · 2.018 / 1.829 | eɪ · 1.224 / 1.210 |
| R0_05 | lake | eɪ · 1.548 / 1.863 | eɪ · 2.369 / 2.312 | eɪ · 1.529 / 1.864 |
| R0_05 | trail | eɪ · 2.192 / 3.081 | eɪ · 1.337 / 1.529 | eɪ · 2.245 / 3.359 |
| R0_06 | bakery | eɪ · 2.081 / 1.911 | eɪ · 1.958 / 2.001 | eɪ · 1.909 / 1.923 |
| **M1 mean** | **6 of 8** | 1.467 / 1.374 | 1.647 / 1.557 | 1.328 / 1.212 |
| **R0 mean** | **7 of 10** | 1.708 / 1.865 | 1.796 / 1.760 | 1.650 / 1.838 |

### GOAT

| Prompt | Word | Base | Final | Random |
|---|---|---:|---:|---:|
| M1_01 | open | oː · 2.444 / 3.215 | oː · 1.869 / 1.639 | oː · 2.925 / 4.723 |
| M1_02 | metro | oʊ · 3.266 / 2.008 | oː · 2.810 / 2.586 | oʊ · 2.441 / 1.747 |
| M1_07 | fellowship | oʊ · — | oʊ · — | oʊ · — |
| M1_09 | local | oː · 0.506 / 0.655 | oː · 0.780 / 0.952 | oː · 0.877 / 1.016 |
| M1_10 | over | oː · — | oː · — | oː · — |
| M1_10 | samosas | oː · — | uː · — | oʊ · — |
| R0_01 | open | oː · 1.798 / 1.272 | oʊ · 3.043 / 2.757 | oʊ · 2.959 / 3.975 |
| R0_06 | loaves | oʊ · 1.010 / 1.019 | oʊ · 1.430 / 2.162 | oː · 0.392 / 1.987 |
| R0_06 | sourdough | oʊ · 2.643 / 2.848 | — · — | — · — |
| **M1 mean** | **3 of 6** | 2.072 / 1.959 | 1.820 / 1.726 | 2.081 / 2.495 |
| **R0 mean** | **2 of 3** | 1.404 / 1.145 | 2.237 / 2.460 | 1.676 / 2.981 |

## Level-normalized spectral movement

This secondary check uses the same CTC landmarks as the formant measurements. It compares 40 ms Hann windows using smoothed spectral bands spaced half a Bark apart. Subtracting the mean log energy across bands removes a uniform change in volume. The values below are RMS changes in the envelope in dB. The measurement requires a labeled vowel of the same family, a gap of at least 25 ms and a normalized periodicity peak of at least .35 in both windows. Only complete triplets enter the means. A smaller change may indicate a steadier vowel, but can also result from changed timing or coarticulation.

| Family | Group | Usable | Base | Final | Random | Words contributing to mean |
|---|---|---:|---:|---:|---:|---|
| FACE | M1 | 7 of 8 | 5.547 | 5.617 | 5.049 | M1_01 take, M1_02 taking, M1_03 updated, M1_04 train, M1_06 wait, M1_06 gate, M1_09 Saturday |
| FACE | R0 | 8 of 10 | 5.698 | 5.138 | 5.109 | R0_01 neighborhood, R0_01 stays, R0_02 gate, R0_04 calibrated, R0_04 baseline, R0_05 trail, R0_05 lake, R0_06 bakery |
| GOAT | M1 | 4 of 6 | 5.246 | 4.770 | 5.418 | M1_01 open, M1_02 metro, M1_09 local, M1_10 over |
| GOAT | R0 | 2 of 3 | 5.007 | 5.130 | 4.407 | R0_01 open, R0_06 loaves |

## Original tap positions

Each cell shows the decoded phone followed by a release lag estimate in ms and a burst centroid in Hz. The lag estimates the return of low-frequency energy near the aligned consonant. The centroid is measured between 1.5 and 7.5 kHz. Values are omitted if the burst or closure is too weak. These measures can support a change from a tap to a stop. Neither establishes tongue position.

| Prompt | Word | Base | Final | Random |
|---|---|---:|---:|---:|
| M1_02 | right | ɾ · 8 / 2065 | t · 16 / 4717 | t · 64 / 2698 |
| M1_03 | updated | ɾ · — | ɾ · 12 / 4481 | ɾ · — |
| M1_04 | forty | ɾ · — | t · 40 / 4781 | ɾ · — |
| M1_07 | robotics | ɾ · 8 / 2073 | t · 26 / 4843 | ɾ · 8 / 1999 |
| M1_08 | water | ɾ · 8 / 1584 | t · 28 / 4204 | ɾ · 10 / 2210 |
| M1_08 | bottle | ɾ · — | t · 32 / 4217 | ɾ · — |
| M1_09 | Saturday | ɾ · 8 / 1677 | t · 28 / 4940 | ɾ · — |
| M1_09 | crowded | ɾ · — | d · 16 / 2838 | ɾ · 8 / 2025 |
| M1_10 | let | ɾ · — | t · 14 / 4441 | ɾ · — |
| M1_10 | quarterly | ɾ · — | ɾ · 40 / 4312 | ɾ · — |
| R0_02 | heading | ɾ · — | ɾ · — | d · — |
| R0_02 | security | ɾ · 14 / 3136 | t · 44 / 4289 | ɾ · — |
| R0_03 | autumn | ɾ · — | t · 28 / 4589 | ɾ · — |
| R0_03 | scattered | ɾ · — | ɾ · 32 / 4489 | ɾ · — |
| R0_04 | calibrated | ɾ · 8 / 2259 | ɾ · — | ɾ · 8 / 2259 |
| R0_04 | recorded | ɾ · — | d · — | ɾ · — |

Each item in this table was a tap in Stage 0. The counts below follow those same events, including alignments that no longer yield a coronal. A stop label and a burst together provide stronger evidence of a release than either check alone.

| Group | Arm | Events | Taps | t / ʈ | d / ɖ | Other or missing | Stops with burst |
|---|---|---:|---:|---:|---:|---:|---:|
| M1 stop screen | Base | 8 | 8 | 0 | 0 | 0 | 0 |
| M1 stop screen | Final | 8 | 2 | 5 | 1 | 0 | 6 |
| M1 stop screen | Random | 8 | 8 | 0 | 0 | 0 | 0 |
| M1 all | Base | 10 | 10 | 0 | 0 | 0 | 0 |
| M1 all | Final | 10 | 2 | 7 | 1 | 0 | 8 |
| M1 all | Random | 10 | 9 | 1 | 0 | 0 | 1 |
| R0 all | Base | 6 | 6 | 0 | 0 | 0 | 0 |
| R0 all | Final | 6 | 3 | 2 | 1 | 0 | 2 |
| R0 all | Random | 6 | 5 | 0 | 1 | 0 | 0 |

The original stop screen includes M1_03, M1_04, M1_08, M1_09 and M1_10. The M1 total includes those events and the taps in “right” and “robotics”. Voicing and phone labels come from the IPA recognizer. The burst check requires a high-frequency energy increase of at least 9 dB and an energy dip of at least 10 dB.

## Pitch and pace

Each row averages the same prompts with an available pitch track in all three arms. Praat autocorrelation uses 10 ms hops and a 70–350 Hz range. Span is the difference between the 90th and 10th percentiles of voiced pitch in semitones. End movement compares the last 100 ms of voiced frames with 100 ms beginning 300 ms from the end. Negative values indicate a fall. These measurements check for flattening and speed changes. They do not assign an accent.

| Group | Arm | Pairs | Pitch (Hz) | Span (st) | End (st) | Voiced fraction | Duration (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| M1 | Base | 10 | 123.740 | 12.820 | -0.267 | 0.619 | 3.396 |
| M1 | Final | 10 | 124.037 | 12.797 | -2.542 | 0.611 | 3.312 |
| M1 | Random | 10 | 120.943 | 14.181 | -1.781 | 0.618 | 3.376 |
| R0 | Base | 6 | 125.091 | 13.106 | -3.857 | 0.648 | 3.447 |
| R0 | Final | 6 | 127.021 | 12.539 | -3.299 | 0.608 | 3.433 |
| R0 | Random | 6 | 124.904 | 13.804 | -0.288 | 0.653 | 3.440 |

## Six additional English sentences

These sentences were reserved before checkpoint selection. The three arms use exactly the same sentences and locked generation settings. Scores are separate from the official 48 prompts. The IPA targets are sparse phonetic landmarks, so PER here is descriptive.

| ID | Condition | WER | PER | Diphthong | Flap | nPVI | Speaker |
|---|---|---:|---:|---:|---:|---:|---:|
| Mean | Base | 0.000 | 0.412 | 1.000 | 0.272 | 49.039 | 1.000 |
| Mean | Final | 0.037 | 0.407 | 0.950 | 0.028 | 46.483 | 0.912 |
| Mean | Random | 0.000 | 0.428 | 1.000 | 0.300 | 37.064 | 0.936 |
| X_01 | Base | 0.000 | 0.688 | 1.000 | 0.800 | 37.517 | 1.000 |
| X_01 | Final | 0.222 | 0.588 | 1.000 | 0.000 | 48.364 | 0.900 |
| X_01 | Random | 0.000 | 0.688 | 1.000 | 0.800 | 33.220 | 0.953 |
| X_02 | Base | 0.000 | 0.304 | 1.000 | 0.000 | 69.955 | 1.000 |
| X_02 | Final | 0.000 | 0.321 | 0.800 | 0.000 | 66.828 | 0.879 |
| X_02 | Random | 0.000 | 0.401 | 1.000 | 0.000 | 44.422 | 0.962 |
| X_03 | Base | 0.000 | 0.554 | 1.000 | 0.500 | 61.681 | 1.000 |
| X_03 | Final | 0.000 | 0.554 | 1.000 | 0.000 | 50.556 | 0.879 |
| X_03 | Random | 0.000 | 0.554 | 1.000 | 0.667 | 45.459 | 0.883 |
| X_04 | Base | 0.000 | 0.361 | 1.000 | 0.000 | 44.727 | 1.000 |
| X_04 | Final | 0.000 | 0.361 | 1.000 | 0.000 | 40.583 | 0.951 |
| X_04 | Random | 0.000 | 0.361 | 1.000 | 0.000 | 32.166 | 0.917 |
| X_05 | Base | 0.000 | 0.433 | — | 0.333 | 40.361 | 1.000 |
| X_05 | Final | 0.000 | 0.483 | — | 0.167 | 50.215 | 0.965 |
| X_05 | Random | 0.000 | 0.433 | — | 0.333 | 40.233 | 0.965 |
| X_06 | Base | 0.000 | 0.133 | — | 0.000 | 39.992 | 1.000 |
| X_06 | Final | 0.000 | 0.133 | — | 0.000 | 22.354 | 0.900 |
| X_06 | Random | 0.000 | 0.133 | — | 0.000 | 26.885 | 0.933 |

| ID | Sentence |
|---|---|
| X_01 | The waiter put a metal kettle on the tray. |
| X_02 | Eight coaches rolled along the coastal highway. |
| X_03 | She wrote a note to her editor after the meeting. |
| X_04 | We booked a table for dinner, then walked home. |
| X_05 | The little puppy rested beside the garden ladder. |
| X_06 | Six fresh green peas fell into a dish. |
