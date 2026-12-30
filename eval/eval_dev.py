"""End-to-end 48-utterance development suite evaluation harness for PhonoCode.

Synthesizes all 48 dev utterances via the locked ``PhonoCodeRunner`` (or loads
pre-synthesized ``.wav`` files), strictly defaulting to frozen ``conds.pt``
(``audio_prompt_path=None``), saves labeled WAV files to ``runs/<exp_id>/wavs/<id>.wav``,
and writes ``runs/<exp_id>/metrics.json`` and ``runs/<exp_id>/per_utterance.jsonl``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import wave
from pathlib import Path
from typing import Any, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _candidate in (_REPO_ROOT / "src", _REPO_ROOT):
    if _candidate.is_dir() and str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

import numpy as np

from eval.asr_metrics import DualASREvaluator
from eval.bootstrap import (
    DEFAULT_BOOTSTRAP_B,
    DEFAULT_BOOTSTRAP_SEED,
    compute_milestone_bootstrap_summary,
)
from eval.psp_diagnostics import (
    compute_ctc_phonological_metrics,
    compute_psp_diagnostics,
    evaluate_homograph_pairs,
    score_homograph_utterance,
)
from eval.speaker_sim import SpeakerSimilarityEvaluator
from phonocode.interfaces import PromptItem

try:  # Prefer soundfile when installed; stdlib wave fallback works everywhere locally.
    import soundfile as _sf
except ImportError:  # pragma: no cover - stdlib wave fallback tested locally
    _sf = None

DEFAULT_PROMPTS_PATH = Path("data/dev_prompts.jsonl")
DEFAULT_OUTPUT_ROOT = Path("runs")
DEFAULT_SEED = 1337

SUMMARY_METRICS: tuple[str, ...] = (
    "primary_wer",
    "primary_cer",
    "whisper_en_wer",
    "whisper_en_cer",
    "whisper_v3_devanagari_wer",
    "whisper_v3_devanagari_cer",
    "whisper_hi_wer",
    "whisper_hi_cer",
    "ctc_ipa_per",
    "ctc_hindi_cer",
    "m1_diphthong_rate",
    "m1_us_flap_rate",
    "m2_target_ipa_per",
    "whisper_v3_hallucination",
    "silent_translation",
    "speaker_cosine_sim",
    "npvi",
    "duration_sec",
    "rms_dbfs",
    "clipping_rate",
    "sanity_ok",
)


def load_dev_prompts(path: str | Path = DEFAULT_PROMPTS_PATH) -> list[PromptItem]:
    """Load and parse ``data/dev_prompts.jsonl`` into ``PromptItem`` dataclasses."""
    prompts_file = Path(path)
    items: list[PromptItem] = []
    with prompts_file.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            items.append(
                PromptItem(
                    id=str(obj["id"]),
                    milestone=str(obj["milestone"]),
                    text=str(obj["text"]),
                    devanagari_ref=obj.get("devanagari_ref"),
                    target_phenomena=tuple(obj.get("target_phenomena") or ()),
                    expected_ipa_targets=tuple(obj.get("expected_ipa_targets") or ()),
                    homograph_pair=obj.get("homograph_pair"),
                    listening_cue=str(obj.get("listening_cue") or ""),
                )
            )
    return items


def save_wav(path: str | Path, audio: np.ndarray, sample_rate: int) -> None:
    """Save mono float waveform to WAV using ``soundfile`` or stdlib 16-bit PCM ``wave``."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wav = np.asarray(audio, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if _sf is not None:
        _sf.write(str(out_path), wav, sample_rate, subtype="PCM_16")
        return
    clipped = np.clip(wav, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype("<i2")
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())


def load_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Load WAV file into mono float32 array in ``[-1, 1]`` and integer sample rate."""
    in_path = Path(path)
    if _sf is not None:
        data, sr = _sf.read(str(in_path), dtype="float32")
        arr = np.asarray(data, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=-1)
        return arr, int(sr)
    with wave.open(str(in_path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    if sampwidth == 2:
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 4:
        arr = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width {sampwidth} in {in_path}")
    if n_channels > 1:
        arr = arr.reshape(-1, n_channels).mean(axis=1)
    return arr, int(sr)


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)


def _atomic_write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)


def _load_baseline_rows(baseline_metrics_path: str | Path) -> list[dict[str, Any]]:
    """Load baseline per-utterance metric rows from ``per_utterance.jsonl`` or ``metrics.json``."""
    b_path = Path(baseline_metrics_path)
    if b_path.suffix == ".jsonl":
        with b_path.open("r", encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]

    # Prefer sibling per_utterance.jsonl if present alongside metrics.json.
    sibling_jsonl = b_path.parent / "per_utterance.jsonl"
    if sibling_jsonl.is_file():
        with sibling_jsonl.open("r", encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]

    with b_path.open("r", encoding="utf-8") as fh:
        metrics_obj = json.load(fh)
    per_utt = metrics_obj.get("per_utterance_metrics")
    if isinstance(per_utt, list):
        return per_utt
    if isinstance(per_utt, dict):
        return [{"id": uid, **vals} for uid, vals in per_utt.items()]
    raise ValueError(
        f"Baseline file {b_path} does not contain 'per_utterance_metrics' and no sibling "
        f"per_utterance.jsonl was found."
    )


def _mean_metric(rows: Sequence[Mapping[str, Any]], key: str) -> float | None:
    vals: list[float] = []
    for r in rows:
        v = r.get(key)
        if isinstance(v, bool):
            vals.append(1.0 if v else 0.0)
        elif v is not None and not np.isnan(float(v)):
            vals.append(float(v))
    return float(np.mean(vals)) if vals else None


def _build_runner(
    base_model_dir: str | Path | None,
    edited_weights: str | Path | None,
    device: str | None,
) -> Any:
    """Lazily import and construct the locked ``PhonoCodeRunner``."""
    if base_model_dir is None:
        raise ValueError(
            "Either 'runner', 'wav_dir', or 'base_model_dir' must be supplied to run_eval_dev."
        )
    from phonocode.runner import PhonoCodeRunner  # Lazy import across worktrees

    runner = PhonoCodeRunner(base_dir=base_model_dir, device=device)
    if edited_weights is not None:
        runner.reload_weights(edited_weights)
    return runner


def run_eval_dev(
    *,
    exp_id: str,
    prompts_path: str | Path = DEFAULT_PROMPTS_PATH,
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
    runner: Any | None = None,
    base_model_dir: str | Path | None = None,
    edited_weights: str | Path | None = None,
    wav_dir: str | Path | None = None,
    base_wav_dir: str | Path | None = None,
    audio_prompt_path: str | Path | None = None,
    baseline_metrics_path: str | Path | None = None,
    asr_evaluator: DualASREvaluator | None = None,
    speaker_evaluator: SpeakerSimilarityEvaluator | None = None,
    seed: int = DEFAULT_SEED,
    bootstrap_b: int = DEFAULT_BOOTSTRAP_B,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    device: str | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """Run full 48-utterance dev evaluation and write ``wavs/``, ``per_utterance.jsonl``, ``metrics.json``."""
    prompts = load_dev_prompts(prompts_path)
    if limit is not None:
        prompts = prompts[: int(limit)]

    exp_dir = Path(output_root) / exp_id
    out_wav_dir = exp_dir / "wavs"
    out_wav_dir.mkdir(parents=True, exist_ok=True)

    active_runner = runner
    if wav_dir is None and active_runner is None:
        active_runner = _build_runner(base_model_dir, edited_weights, device)
    elif active_runner is not None and edited_weights is not None and hasattr(
        active_runner, "reload_weights"
    ):
        active_runner.reload_weights(edited_weights)

    asr = asr_evaluator or DualASREvaluator(device=device)

    # Configure speaker similarity evaluator (frozen Chatterbox VE if available, else spectral fallback).
    spk = speaker_evaluator
    if spk is None:
        ve = getattr(getattr(active_runner, "model", None), "ve", None) if active_runner else None
        if ve is None and base_model_dir is not None:
            ve_path = Path(base_model_dir) / "ve.safetensors"
            if ve_path.is_file():
                try:
                    import torch
                    from safetensors.torch import load_file as load_safetensors
                    from chatterbox.models.voice_encoder import VoiceEncoder

                    ve_dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
                    ve_mod = VoiceEncoder()
                    ve_mod.load_state_dict(load_safetensors(str(ve_path)))
                    ve_mod.to(ve_dev).eval()
                    ve_mod.requires_grad_(False)
                    ve = ve_mod
                except Exception:
                    ve = None
        spk = SpeakerSimilarityEvaluator(voice_encoder=ve)

    if base_wav_dir is not None and not spk.reference_embeddings_by_id:
        base_audios: dict[str, tuple[np.ndarray, int]] = {}
        base_dir_path = Path(base_wav_dir)
        for p in prompts:
            candidate_base_wav = base_dir_path / f"{p.id}.wav"
            if candidate_base_wav.is_file():
                base_audios[p.id] = load_wav(candidate_base_wav)
        if base_audios:
            spk.set_reference_from_audios(base_audios)

    per_utterance_rows: list[dict[str, Any]] = []
    synthesized_audios: dict[str, tuple[np.ndarray, int]] = {}

    for prompt in prompts:
        wav_out_path = out_wav_dir / f"{prompt.id}.wav"
        synth_meta: dict[str, Any] = {}

        if wav_dir is not None:
            src_wav = Path(wav_dir) / f"{prompt.id}.wav"
            audio, sr = load_wav(src_wav)
            if src_wav.resolve() != wav_out_path.resolve():
                save_wav(wav_out_path, audio, sr)
            synth_meta = {
                "source": "pre_synthesized",
                "source_wav": str(src_wav),
                "official_wsp_compliant": audio_prompt_path is None,
            }
        else:
            audio, sr, synth_meta = active_runner.synthesize(
                prompt.text,
                seed=seed,
                audio_prompt_path=audio_prompt_path,
            )
            save_wav(wav_out_path, audio, sr)

        synthesized_audios[prompt.id] = (audio, sr)

        asr_res = asr.evaluate_utterance(prompt, audio, sr)
        psp_res = compute_psp_diagnostics(audio, sr)
        ctc_phono_res = compute_ctc_phonological_metrics(prompt, asr_res)
        hg_res = score_homograph_utterance(prompt, asr_res)

        row: dict[str, Any] = {
            "id": prompt.id,
            "milestone": prompt.milestone,
            "text": prompt.text,
            "devanagari_ref": prompt.devanagari_ref,
            "wav_path": str(wav_out_path),
            "sample_rate": int(sr),
            "synth_meta": synth_meta,
        }
        row.update(asr_res)
        row.update(psp_res)
        row.update(ctc_phono_res)
        row["homograph_result"] = hg_res
        row["homograph_correct"] = hg_res["homograph_correct"] if hg_res is not None else None
        row["m4_homograph_acc"] = (
            (1.0 if hg_res["homograph_correct"] else 0.0) if hg_res is not None else None
        )
        per_utterance_rows.append(row)

    # If no explicit base reference embedding was supplied, use this run's own speaker centroid
    # as an internal voice-consistency reference and record the mode explicitly.
    if spk.reference_embedding is None and not spk.reference_embeddings_by_id and synthesized_audios:
        spk.set_reference_from_audios(synthesized_audios)
        self_ref_mode = True
    else:
        self_ref_mode = False

    for row in per_utterance_rows:
        audio, sr = synthesized_audios[row["id"]]
        spk_res = spk.evaluate_utterance(row["id"], audio, sr)
        if self_ref_mode:
            spk_res["speaker_reference_mode"] = "self_centroid"
        row.update(spk_res)

    # Aggregate homograph disambiguation summary.
    homograph_summary = evaluate_homograph_pairs(per_utterance_rows)

    # Load optional baseline rows for paired bootstrap CIs.
    baseline_rows = (
        _load_baseline_rows(baseline_metrics_path)
        if baseline_metrics_path is not None
        else None
    )

    boot_summary = compute_milestone_bootstrap_summary(
        per_utterance_rows,
        baseline_rows,
        SUMMARY_METRICS,
        n_resamples=bootstrap_b,
        seed=bootstrap_seed,
    )

    # Build clean overall and per-milestone mean dictionaries alongside bootstrap CIs.
    milestones = sorted({r["milestone"] for r in per_utterance_rows})
    overall_means = {m: _mean_metric(per_utterance_rows, m) for m in SUMMARY_METRICS}
    overall_means["whisper_v3_hallucination_rate"] = overall_means.pop("whisper_v3_hallucination")
    overall_means["silent_translation_rate"] = overall_means.pop("silent_translation")
    overall_means["sanity_ok_rate"] = overall_means.pop("sanity_ok")
    overall_means["homograph_utterance_accuracy"] = homograph_summary[
        "homograph_utterance_accuracy"
    ]
    overall_means["homograph_pair_accuracy"] = homograph_summary["homograph_pair_accuracy"]
    overall_means["m4_homograph_acc"] = homograph_summary["homograph_utterance_accuracy"]

    per_milestone_summary: dict[str, Any] = {}
    for ms in milestones:
        ms_rows = [r for r in per_utterance_rows if r["milestone"] == ms]
        ms_means = {m: _mean_metric(ms_rows, m) for m in SUMMARY_METRICS}
        ms_means["whisper_v3_hallucination_rate"] = ms_means.pop("whisper_v3_hallucination")
        ms_means["silent_translation_rate"] = ms_means.pop("silent_translation")
        ms_means["sanity_ok_rate"] = ms_means.pop("sanity_ok")
        if ms == "M4_codeswitch":
            ms_means["homograph_utterance_accuracy"] = homograph_summary[
                "homograph_utterance_accuracy"
            ]
            ms_means["homograph_pair_accuracy"] = homograph_summary[
                "homograph_pair_accuracy"
            ]
            ms_means["m4_homograph_acc"] = homograph_summary[
                "homograph_utterance_accuracy"
            ]
        per_milestone_summary[ms] = {
            "count": len(ms_rows),
            "means": ms_means,
            "bootstrap_95ci": boot_summary["per_milestone"][ms],
        }

    # Sanity check: verify US English R0 clearly separates from Indian targets on CTC-IPA metrics.
    r0_means = per_milestone_summary.get("R0_us_english_regression", {}).get("means", {})
    m1_means = per_milestone_summary.get("M1_accent", {}).get("means", {})
    m2_means = per_milestone_summary.get("M2_phonetics", {}).get("means", {})
    r0_ipa = r0_means.get("ctc_ipa_per")
    m1_ipa = m1_means.get("ctc_ipa_per")
    m2_ipa = m2_means.get("m2_target_ipa_per")
    r0_vs_indian_separation = {
        "r0_ctc_ipa_per": r0_ipa,
        "m1_ctc_ipa_per": m1_ipa,
        "m2_target_ipa_per": m2_ipa,
        "r0_m1_diphthong_rate": r0_means.get("m1_diphthong_rate"),
        "m1_diphthong_rate": m1_means.get("m1_diphthong_rate"),
        "r0_m1_us_flap_rate": r0_means.get("m1_us_flap_rate"),
        "m1_us_flap_rate": m1_means.get("m1_us_flap_rate"),
        "r0_separates_from_m1_m2_ipa": bool(
            r0_ipa is not None
            and m1_ipa is not None
            and m2_ipa is not None
            and (m1_ipa - r0_ipa >= 0.15)
            and (m2_ipa - r0_ipa >= 0.15)
        ),
    }

    # Compact per-utterance scalar map embedded in metrics.json so --baseline-metrics works standalone.
    compact_per_utt = {
        row["id"]: {
            "milestone": row["milestone"],
            **{m: row.get(m) for m in SUMMARY_METRICS},
        }
        for row in per_utterance_rows
    }

    metrics_payload: dict[str, Any] = {
        "exp_id": exp_id,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "prompts_path": str(prompts_path),
        "num_utterances": len(per_utterance_rows),
        "official_wsp_compliant": audio_prompt_path is None,
        "audio_prompt_path": str(audio_prompt_path) if audio_prompt_path is not None else None,
        "seed": int(seed),
        "bootstrap_B": int(bootstrap_b),
        "bootstrap_seed": int(bootstrap_seed),
        "baseline_metrics_path": (
            str(baseline_metrics_path) if baseline_metrics_path is not None else None
        ),
        "wavs_dir": str(out_wav_dir),
        "overall": {
            "means": overall_means,
            "bootstrap_95ci": boot_summary["overall"],
        },
        "per_milestone": per_milestone_summary,
        "homograph_disambiguation": homograph_summary,
        "r0_vs_indian_separation": r0_vs_indian_separation,
        "paired_bootstrap_vs_baseline": boot_summary["paired_vs_baseline"],
        "per_utterance_metrics": compact_per_utt,
    }

    _atomic_write_jsonl(exp_dir / "per_utterance.jsonl", per_utterance_rows)
    _atomic_write_json(exp_dir / "metrics.json", metrics_payload)
    return metrics_payload


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate PhonoCode on the 48-utterance disjoint development suite."
    )
    parser.add_argument("--exp-id", default=None, help="Experiment identifier under runs/<exp_id>.")
    parser.add_argument(
        "--rescore-dir",
        default=None,
        help=(
            "Re-score an existing run directory (e.g. runs/stage0_base) or wavs directory "
            "(e.g. runs/stage0_base/wavs) without loading Chatterbox or synthesizing any .wav files."
        ),
    )
    parser.add_argument(
        "--prompts",
        default=str(DEFAULT_PROMPTS_PATH),
        help="Path to dev_prompts.jsonl (default: data/dev_prompts.jsonl).",
    )
    parser.add_argument(
        "--output-root",
        default=str(DEFAULT_OUTPUT_ROOT),
        help="Output runs root directory (default: runs).",
    )
    parser.add_argument(
        "--base-model-dir",
        default=None,
        help="Path to pinned 5-file monolingual Chatterbox base directory.",
    )
    parser.add_argument(
        "--edited-weights",
        default=None,
        help="Optional edited weights directory or delta safetensors to load into runner.",
    )
    parser.add_argument(
        "--wav-dir",
        default=None,
        help="Optional directory of pre-synthesized <id>.wav files to evaluate instead of synthesizing.",
    )
    parser.add_argument(
        "--base-wav-dir",
        default=None,
        help="Optional directory of unedited base <id>.wav files for speaker similarity reference.",
    )
    parser.add_argument(
        "--audio-prompt-path",
        default=None,
        help="Optional speaker prompt override (MUST remain omitted/None for official WSP runs).",
    )
    parser.add_argument(
        "--baseline-metrics",
        default=None,
        help="Optional baseline metrics.json or per_utterance.jsonl for paired bootstrap 95%% CIs.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Locked decoding seed.")
    parser.add_argument(
        "--bootstrap-b",
        type=int,
        default=DEFAULT_BOOTSTRAP_B,
        help="Bootstrap resamples B (default: 2000).",
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=DEFAULT_BOOTSTRAP_SEED,
        help="Bootstrap RNG seed (default: 42).",
    )
    parser.add_argument("--device", default=None, help="Torch device override (e.g. cuda, cpu).")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit on prompt count.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    exp_id = args.exp_id
    output_root = Path(args.output_root)
    wav_dir = args.wav_dir

    if args.rescore_dir is not None:
        rescore_path = Path(args.rescore_dir).resolve()
        if (rescore_path / "wavs").is_dir():
            wav_dir = str(rescore_path / "wavs")
            if exp_id is None:
                exp_id = rescore_path.name
            if args.output_root == str(DEFAULT_OUTPUT_ROOT):
                output_root = rescore_path.parent
        elif rescore_path.is_dir():
            wav_dir = str(rescore_path)
            if exp_id is None:
                exp_id = (
                    rescore_path.parent.name
                    if rescore_path.name == "wavs"
                    else rescore_path.name
                )
            if args.output_root == str(DEFAULT_OUTPUT_ROOT) and rescore_path.name == "wavs":
                output_root = rescore_path.parent.parent
        else:
            raise FileNotFoundError(f"--rescore-dir does not exist: {rescore_path}")

    if not exp_id:
        raise SystemExit("[ERROR] Either --exp-id or --rescore-dir must be provided.")

    metrics = run_eval_dev(
        exp_id=exp_id,
        prompts_path=args.prompts,
        output_root=output_root,
        base_model_dir=args.base_model_dir,
        edited_weights=args.edited_weights,
        wav_dir=wav_dir,
        base_wav_dir=args.base_wav_dir,
        audio_prompt_path=args.audio_prompt_path,
        baseline_metrics_path=args.baseline_metrics,
        seed=args.seed,
        bootstrap_b=args.bootstrap_b,
        bootstrap_seed=args.bootstrap_seed,
        device=args.device,
        limit=args.limit,
    )
    print(
        json.dumps(
            {
                "exp_id": metrics["exp_id"],
                "num_utterances": metrics["num_utterances"],
                "official_wsp_compliant": metrics["official_wsp_compliant"],
                "overall_means": metrics["overall"]["means"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
