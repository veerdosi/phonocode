"""Option B persistent 1-GPU warm worker polling a Lustre JSON RPC queue.

Loads base monolingual ``ChatterboxTTS`` and evaluation models once into VRAM,
serves ``synth``, ``eval_dev``, ``probe``, ``reload_weights``, and ``shutdown``
requests atomically via ``.tmp`` + ``fsync`` + ``os.replace``, swaps editable
``T3``/``S3Gen`` weights in VRAM without reloading ASR or speaker-encoder
models, and auto-exits cleanly after ``IDLE_TIMEOUT_SEC`` seconds of inactivity.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import logging
import math
import os
import signal
import socket
import struct
import time
import traceback
import wave
from pathlib import Path
from typing import Any, Optional, Protocol

from hpc.rpc_schema import (
    REQUIRED_FORBIDDEN_PATTERNS,
    REQUIRED_MODEL_PIN_FILES,
    RpcValidationError,
    WorkerStatus,
    atomic_write_json,
    load_hpc_config,
    make_response,
    parse_request,
    read_json_file,
    utc_now_iso,
)
from phonocode.interfaces import DecodingConfig, RpcRequest

LOGGER = logging.getLogger("phonocode.warm_worker")

DEFAULT_IDLE_TIMEOUT_SEC = 1800.0
DEFAULT_POLL_INTERVAL_SEC = 1.0
DEFAULT_HEARTBEAT_INTERVAL_SEC = 30.0
SAMPLE_RATE = 24000


class WorkerBackend(Protocol):
    """Injectable execution backend for production GPU or local CPU testing."""

    @property
    def loaded_weights(self) -> str: ...

    @property
    def eval_models_loaded(self) -> list[str]: ...

    @property
    def gpu_name(self) -> Optional[str]: ...

    def gpu_peak_mb(self) -> Optional[int]: ...

    def load_initial(self) -> None: ...

    def synth(self, payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]: ...

    def eval_dev(self, payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]: ...

    def probe(self, payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]: ...

    def reload_weights(self, payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]: ...


def _write_pcm16_wav(path: Path, duration_s: float = 0.1, freq_hz: float = 440.0, sr: int = SAMPLE_RATE) -> Path:
    """Write a tiny deterministic PCM-16 WAV file using only the Python stdlib."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n_frames = max(1, int(sr * duration_s))
    tmp_path = path.parent / f".{path.name}.{os.getpid()}.tmp"
    with wave.open(str(tmp_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(n_frames):
            sample = int(8000 * math.sin(2.0 * math.pi * freq_hz * (i / sr)))
            frames.extend(struct.pack("<h", sample))
        wf.writeframes(bytes(frames))
    os.replace(tmp_path, path)
    return path


def _validate_monolingual_base_dir(base_dir: Path) -> None:
    """Verify ``base_dir`` has ONLY the 5 pinned monolingual files and zero multilingual files."""
    if not base_dir.is_dir():
        raise FileNotFoundError(f"Base model directory does not exist: {base_dir}")

    entries = [p.name for p in base_dir.iterdir() if p.is_file()]
    for name in entries:
        for pat in REQUIRED_FORBIDDEN_PATTERNS:
            if fnmatch.fnmatch(name, pat) or "multilingual" in name.lower():
                raise RuntimeError(
                    f"Forbidden multilingual checkpoint file detected in {base_dir}: {name!r}"
                )

    missing = [f for f in REQUIRED_MODEL_PIN_FILES if not (base_dir / f).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Base model directory {base_dir} missing pinned monolingual files: {missing}"
        )


class InMemoryMockBackend:
    """Deterministic CPU-only backend for unit tests and local dry runs.

    Explicitly tracks load counts for TTS, speaker encoder (``ve``), and ASR/CTC
    eval models so tests can assert that ``reload_weights`` swaps only TTS
    weights while leaving ASR and speaker-encoder models resident.
    """

    def __init__(
        self,
        eval_models: Optional[list[str]] = None,
        gpu_name: str = "MOCK-CPU-GPU",
    ) -> None:
        self._eval_models = list(
            eval_models
            or [
                "openai/whisper-large-v3",
                "vasista22/whisper-hindi-large-v2",
                "Harveenchadha/vakyansh-wav2vec2-hindi-him-4200",
                "facebook/wav2vec2-xlsr-53-espeak-cv-ft",
            ]
        )
        self._gpu_name = gpu_name
        self._loaded_weights = "base"
        self.tts_load_count = 0
        self.speaker_encoder_load_count = 0
        self.asr_load_count = 0
        self.eval_model_load_counts: dict[str, int] = {}
        self.weight_reload_count = 0
        self.weight_history: list[str] = []
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.param_checksum = "mock-base-checksum-0000"

    @property
    def loaded_weights(self) -> str:
        return self._loaded_weights

    @property
    def eval_models_loaded(self) -> list[str]:
        return list(self._eval_models) if self.asr_load_count > 0 else []

    @property
    def gpu_name(self) -> Optional[str]:
        return self._gpu_name

    def gpu_peak_mb(self) -> Optional[int]:
        return 128

    def load_initial(self) -> None:
        self.tts_load_count += 1
        self.speaker_encoder_load_count += 1
        self.asr_load_count += 1
        for model_id in self._eval_models:
            self.eval_model_load_counts[model_id] = self.eval_model_load_counts.get(model_id, 0) + 1
        self._loaded_weights = "base"
        self.weight_history.append("base")

    def synth(self, payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        self.calls.append(("synth", dict(payload)))
        if payload.get("fail_for_test"):
            raise RuntimeError("Simulated synth failure")

        prompts = payload.get("prompts")
        if prompts is None:
            text = payload.get("text", "Hello world")
            prompts = [{"id": payload.get("utterance_id", "utt_001"), "text": text}]

        output_dir = Path(payload["output_dir"]) if payload.get("output_dir") else None
        wav_paths: list[str] = []
        if output_dir is not None:
            wav_dir = output_dir / "wavs"
            for idx, item in enumerate(prompts):
                utt_id = item["id"] if isinstance(item, dict) else f"utt_{idx:03d}"
                wav_path = _write_pcm16_wav(wav_dir / f"{utt_id}.wav")
                wav_paths.append(str(wav_path))

        decoding = DecodingConfig().to_dict()
        artifacts = {
            "wavs": wav_paths,
            "loaded_weights": self._loaded_weights,
            "official_wsp_compliant": payload.get("audio_prompt_path") is None,
        }
        metrics = {
            "num_utterances": len(prompts),
            "sample_rate": SAMPLE_RATE,
            "decoding": decoding,
        }
        return artifacts, metrics

    def eval_dev(self, payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        self.calls.append(("eval_dev", dict(payload)))
        output_dir = Path(payload["output_dir"]) if payload.get("output_dir") else None
        metrics = {
            "exp_id": payload.get("exp_id", "mock_eval"),
            "loaded_weights": self._loaded_weights,
            "official_wsp_compliant": payload.get("audio_prompt_path") is None,
            "overall": {
                "whisper_en_wer": 0.12,
                "whisper_hi_cer": 0.18,
                "ctc_ipa_per": 0.21,
                "ctc_hi_cer": 0.19,
                "speaker_sim": 0.94,
            },
            "eval_models_used": list(self._eval_models),
        }
        artifacts: dict[str, Any] = {"loaded_weights": self._loaded_weights}
        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
            metrics_path = atomic_write_json(output_dir / "metrics.json", metrics)
            sample_wav = _write_pcm16_wav(output_dir / "wavs" / "M1_01.wav")
            artifacts["metrics_json"] = str(metrics_path)
            artifacts["wavs"] = [str(sample_wav)]
        return artifacts, metrics

    def probe(self, payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        self.calls.append(("probe", dict(payload)))
        target = payload.get("target", "both")
        before_checksum = self.param_checksum
        summary = {
            "target": target,
            "loaded_weights": self._loaded_weights,
            "weights_unchanged": before_checksum == self.param_checksum,
            "layers_probed": ["t3.block_0", "s3gen.block_0"] if target == "both" else [f"{target}.block_0"],
        }
        artifacts: dict[str, Any] = {}
        if payload.get("output_dir"):
            out_path = atomic_write_json(Path(payload["output_dir"]) / "probe_summary.json", summary)
            artifacts["probe_summary_json"] = str(out_path)
        return artifacts, summary

    def reload_weights(self, payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        self.calls.append(("reload_weights", dict(payload)))
        weights_path = payload.get("weights_path")
        new_label = "base" if weights_path in (None, "", "base") else str(weights_path)
        previous = self._loaded_weights
        self._loaded_weights = new_label
        self.weight_reload_count += 1
        self.weight_history.append(new_label)
        self.param_checksum = f"mock-checksum-{new_label}-{self.weight_reload_count}"
        artifacts = {
            "previous_weights": previous,
            "loaded_weights": self._loaded_weights,
        }
        metrics = {
            "reloaded_components": ["t3_cfg", "s3gen"],
            "asr_reloaded": False,
            "speaker_encoder_reloaded": False,
            "weight_reload_count": self.weight_reload_count,
        }
        return artifacts, metrics


class WhisperTranscriberAdapter:
    """Adapter wrapping a resident Whisper model+processor for ``DualASREvaluator``."""

    def __init__(self, processor: Any, model: Any, device: str, torch_mod: Any = None) -> None:
        self.processor = processor
        self.model = model
        self.device = device
        self._torch = torch_mod

    def transcribe(
        self,
        audio: Any,
        sample_rate: int,
        *,
        language: Optional[str] = None,
        task: str = "transcribe",
    ) -> str:
        torch = self._torch
        if torch is None:
            import torch
            self._torch = torch

        audio_16k = _resample_audio_16k(audio, sample_rate)
        with torch.inference_mode():
            inputs = self.processor(audio_16k, sampling_rate=16000, return_tensors="pt")
            model_dtype = getattr(self.model, "dtype", None)
            moved: dict[str, Any] = {}
            for key, val in inputs.items():
                if hasattr(val, "to"):
                    if key == "input_features" and model_dtype is not None and val.is_floating_point():
                        moved[key] = val.to(device=self.device, dtype=model_dtype)
                    else:
                        moved[key] = val.to(device=self.device)
                else:
                    moved[key] = val
            gen_cfg = getattr(self.model, "generation_config", None)
            supports_lang_kwarg = bool(getattr(gen_cfg, "lang_to_id", None))
            gen_kwargs: dict[str, Any] = {}
            if supports_lang_kwarg or gen_cfg is None:
                gen_kwargs["task"] = task
                if language is not None:
                    gen_kwargs["language"] = language
            elif language is not None and hasattr(self.processor, "get_decoder_prompt_ids"):
                gen_kwargs["forced_decoder_ids"] = self.processor.get_decoder_prompt_ids(
                    language=language, task=task
                )
            pred_ids = self.model.generate(**moved, **gen_kwargs)
            decoded = self.processor.batch_decode(pred_ids, skip_special_tokens=True)
        return str(decoded[0]).strip() if decoded else ""


class CTCScorerAdapter:
    """Adapter wrapping a resident Wav2Vec2 CTC model+processor for ``DualASREvaluator``."""

    def __init__(self, processor: Any, model: Any, device: str, torch_mod: Any = None) -> None:
        self.processor = processor
        self.model = model
        self.device = device
        self._torch = torch_mod

    def transcribe(self, audio: Any, sample_rate: int) -> str:
        torch = self._torch
        if torch is None:
            import torch
            self._torch = torch

        audio_16k = _resample_audio_16k(audio, sample_rate)
        with torch.inference_mode():
            inputs = self.processor(audio_16k, sampling_rate=16000, return_tensors="pt")
            moved = {
                k: (v.to(device=self.device) if hasattr(v, "to") else v)
                for k, v in inputs.items()
            }
            outputs = self.model(**moved)
            logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
            pred_ids = logits.argmax(dim=-1)
            try:
                decoded = self.processor.batch_decode(pred_ids, skip_special_tokens=True)
            except TypeError:
                decoded = self.processor.batch_decode(pred_ids)
        import re

        raw = str(decoded[0]).strip() if decoded else ""
        cleaned = re.sub(r"</?(?:s|pad|unk|bos|eos)>|\[(?:PAD|UNK|BOS|EOS)\]", "", raw, flags=re.IGNORECASE)
        return " ".join(cleaned.replace("|", " ").split())


def _resample_audio_16k(audio: Any, sample_rate: int) -> Any:
    """Convert waveform to 1-D float32 numpy array at 16 kHz."""
    import numpy as np

    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1).astype(np.float32)
    if sample_rate == 16000 or arr.size == 0:
        return arr

    try:
        from scipy.signal import resample_poly

        g = math.gcd(int(sample_rate), 16000)
        up = 16000 // g
        down = int(sample_rate) // g
        return resample_poly(arr, up, down).astype(np.float32)
    except Exception:
        target_len = max(1, int(round(arr.shape[0] * (16000.0 / float(sample_rate)))))
        x_old = np.linspace(0.0, 1.0, num=arr.shape[0], endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
        return np.interp(x_new, x_old, arr).astype(np.float32)


class ChatterboxWarmBackend:
    """Production ASPIRE 2A GPU backend keeping Chatterbox + eval models resident in VRAM."""

    def __init__(
        self,
        base_model_dir: Path | str,
        eval_models: list[str],
        device: str = "cuda",
        load_eval_models: bool = True,
    ) -> None:
        self.base_model_dir = Path(base_model_dir)
        self._eval_model_ids = list(eval_models)
        self.device = device
        self.load_eval_models = load_eval_models
        self._loaded_weights = "base"
        self._runner: Any = None
        self._eval_handles: dict[str, Any] = {}
        self._gpu_name: Optional[str] = None
        self._torch: Any = None

    @property
    def loaded_weights(self) -> str:
        return self._loaded_weights

    @property
    def eval_models_loaded(self) -> list[str]:
        return list(self._eval_handles.keys())

    @property
    def gpu_name(self) -> Optional[str]:
        return self._gpu_name

    def gpu_peak_mb(self) -> Optional[int]:
        if self._torch is not None and self._torch.cuda.is_available():
            return int(self._torch.cuda.max_memory_allocated() // (1024 * 1024))
        return None

    def load_initial(self) -> None:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

        _validate_monolingual_base_dir(self.base_model_dir)

        import torch

        self._torch = torch
        if self.device.startswith("cuda") and torch.cuda.is_available():
            self._gpu_name = torch.cuda.get_device_name(0)
        else:
            self.device = "cpu"
            self._gpu_name = "CPU"

        from phonocode.runner import PhonoCodeRunner

        LOGGER.info("Loading pinned monolingual ChatterboxTTS from %s on %s", self.base_model_dir, self.device)
        self._runner = PhonoCodeRunner(base_dir=self.base_model_dir, device=self.device)
        self._loaded_weights = "base"

        if self.load_eval_models:
            self._load_eval_models_once()

    def _load_eval_models_once(self) -> None:
        """Load ASR and LM-free CTC evaluation models once from local offline HF cache."""
        from transformers import (
            AutoModelForCTC,
            AutoModelForSpeechSeq2Seq,
            AutoProcessor,
            Wav2Vec2CTCTokenizer,
            Wav2Vec2FeatureExtractor,
            Wav2Vec2Processor,
        )

        torch = self._torch
        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        for model_id in self._eval_model_ids:
            LOGGER.info("Pre-loading offline eval model into VRAM: %s", model_id)
            if "whisper" in model_id.lower():
                processor = AutoProcessor.from_pretrained(model_id, local_files_only=True)
                model = AutoModelForSpeechSeq2Seq.from_pretrained(
                    model_id,
                    torch_dtype=dtype,
                    local_files_only=True,
                ).to(self.device)
                gen_cfg = getattr(model, "generation_config", None)
                if gen_cfg is not None:
                    if getattr(gen_cfg, "forced_decoder_ids", None) is not None:
                        gen_cfg.forced_decoder_ids = None
                    if getattr(gen_cfg, "suppress_tokens", None) == []:
                        gen_cfg.suppress_tokens = None
                    if getattr(gen_cfg, "begin_suppress_tokens", None) == []:
                        gen_cfg.begin_suppress_tokens = None
                cfg_obj = getattr(model, "config", None)
                if cfg_obj is not None:
                    if getattr(cfg_obj, "forced_decoder_ids", None) is not None:
                        cfg_obj.forced_decoder_ids = None
                    if getattr(cfg_obj, "suppress_tokens", None) == []:
                        cfg_obj.suppress_tokens = None
                    if getattr(cfg_obj, "begin_suppress_tokens", None) == []:
                        cfg_obj.begin_suppress_tokens = None
            else:
                try:
                    processor = AutoProcessor.from_pretrained(
                        model_id, local_files_only=True, do_phonemize=False
                    )
                except Exception:
                    fe = Wav2Vec2FeatureExtractor.from_pretrained(
                        model_id, local_files_only=True
                    )
                    tok = Wav2Vec2CTCTokenizer.from_pretrained(
                        model_id, local_files_only=True
                    )
                    processor = Wav2Vec2Processor(feature_extractor=fe, tokenizer=tok)
                model = AutoModelForCTC.from_pretrained(
                    model_id,
                    local_files_only=True,
                ).to(self.device)
            model.eval()
            for param in model.parameters():
                param.requires_grad_(False)
            self._eval_handles[model_id] = {"processor": processor, "model": model}

    def synth(self, payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        import soundfile as sf

        prompts = payload.get("prompts")
        if prompts is None:
            text = payload["text"]
            prompts = [{"id": payload.get("utterance_id", "utt_001"), "text": text}]

        output_dir = Path(payload["output_dir"])
        wav_dir = output_dir / "wavs"
        wav_dir.mkdir(parents=True, exist_ok=True)
        seed = payload.get("seed")
        audio_prompt_path = payload.get("audio_prompt_path")

        wav_paths: list[str] = []
        metadata_rows: list[dict[str, Any]] = []
        for idx, item in enumerate(prompts):
            utt_id = item["id"] if isinstance(item, dict) else f"utt_{idx:03d}"
            text = item["text"] if isinstance(item, dict) else str(item)
            audio, sr, meta = self._runner.synthesize(
                text=text,
                seed=seed,
                audio_prompt_path=audio_prompt_path,
            )
            wav_path = wav_dir / f"{utt_id}.wav"
            sf.write(str(wav_path), audio, sr)
            wav_paths.append(str(wav_path))
            metadata_rows.append({"id": utt_id, **meta})

        meta_path = atomic_write_json(output_dir / "synth_metadata.json", {"utterances": metadata_rows})
        return (
            {
                "wavs": wav_paths,
                "metadata_json": str(meta_path),
                "loaded_weights": self._loaded_weights,
            },
            {
                "num_utterances": len(wav_paths),
                "official_wsp_compliant": audio_prompt_path is None,
            },
        )

    def _build_asr_evaluator(self) -> Any:
        """Build a ``DualASREvaluator`` backed by resident VRAM eval handles."""
        if not self._eval_handles:
            return None

        from eval.asr_metrics import DualASREvaluator

        def _whisper(model_id: str) -> Optional[WhisperTranscriberAdapter]:
            handle = self._eval_handles.get(model_id)
            if handle is None:
                return None
            return WhisperTranscriberAdapter(
                processor=handle["processor"],
                model=handle["model"],
                device=self.device,
                torch_mod=self._torch,
            )

        def _ctc(model_id: str) -> Optional[CTCScorerAdapter]:
            handle = self._eval_handles.get(model_id)
            if handle is None:
                return None
            return CTCScorerAdapter(
                processor=handle["processor"],
                model=handle["model"],
                device=self.device,
                torch_mod=self._torch,
            )

        return DualASREvaluator(
            whisper_v3=_whisper("openai/whisper-large-v3"),
            whisper_hi=_whisper("vasista22/whisper-hindi-large-v2"),
            ctc_ipa=_ctc("facebook/wav2vec2-xlsr-53-espeak-cv-ft"),
            ctc_hindi=_ctc("Harveenchadha/vakyansh-wav2vec2-hindi-him-4200"),
        )

    def eval_dev(self, payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        from eval.eval_dev import run_eval_dev

        output_dir = Path(payload["output_dir"])
        output_dir.mkdir(parents=True, exist_ok=True)

        kwargs: dict[str, Any] = {
            "exp_id": output_dir.name,
            "output_root": output_dir.parent,
            "runner": self._runner,
            "base_model_dir": self.base_model_dir,
            "audio_prompt_path": payload.get("audio_prompt_path"),
            "baseline_metrics_path": payload.get("baseline_metrics_path") or payload.get("baseline_metrics"),
            "device": self.device,
        }
        if payload.get("prompts_path") is not None:
            kwargs["prompts_path"] = payload["prompts_path"]
        if payload.get("base_wav_dir") is not None:
            kwargs["base_wav_dir"] = payload["base_wav_dir"]
        if payload.get("wav_dir") is not None:
            kwargs["wav_dir"] = payload["wav_dir"]
        if payload.get("seed") is not None:
            kwargs["seed"] = int(payload["seed"])
        if payload.get("limit") is not None:
            kwargs["limit"] = int(payload["limit"])
        if payload.get("bootstrap_b") is not None:
            kwargs["bootstrap_b"] = int(payload["bootstrap_b"])
        if payload.get("bootstrap_seed") is not None:
            kwargs["bootstrap_seed"] = int(payload["bootstrap_seed"])

        asr_evaluator = self._build_asr_evaluator()
        if asr_evaluator is not None:
            kwargs["asr_evaluator"] = asr_evaluator

        result = run_eval_dev(**kwargs)
        metrics_path = output_dir / "metrics.json"
        if not metrics_path.exists():
            atomic_write_json(metrics_path, result)
        return (
            {
                "metrics_json": str(metrics_path),
                "output_dir": str(output_dir),
                "loaded_weights": self._loaded_weights,
            },
            result,
        )

    def _default_s3gen_contrast_pairs(self, payload: dict[str, Any]) -> list[dict[str, Any]]:
        torch = self._torch
        if torch is None:
            import torch
            self._torch = torch

        seed = int(payload.get("seed", 1337))
        seq_len = int(payload.get("seq_len", 32))
        vocab_size = int(payload.get("speech_vocab_size", 6561))

        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed)
        tok_a = torch.randint(0, vocab_size, (1, seq_len), generator=gen, dtype=torch.long)
        tok_b = torch.randint(0, vocab_size, (1, seq_len), generator=gen, dtype=torch.long)
        if self.device.startswith("cuda") and torch.cuda.is_available():
            tok_a = tok_a.to(self.device)
            tok_b = tok_b.to(self.device)
        return [
            {
                "id": "synthetic_s3gen_pair_0",
                "pair_id": "synthetic_s3gen_pair_0",
                "a": tok_a,
                "b": tok_b,
                "input_a": tok_a,
                "input_b": tok_b,
            }
        ]

    def probe(self, payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        target = payload.get("target", "both")
        output_dir = Path(payload["output_dir"])
        output_dir.mkdir(parents=True, exist_ok=True)
        cache_format = payload.get("cache_format", "npz")
        tts_model = getattr(self._runner, "model", self._runner)
        summary: dict[str, Any] = {"target": target, "loaded_weights": self._loaded_weights}

        if target in ("t3", "both"):
            from probes.inspect_t3 import inspect_t3

            t3_mod = getattr(tts_model, "t3", None)
            t3_kwargs: dict[str, Any] = {
                "model": t3_mod,
                "tokenizer_path": self.base_model_dir / "tokenizer.json",
                "contrast_pairs": payload.get("contrast_pairs"),
                "output_dir": output_dir / "t3",
                "cache_format": cache_format,
            }
            if t3_mod is not None and hasattr(t3_mod, "tfmr") and hasattr(t3_mod, "text_emb"):
                def _t3_forward(first: Any, second: Any = None) -> Any:
                    mod = t3_mod if second is None else first
                    toks = first if second is None else second
                    embeds = mod.text_emb(toks)
                    pos_emb = getattr(mod, "text_pos_emb", None)
                    if pos_emb is not None and getattr(getattr(mod, "hp", None), "input_pos_emb", None) == "learned":
                        embeds = embeds + pos_emb(toks)
                    return mod.tfmr(inputs_embeds=embeds)

                t3_kwargs["forward_fn"] = _t3_forward
            if payload.get("hindi_words") is not None:
                t3_kwargs["hindi_words"] = payload["hindi_words"]
            if payload.get("english_words") is not None:
                t3_kwargs["english_words"] = payload["english_words"]
            summary["t3"] = inspect_t3(**t3_kwargs)

        if target in ("s3gen", "both"):
            from probes.inspect_s3gen import inspect_s3gen

            s3gen_mod = getattr(tts_model, "s3gen", None)
            if s3gen_mod is None:
                raise RuntimeError("Resident TTS model exposes no 's3gen' module to probe.")

            contrast_pairs = payload.get("s3gen_contrast_pairs")
            if contrast_pairs is None:
                contrast_pairs = payload.get("contrast_pairs")
            if contrast_pairs is None:
                contrast_pairs = self._default_s3gen_contrast_pairs(payload)

            forward_fn = None
            conds = getattr(tts_model, "conds", None)
            ref_dict = getattr(conds, "gen", None) if conds is not None else None
            if hasattr(s3gen_mod, "inference") and ref_dict is not None:
                def _s3gen_forward(first: Any, second: Any = None) -> Any:
                    if second is None:
                        return s3gen_mod.inference(speech_tokens=first, ref_dict=ref_dict, finalize=True)
                    return first.inference(speech_tokens=second, ref_dict=ref_dict, finalize=True)

                forward_fn = _s3gen_forward

            s3gen_kwargs: dict[str, Any] = {
                "model": s3gen_mod,
                "contrast_pairs": contrast_pairs,
                "output_dir": output_dir / "s3gen",
                "cache_format": cache_format,
            }
            if payload.get("target_submodules") is not None:
                s3gen_kwargs["target_submodules"] = payload["target_submodules"]
            if forward_fn is not None:
                s3gen_kwargs["forward_fn"] = forward_fn
            summary["s3gen"] = inspect_s3gen(**s3gen_kwargs)

        if target == "m1":
            # Resolve the fixed experiment entry point afresh after each code sync.
            # The ordinary synthesis and evaluation paths remain independent.
            import runpy

            run = runpy.run_module("experiments.m1.worker")["run"]
            summary["m1"] = run(self, payload, output_dir)

        if target == "baselines_smoke":
            import shutil
            import subprocess
            import sys
            from safetensors import safe_open

            repo_root = Path(__file__).resolve().parents[1]
            smoke_tmp = output_dir / "_baselines_smoke_tmp"
            smoke_tmp.mkdir(parents=True, exist_ok=True)
            try:
                # 1. random_edit_control.py against real frozen base checkpoint
                t3_path = self.base_model_dir / "t3_cfg.safetensors"
                with safe_open(str(t3_path), framework="pt", device="cpu") as sf_handle:
                    first_key = sorted(sf_handle.keys())[0]
                    first_shape = list(sf_handle.get_slice(first_key).get_shape())
                meta_path = smoke_tmp / "smoke_edit_meta.json"
                ctrl_dir = smoke_tmp / "random_ctrl_ckpt"
                meta_path.write_text(
                    json.dumps(
                        {
                            "layers": {
                                first_key: {
                                    "file": "t3_cfg.safetensors",
                                    "tensor_key": first_key,
                                    "shape": first_shape,
                                    "changed_params": 64,
                                    "l2_norm": 0.01,
                                }
                            }
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                ctrl_proc = subprocess.run(
                    [
                        sys.executable,
                        str(repo_root / "baselines" / "random_edit_control.py"),
                        "--metadata",
                        str(meta_path),
                        "--base-dir",
                        str(self.base_model_dir),
                        "--output-dir",
                        str(ctrl_dir),
                        "--seed",
                        "1337",
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                verify_out = output_dir / "random_ctrl_verify.json"
                verify_proc = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "phonocode.verify_constraints",
                        "--base-dir",
                        str(self.base_model_dir),
                        "--edited-dir",
                        str(ctrl_dir),
                        "--output-json",
                        str(verify_out),
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                # 2. Isolated lora_ceiling.py --smoke-test via subprocess (never imported)
                lora_out = output_dir / "lora_smoke"
                lora_proc = subprocess.run(
                    [
                        sys.executable,
                        str(repo_root / "baselines" / "lora_ceiling.py"),
                        "--smoke-test",
                        "--output-dir",
                        str(lora_out),
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                summary["baselines_smoke"] = {
                    "cuda_available": bool(self._torch and self._torch.cuda.is_available()),
                    "gpu_name": self._gpu_name,
                    "random_edit_control": json.loads(ctrl_proc.stdout),
                    "random_edit_verify_passed": bool(json.loads(verify_proc.stdout).get("passed")),
                    "lora_ceiling_smoke": json.loads(lora_proc.stdout),
                }
            finally:
                shutil.rmtree(smoke_tmp, ignore_errors=True)

        summary_path = atomic_write_json(output_dir / "probe_summary.json", summary)
        return {"probe_summary_json": str(summary_path), "output_dir": str(output_dir)}, summary

    def reload_weights(self, payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        weights_path = payload.get("weights_path")
        target = None if weights_path in (None, "", "base") else Path(weights_path)
        previous = self._loaded_weights
        self._runner.reload_weights(target)
        self._loaded_weights = "base" if target is None else str(target)
        return (
            {
                "previous_weights": previous,
                "loaded_weights": self._loaded_weights,
            },
            {
                "reloaded_components": ["t3_cfg", "s3gen"],
                "asr_reloaded": False,
                "speaker_encoder_reloaded": False,
            },
        )


class WarmWorker:
    """Lustre JSON queue RPC daemon with atomic writes and idle auto-exit watchdog."""

    def __init__(
        self,
        *,
        queue_dir: Path | str,
        inflight_dir: Path | str,
        results_dir: Path | str,
        status_file: Path | str,
        backend: WorkerBackend,
        idle_timeout_sec: float = DEFAULT_IDLE_TIMEOUT_SEC,
        poll_interval_sec: float = DEFAULT_POLL_INTERVAL_SEC,
        heartbeat_interval_sec: float = DEFAULT_HEARTBEAT_INTERVAL_SEC,
        pbs_job_id: Optional[str] = None,
        exec_host: Optional[str] = None,
    ) -> None:
        self.queue_dir = Path(queue_dir)
        self.inflight_dir = Path(inflight_dir)
        self.results_dir = Path(results_dir)
        self.status_file = Path(status_file)
        self.backend = backend
        self.idle_timeout_sec = float(idle_timeout_sec)
        self.poll_interval_sec = float(poll_interval_sec)
        self.heartbeat_interval_sec = float(heartbeat_interval_sec)
        self.pbs_job_id = pbs_job_id or os.environ.get("PBS_JOBID") or "local"
        self.exec_host = exec_host or os.environ.get("HOSTNAME") or socket.gethostname()

        self._started_at = utc_now_iso()
        self._last_activity_at = self._started_at
        self._last_activity_mono = time.monotonic()
        self._last_heartbeat_mono = 0.0
        self._jobs_completed = 0
        self._jobs_failed = 0
        self._stop_requested = False
        self._exit_reason: Optional[str] = None

    def request_stop(self, reason: str = "signal") -> None:
        """Signal the polling loop to terminate gracefully."""
        self._stop_requested = True
        if self._exit_reason is None:
            self._exit_reason = reason

    def _idle_remaining_sec(self) -> float:
        elapsed = time.monotonic() - self._last_activity_mono
        return max(0.0, self.idle_timeout_sec - elapsed)

    def _write_status(
        self,
        state: str,
        *,
        current_job_id: Optional[str] = None,
        idle_remaining_override: Optional[float] = None,
        exit_reason: Optional[str] = None,
    ) -> None:
        now_iso = utc_now_iso()
        remaining = (
            self._idle_remaining_sec()
            if idle_remaining_override is None
            else max(0.0, float(idle_remaining_override))
        )
        status = WorkerStatus(
            PBS_JOBID=self.pbs_job_id,
            exec_host=self.exec_host,
            heartbeat=now_iso,
            state=state,
            idle_remaining_sec=remaining,
            loaded_weights=self.backend.loaded_weights,
            gpu_name=self.backend.gpu_name,
            started_at=self._started_at,
            last_activity_at=self._last_activity_at,
            idle_timeout_sec=self.idle_timeout_sec,
            current_job_id=current_job_id,
            eval_models_loaded=self.backend.eval_models_loaded,
            jobs_completed=self._jobs_completed,
            jobs_failed=self._jobs_failed,
            exit_reason=exit_reason,
        )
        atomic_write_json(self.status_file, status.to_dict())
        self._last_heartbeat_mono = time.monotonic()

    def _discover_next_request(self) -> Optional[Path]:
        """Return the oldest visible ``*.json`` request in ``queue_dir``.

        Hidden files (``.*``) and temporary files (``*.tmp``) are ignored so
        producers writing atomically never expose partial files.
        """
        candidates: list[tuple[int, str, Path]] = []
        for entry in self.queue_dir.iterdir():
            name = entry.name
            if name.startswith(".") or not name.endswith(".json"):
                continue
            try:
                st = entry.stat()
            except FileNotFoundError:
                continue
            if not entry.is_file():
                continue
            candidates.append((st.st_mtime_ns, name, entry))
        if not candidates:
            return None
        candidates.sort(key=lambda item: (item[0], item[1]))
        return candidates[0][2]

    def _claim_request(self, queue_path: Path) -> Optional[Path]:
        inflight_path = self.inflight_dir / queue_path.name
        try:
            os.replace(queue_path, inflight_path)
            return inflight_path
        except FileNotFoundError:
            return None

    def _dispatch(self, req: RpcRequest) -> tuple[dict[str, Any], dict[str, Any], bool]:
        """Execute a validated request. Returns ``(artifacts, metrics, should_shutdown)``."""
        if req.task == "synth":
            artifacts, metrics = self.backend.synth(req.payload)
            return artifacts, metrics, False
        if req.task == "eval_dev":
            artifacts, metrics = self.backend.eval_dev(req.payload)
            return artifacts, metrics, False
        if req.task == "probe":
            artifacts, metrics = self.backend.probe(req.payload)
            return artifacts, metrics, False
        if req.task == "reload_weights":
            artifacts, metrics = self.backend.reload_weights(req.payload)
            return artifacts, metrics, False
        if req.task == "shutdown":
            return {"acknowledged": True}, {"reason": req.payload.get("reason", "rpc_shutdown")}, True
        raise RpcValidationError(f"Unsupported task: {req.task!r}")

    def _process_inflight(self, inflight_path: Path) -> bool:
        """Process one claimed inflight request file. Returns True if worker should shut down."""
        started_mono = time.monotonic()
        started_at = utc_now_iso()
        fallback_job_id = inflight_path.stem

        try:
            raw_data = read_json_file(inflight_path)
            req = parse_request(raw_data)
        except (json.JSONDecodeError, RpcValidationError, OSError) as exc:
            LOGGER.warning("Malformed RPC request %s: %s", inflight_path.name, exc)
            self._jobs_failed += 1
            self._last_activity_mono = time.monotonic()
            self._last_activity_at = utc_now_iso()
            resp = make_response(
                job_id=fallback_job_id,
                status="error",
                started_at=started_at,
                finished_at=utc_now_iso(),
                duration_s=time.monotonic() - started_mono,
                pbs_job_id=self.pbs_job_id,
                hostname=self.exec_host,
                gpu_name=self.backend.gpu_name,
                gpu_peak_mb=self.backend.gpu_peak_mb(),
                error=f"Malformed RPC request: {exc}",
            )
            atomic_write_json(self.results_dir / f"{fallback_job_id}.done.json", resp.to_dict())
            self._quarantine_inflight(inflight_path)
            self._write_status("idle")
            return False

        self._write_status("busy", current_job_id=req.job_id)
        should_shutdown = False
        try:
            artifacts, metrics, should_shutdown = self._dispatch(req)
            self._jobs_completed += 1
            resp = make_response(
                job_id=req.job_id,
                status="ok",
                started_at=started_at,
                finished_at=utc_now_iso(),
                duration_s=time.monotonic() - started_mono,
                pbs_job_id=self.pbs_job_id,
                hostname=self.exec_host,
                gpu_name=self.backend.gpu_name,
                gpu_peak_mb=self.backend.gpu_peak_mb(),
                artifacts=artifacts,
                metrics=metrics,
                error=None,
            )
        except Exception as exc:
            LOGGER.exception("Task %s (job_id=%s) failed", req.task, req.job_id)
            self._jobs_failed += 1
            resp = make_response(
                job_id=req.job_id,
                status="error",
                started_at=started_at,
                finished_at=utc_now_iso(),
                duration_s=time.monotonic() - started_mono,
                pbs_job_id=self.pbs_job_id,
                hostname=self.exec_host,
                gpu_name=self.backend.gpu_name,
                gpu_peak_mb=self.backend.gpu_peak_mb(),
                error=f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=3).strip()}",
            )

        atomic_write_json(self.results_dir / f"{req.job_id}.done.json", resp.to_dict())
        try:
            inflight_path.unlink()
        except FileNotFoundError:
            pass

        self._last_activity_mono = time.monotonic()
        self._last_activity_at = utc_now_iso()

        if should_shutdown:
            self._exit_reason = "shutdown"
            self._write_status("shutting_down")
            return True

        self._write_status("idle")
        return False

    def _quarantine_inflight(self, inflight_path: Path) -> None:
        failed_path = inflight_path.with_name(f"{inflight_path.name}.failed")
        try:
            os.replace(inflight_path, failed_path)
        except OSError:
            pass

    def run(self) -> str:
        """Run the warm-worker loop until shutdown RPC, signal, or idle timeout.

        Returns the exit reason string (``"shutdown"``, ``"idle_timeout"``, or ``"signal"``).
        """
        self.queue_dir.mkdir(parents=True, exist_ok=True)
        self.inflight_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.status_file.parent.mkdir(parents=True, exist_ok=True)

        self._write_status("starting")
        self.backend.load_initial()
        self._last_activity_mono = time.monotonic()
        self._last_activity_at = utc_now_iso()
        self._write_status("idle")

        try:
            while not self._stop_requested:
                next_req = self._discover_next_request()
                if next_req is not None:
                    claimed = self._claim_request(next_req)
                    if claimed is not None:
                        should_shutdown = self._process_inflight(claimed)
                        if should_shutdown:
                            break
                    continue

                remaining = self._idle_remaining_sec()
                if remaining <= 0.0:
                    LOGGER.info(
                        "Idle timeout reached (%.2fs); shutting down warm worker cleanly.",
                        self.idle_timeout_sec,
                    )
                    self._exit_reason = "idle_timeout"
                    break

                if (time.monotonic() - self._last_heartbeat_mono) >= self.heartbeat_interval_sec:
                    self._write_status("idle")

                sleep_for = min(self.poll_interval_sec, max(0.005, remaining))
                time.sleep(sleep_for)
        finally:
            reason = self._exit_reason or "unknown"
            override_rem = 0.0 if reason == "idle_timeout" else None
            self._write_status("exited", idle_remaining_override=override_rem, exit_reason=reason)

        return self._exit_reason or "unknown"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PhonoCode Option B persistent 1-GPU warm worker.")
    parser.add_argument("--config", type=str, default="config/hpc.yaml", help="Path to config/hpc.yaml")
    parser.add_argument("--base-dir", type=str, default=None, help="Override frozen chatterbox_base dir")
    parser.add_argument("--queue-dir", type=str, default=None, help="Override RPC queue directory")
    parser.add_argument("--inflight-dir", type=str, default=None, help="Override RPC inflight directory")
    parser.add_argument("--results-dir", type=str, default=None, help="Override RPC results directory")
    parser.add_argument("--status-file", type=str, default=None, help="Override worker status.json path")
    parser.add_argument(
        "--idle-timeout-sec",
        type=float,
        default=None,
        help="Idle auto-exit timeout in seconds (env IDLE_TIMEOUT_SEC also respected; default 1800)",
    )
    parser.add_argument("--poll-interval-sec", type=float, default=None, help="Queue poll interval in seconds")
    parser.add_argument("--heartbeat-interval-sec", type=float, default=None, help="Heartbeat cadence in seconds")
    parser.add_argument("--device", type=str, default="cuda", help="Torch device (default: cuda)")
    parser.add_argument("--skip-eval-models", action="store_true", help="Skip pre-loading eval models")
    parser.add_argument("--dry-run-mock", action="store_true", help="Use CPU InMemoryMockBackend (no GPU)")
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = build_arg_parser().parse_args(argv)
    cfg = load_hpc_config(args.config)
    wcfg = cfg["worker"]

    env_idle = os.environ.get("IDLE_TIMEOUT_SEC")
    idle_timeout = (
        args.idle_timeout_sec
        if args.idle_timeout_sec is not None
        else float(env_idle) if env_idle is not None else float(wcfg["idle_timeout_sec"])
    )
    poll_interval = (
        args.poll_interval_sec if args.poll_interval_sec is not None else float(wcfg["poll_interval_sec"])
    )
    heartbeat_interval = (
        args.heartbeat_interval_sec
        if args.heartbeat_interval_sec is not None
        else float(wcfg["heartbeat_interval_sec"])
    )

    if args.dry_run_mock:
        backend: WorkerBackend = InMemoryMockBackend(eval_models=cfg["eval_models"])
    else:
        backend = ChatterboxWarmBackend(
            base_model_dir=args.base_dir or cfg["base_model_dir"],
            eval_models=cfg["eval_models"],
            device=args.device,
            load_eval_models=not args.skip_eval_models,
        )

    worker = WarmWorker(
        queue_dir=args.queue_dir or wcfg["queue_dir"],
        inflight_dir=args.inflight_dir or wcfg["inflight_dir"],
        results_dir=args.results_dir or wcfg["results_dir"],
        status_file=args.status_file or wcfg["status_file"],
        backend=backend,
        idle_timeout_sec=idle_timeout,
        poll_interval_sec=poll_interval,
        heartbeat_interval_sec=heartbeat_interval,
    )

    def _handle_signal(signum: int, _frame: Any) -> None:
        LOGGER.info("Received signal %s; stopping warm worker cleanly.", signum)
        worker.request_stop(reason=f"signal_{signum}")

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    reason = worker.run()
    LOGGER.info("Warm worker exited cleanly (reason=%s).", reason)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
