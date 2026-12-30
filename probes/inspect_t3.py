"""Read-only PyTorch forward-hook mechanistic microscope for Chatterbox T3.

Strictly zero-gradient and non-mutating:
- Executes exclusively under ``torch.inference_mode()``.
- Verifies a bit-exact cryptographic SHA-256 checksum over every model
  parameter and buffer BEFORE and AFTER probing.
- Inspects ``EnTokenizer`` BPE splits on Romanized Hindi vs. English words
  directly from ``tokenizer.json`` (token counts, chars/token fertility,
  subword fragmentation, unknown/byte token rates).
- Caches ``T3`` token embeddings and attaches non-mutating forward hooks to
  ``T3`` transformer blocks to measure per-layer attention and FFN residual
  stream contributions (L2 norms, cosine similarities, and contrast-pair
  difference norms).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BYTE_TOKEN_RE = re.compile(r"^<0x[0-9a-fA-F]{2}>$")

DEFAULT_ROMANIZED_HINDI_WORDS: tuple[str, ...] = (
    "namaste",
    "shukriya",
    "bahut",
    "accha",
    "theek",
    "samajh",
    "bharat",
    "dilli",
    "khana",
    "paani",
    "ghar",
    "dost",
    "zindagi",
    "kya",
    "tumhara",
    "hamara",
)

DEFAULT_ENGLISH_WORDS: tuple[str, ...] = (
    "hello",
    "thanks",
    "very",
    "good",
    "fine",
    "understand",
    "india",
    "delhi",
    "food",
    "water",
    "home",
    "friend",
    "life",
    "what",
    "your",
    "our",
)

_ATTN_ATTR_CANDIDATES: tuple[str, ...] = (
    "self_attn",
    "attn",
    "attention",
    "self_attention",
    "mha",
)
_FFN_ATTR_CANDIDATES: tuple[str, ...] = (
    "mlp",
    "ffn",
    "feed_forward",
    "ff",
)


def compute_module_checksum(module: nn.Module) -> str:
    """Compute a bit-exact SHA-256 checksum over all parameters and buffers."""
    digest = hashlib.sha256()
    for kind, items in (
        ("param", sorted(module.named_parameters(), key=lambda kv: kv[0])),
        ("buffer", sorted(module.named_buffers(), key=lambda kv: kv[0])),
    ):
        for name, tensor in items:
            t_cpu = tensor.detach().cpu().contiguous()
            header = f"{kind}:{name}:{tuple(t_cpu.shape)}:{t_cpu.dtype}".encode("utf-8")
            digest.update(header)
            if t_cpu.numel() > 0:
                raw_bytes = t_cpu.reshape(-1).view(torch.uint8).numpy().tobytes()
                digest.update(raw_bytes)
    return digest.hexdigest()


class _SimpleHFBPETokenizer:
    """Pure-Python reader & BPE encoder for HuggingFace ``tokenizer.json`` files."""

    def __init__(self, payload: Mapping[str, Any]) -> None:
        model = payload.get("model", {})
        vocab_raw = model.get("vocab", {})
        if not isinstance(vocab_raw, Mapping) or not vocab_raw:
            raise ValueError("tokenizer.json is missing a non-empty 'model.vocab'.")

        self.vocab: dict[str, int] = {str(k): int(v) for k, v in vocab_raw.items()}
        self.id_to_token: dict[int, str] = {v: k for k, v in self.vocab.items()}

        # Include added tokens if not already present in vocab
        for entry in payload.get("added_tokens", []) or []:
            if isinstance(entry, Mapping) and "content" in entry and "id" in entry:
                tok = str(entry["content"])
                tid = int(entry["id"])
                self.vocab.setdefault(tok, tid)
                self.id_to_token.setdefault(tid, tok)

        self.unk_token: Optional[str] = model.get("unk_token")
        if self.unk_token is None:
            for candidate in ("<unk>", "[UNK]", "<UNK>", "unk"):
                if candidate in self.vocab:
                    self.unk_token = candidate
                    break
        self.unk_id: int = (
            self.vocab[self.unk_token]
            if self.unk_token is not None and self.unk_token in self.vocab
            else -1
        )
        self.byte_fallback: bool = bool(model.get("byte_fallback", False)) or any(
            BYTE_TOKEN_RE.match(tok) for tok in self.vocab
        )

        # Parse merges: supports both "a b" strings and ["a", "b"] pairs
        merges_raw = model.get("merges", []) or []
        self.merge_ranks: dict[tuple[str, str], int] = {}
        for rank, merge in enumerate(merges_raw):
            if isinstance(merge, str):
                parts = merge.split(" ")
                if len(parts) == 2:
                    self.merge_ranks[(parts[0], parts[1])] = rank
            elif isinstance(merge, (list, tuple)) and len(merge) == 2:
                self.merge_ranks[(str(merge[0]), str(merge[1]))] = rank

        # Detect optional word-boundary prefix marker (Metaspace ▁ or ByteLevel Ġ)
        self.word_prefix: str = ""
        pre_tok = payload.get("pre_tokenizer") or {}
        pre_str = json.dumps(pre_tok)
        if "Metaspace" in pre_str or any(k.startswith("\u2581") for k in self.vocab):
            self.word_prefix = "\u2581"
        elif "ByteLevel" in pre_str or any(k.startswith("\u0120") for k in self.vocab):
            self.word_prefix = "\u0120"

    def _bpe_merge(self, symbols: list[str]) -> list[str]:
        if len(symbols) <= 1 or not self.merge_ranks:
            return symbols
        word = list(symbols)
        while len(word) > 1:
            best_rank: Optional[int] = None
            best_pair: Optional[tuple[str, str]] = None
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                rank = self.merge_ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            merged: list[str] = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and (word[i], word[i + 1]) == best_pair:
                    merged.append(word[i] + word[i + 1])
                    i += 2
                else:
                    merged.append(word[i])
                    i += 1
            word = merged
        return word

    def encode_word(self, word: str) -> tuple[list[str], list[int]]:
        """Tokenize a single word into BPE tokens and token IDs."""
        if not word:
            return [], []

        if word in self.vocab:
            return [word], [self.vocab[word]]

        prefixed = f"{self.word_prefix}{word}" if self.word_prefix else word
        if self.word_prefix and prefixed in self.vocab:
            return [prefixed], [self.vocab[prefixed]]

        # Start from character symbols (only prepending word_prefix if the prefix
        # symbol or merged prefixed forms appear in vocab)
        if self.word_prefix and (
            self.word_prefix in self.vocab
            or any(k.startswith(self.word_prefix + word[0]) for k in self.vocab)
        ):
            initial = list(prefixed)
        else:
            initial = list(word)

        pieces = self._bpe_merge(initial)

        tokens: list[str] = []
        token_ids: list[int] = []
        for piece in pieces:
            if piece in self.vocab:
                tokens.append(piece)
                token_ids.append(self.vocab[piece])
            elif self.byte_fallback:
                for b in piece.encode("utf-8"):
                    btok = f"<0x{b:02X}>"
                    if btok in self.vocab:
                        tokens.append(btok)
                        token_ids.append(self.vocab[btok])
                    elif btok.lower() in self.vocab:
                        tokens.append(btok.lower())
                        token_ids.append(self.vocab[btok.lower()])
                    else:
                        unk_label = self.unk_token or "<unk>"
                        tokens.append(unk_label)
                        token_ids.append(self.unk_id)
            else:
                unk_label = self.unk_token or "<unk>"
                tokens.append(unk_label)
                token_ids.append(self.unk_id)

        return tokens, token_ids

    def encode_text(self, text: str) -> tuple[list[str], list[int]]:
        all_tokens: list[str] = []
        all_ids: list[int] = []
        for word in text.strip().split():
            toks, ids = self.encode_word(word)
            all_tokens.extend(toks)
            all_ids.extend(ids)
        return all_tokens, all_ids


def _is_byte_token(tok: str) -> bool:
    return bool(BYTE_TOKEN_RE.match(tok))


def _summarize_word_group(
    tokenizer: _SimpleHFBPETokenizer, words: Sequence[str]
) -> dict[str, Any]:
    per_word: list[dict[str, Any]] = []
    total_chars = 0
    total_tokens = 0
    fragmented_words = 0
    unknown_tokens = 0
    byte_tokens = 0

    for raw_word in words:
        word = str(raw_word).strip()
        if not word:
            continue
        tokens, token_ids = tokenizer.encode_word(word)
        n_tok = len(tokens)
        n_chars = len(word)
        is_frag = n_tok > 1
        n_unk = sum(
            1
            for tok, tid in zip(tokens, token_ids)
            if (tokenizer.unk_token is not None and tok == tokenizer.unk_token)
            or tid == -1
        )
        n_byte = sum(1 for tok in tokens if _is_byte_token(tok))

        total_chars += n_chars
        total_tokens += n_tok
        fragmented_words += int(is_frag)
        unknown_tokens += n_unk
        byte_tokens += n_byte

        per_word.append(
            {
                "word": word,
                "tokens": tokens,
                "token_ids": token_ids,
                "token_count": n_tok,
                "char_count": n_chars,
                "chars_per_token": (n_chars / n_tok) if n_tok > 0 else 0.0,
                "fragmented": is_frag,
                "unknown_count": n_unk,
                "byte_token_count": n_byte,
            }
        )

    word_count = len(per_word)
    mean_tokens_per_word = (total_tokens / word_count) if word_count > 0 else 0.0
    chars_per_token = (total_chars / total_tokens) if total_tokens > 0 else 0.0
    fragmentation_rate = (fragmented_words / word_count) if word_count > 0 else 0.0
    unknown_rate = (unknown_tokens / total_tokens) if total_tokens > 0 else 0.0
    byte_rate = (byte_tokens / total_tokens) if total_tokens > 0 else 0.0

    return {
        "word_count": word_count,
        "total_chars": total_chars,
        "total_tokens": total_tokens,
        "mean_tokens_per_word": mean_tokens_per_word,
        "fertility": mean_tokens_per_word,
        "chars_per_token": chars_per_token,
        "subword_fragmentation_rate": fragmentation_rate,
        "unknown_token_rate": unknown_rate,
        "byte_token_rate": byte_rate,
        "per_word": per_word,
    }


def analyze_tokenizer_bpe(
    tokenizer_path: str | Path,
    hindi_words: Sequence[str] = DEFAULT_ROMANIZED_HINDI_WORDS,
    english_words: Sequence[str] = DEFAULT_ENGLISH_WORDS,
) -> dict[str, Any]:
    """Inspect ``EnTokenizer`` BPE splits on Romanized Hindi vs. English words."""
    path = Path(tokenizer_path)
    if not path.is_file():
        raise FileNotFoundError(f"tokenizer.json not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    tokenizer = _SimpleHFBPETokenizer(payload)
    hindi_stats = _summarize_word_group(tokenizer, hindi_words)
    english_stats = _summarize_word_group(tokenizer, english_words)

    eng_fert = english_stats["fertility"]
    fertility_ratio = (
        hindi_stats["fertility"] / eng_fert if eng_fert > 0.0 else float("nan")
    )

    return {
        "tokenizer_path": str(path),
        "vocab_size": len(tokenizer.vocab),
        "num_merges": len(tokenizer.merge_ranks),
        "unk_token": tokenizer.unk_token,
        "byte_fallback": tokenizer.byte_fallback,
        "romanized_hindi": hindi_stats,
        "english": english_stats,
        "comparison": {
            "hindi_to_english_fertility_ratio": (
                None if math.isnan(fertility_ratio) else fertility_ratio
            ),
            "fragmentation_rate_gap": (
                hindi_stats["subword_fragmentation_rate"]
                - english_stats["subword_fragmentation_rate"]
            ),
            "chars_per_token_gap": (
                english_stats["chars_per_token"] - hindi_stats["chars_per_token"]
            ),
        },
    }


def _extract_primary_tensor(output: Any) -> Optional[torch.Tensor]:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)):
        for item in output:
            if isinstance(item, torch.Tensor):
                return item
    if isinstance(output, Mapping):
        for key in ("last_hidden_state", "hidden_states", "logits"):
            val = output.get(key)
            if isinstance(val, torch.Tensor):
                return val
    return None


def _discover_embedding_module(model: nn.Module) -> tuple[Optional[str], Optional[nn.Embedding]]:
    preferred_names = ("text_emb", "embed_tokens", "tok_embeddings", "wte", "embeddings")
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Embedding):
            leaf = name.split(".")[-1]
            if leaf in preferred_names:
                return name, mod
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Embedding):
            return name, mod
    return None, None


def _discover_transformer_blocks(model: nn.Module) -> list[tuple[str, nn.Module]]:
    """Locate transformer block list on Chatterbox T3 or mock T3 modules."""
    preferred_containers = (
        "layers",
        "blocks",
        "h",
        "tfmr.layers",
        "transformer.layers",
        "model.layers",
    )
    for attr_path in preferred_containers:
        cur: Any = model
        found = True
        for part in attr_path.split("."):
            if hasattr(cur, part):
                cur = getattr(cur, part)
            else:
                found = False
                break
        if found and isinstance(cur, nn.ModuleList) and len(cur) > 0:
            return [(f"{attr_path}.{i}", blk) for i, blk in enumerate(cur)]

    # Fallback: pick the largest nn.ModuleList inside the model
    best_name = ""
    best_list: Optional[nn.ModuleList] = None
    for name, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) > 0:
            if best_list is None or len(mod) > len(best_list):
                best_name = name
                best_list = mod
    if best_list is not None:
        prefix = f"{best_name}." if best_name else ""
        return [(f"{prefix}{i}", blk) for i, blk in enumerate(best_list)]

    return []


def _find_subcomponent(block: nn.Module, candidates: Sequence[str]) -> tuple[Optional[str], Optional[nn.Module]]:
    for cand in candidates:
        if hasattr(block, cand):
            sub = getattr(block, cand)
            if isinstance(sub, nn.Module):
                return cand, sub
    for name, sub in block.named_children():
        low = name.lower()
        if any(cand in low for cand in candidates):
            return name, sub
    return None, None


def _pool_activation(tensor: torch.Tensor) -> torch.Tensor:
    """Pool activation to a 1-D float64 vector across batch & sequence dims."""
    t = tensor.detach().to(device="cpu", dtype=torch.float64)
    if t.ndim == 1:
        return t
    if t.ndim == 2:
        return t.mean(dim=0)
    # Reduce all leading dims (batch, seq, ...) to last feature dim
    reduce_dims = tuple(range(t.ndim - 1))
    return t.mean(dim=reduce_dims)


def _mean_token_l2(tensor: torch.Tensor) -> float:
    t = tensor.detach().to(device="cpu", dtype=torch.float64)
    if t.ndim == 1:
        return float(torch.linalg.vector_norm(t).item())
    norms = torch.linalg.vector_norm(t, dim=-1)
    return float(norms.mean().item())


def _cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    a_f = a.reshape(-1).to(torch.float64)
    b_f = b.reshape(-1).to(torch.float64)
    denom = float(torch.linalg.vector_norm(a_f).item() * torch.linalg.vector_norm(b_f).item())
    if denom <= 1e-12:
        return 0.0
    return float(torch.dot(a_f, b_f).item() / denom)


def _normalize_token_tensor(
    seq: Any,
    tokenizer: Optional[_SimpleHFBPETokenizer],
    device: torch.device,
) -> torch.Tensor:
    if isinstance(seq, torch.Tensor):
        t = seq.to(device=device, dtype=torch.long)
        return t.unsqueeze(0) if t.ndim == 1 else t
    if isinstance(seq, str):
        if tokenizer is None:
            raise ValueError(
                "String inputs in contrast_pairs require tokenizer_path to be provided."
            )
        _, ids = tokenizer.encode_text(seq)
        safe_ids = [max(i, 0) for i in ids] or [0]
        return torch.tensor([safe_ids], dtype=torch.long, device=device)
    if isinstance(seq, Sequence):
        return torch.tensor([list(seq)], dtype=torch.long, device=device)
    raise TypeError(f"Unsupported input sequence type: {type(seq).__name__}")


def _save_probe_cache(
    cache_tensors: dict[str, torch.Tensor],
    output_dir: Path,
    cache_format: str,
) -> Path:
    fmt = cache_format.lower().lstrip(".")
    if fmt == "npz":
        cache_path = output_dir / "t3_probe_cache.npz"
        np_dict = {
            k: v.detach().cpu().numpy() for k, v in cache_tensors.items()
        }
        np.savez_compressed(cache_path, **np_dict)
        return cache_path
    if fmt == "pt":
        cache_path = output_dir / "t3_probe_cache.pt"
        pt_dict = {k: v.detach().cpu() for k, v in cache_tensors.items()}
        torch.save(pt_dict, cache_path)
        return cache_path
    raise ValueError(f"Unsupported cache_format '{cache_format}'; expected 'npz' or 'pt'.")


@torch.inference_mode()
def inspect_t3(
    model: Optional[nn.Module] = None,
    tokenizer_path: Optional[str | Path] = None,
    hindi_words: Sequence[str] = DEFAULT_ROMANIZED_HINDI_WORDS,
    english_words: Sequence[str] = DEFAULT_ENGLISH_WORDS,
    contrast_pairs: Optional[Sequence[Mapping[str, Any]]] = None,
    output_dir: Optional[str | Path] = None,
    cache_format: str = "npz",
    forward_fn: Optional[Callable[[nn.Module, torch.Tensor], Any]] = None,
) -> dict[str, Any]:
    """Run read-only BPE + T3 forward-hook mechanistic probe.

    Args:
        model: Optional PyTorch ``T3`` module to probe under ``inference_mode()``.
        tokenizer_path: Optional path to ``tokenizer.json`` for BPE analysis and
            tokenizing string contrast pairs.
        hindi_words: Romanized Hindi words for BPE fragmentation analysis.
        english_words: English reference words for BPE comparison.
        contrast_pairs: Sequence of dicts ``{"id": str, "a": ..., "b": ...}``
            (also accepts ``a_ids``/``b_ids``) containing token-ID tensors/lists or strings.
        output_dir: Optional directory where ``t3_probe_summary.json`` and
            ``t3_probe_cache.{npz,pt}`` are saved.
        cache_format: ``"npz"`` (default) or ``"pt"``.
        forward_fn: Optional custom callable ``(model, input_ids) -> output``.

    Returns:
        Structured summary dictionary including BPE metrics, per-layer attention/FFN
        residual metrics, contrast-pair diffs, and bit-exact checksum verification.
    """
    if model is None and tokenizer_path is None:
        raise ValueError("Provide at least one of `model` or `tokenizer_path`.")

    summary: dict[str, Any] = {
        "probe": "t3",
        "read_only": True,
        "inference_mode": True,
    }

    tokenizer_obj: Optional[_SimpleHFBPETokenizer] = None
    if tokenizer_path is not None:
        bpe_report = analyze_tokenizer_bpe(
            tokenizer_path=tokenizer_path,
            hindi_words=hindi_words,
            english_words=english_words,
        )
        summary["bpe_analysis"] = bpe_report
        with Path(tokenizer_path).open("r", encoding="utf-8") as handle:
            tokenizer_obj = _SimpleHFBPETokenizer(json.load(handle))

    cache_tensors: dict[str, torch.Tensor] = {}

    if model is not None:
        was_training = model.training
        model.eval()

        checksum_before = compute_module_checksum(model)

        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")

        emb_name, emb_mod = _discover_embedding_module(model)
        if emb_mod is not None:
            cache_tensors["token_embedding_weight"] = (
                emb_mod.weight.detach().cpu().clone()
            )
            summary["embedding_layer"] = {
                "name": emb_name,
                "shape": list(emb_mod.weight.shape),
                "dtype": str(emb_mod.weight.dtype),
                "frobenius_norm": float(
                    torch.linalg.vector_norm(emb_mod.weight.detach().to(torch.float64)).item()
                ),
            }

        blocks = _discover_transformer_blocks(model)
        captured: dict[str, torch.Tensor] = {}
        hooks: list[Any] = []

        def _make_hook(key: str) -> Callable[[nn.Module, Any, Any], None]:
            def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
                tensor = _extract_primary_tensor(out)
                if tensor is not None:
                    captured[key] = tensor.detach().cpu().clone()

            return _hook

        block_meta: list[dict[str, Any]] = []
        try:
            if emb_mod is not None:
                hooks.append(emb_mod.register_forward_hook(_make_hook("embedding")))

            for idx, (blk_name, blk) in enumerate(blocks):
                attn_name, attn_mod = _find_subcomponent(blk, _ATTN_ATTR_CANDIDATES)
                ffn_name, ffn_mod = _find_subcomponent(blk, _FFN_ATTR_CANDIDATES)
                block_meta.append(
                    {
                        "layer_index": idx,
                        "block_name": blk_name,
                        "attn_submodule": attn_name,
                        "ffn_submodule": ffn_name,
                    }
                )
                hooks.append(blk.register_forward_hook(_make_hook(f"layer_{idx}.block")))
                if attn_mod is not None:
                    hooks.append(
                        attn_mod.register_forward_hook(_make_hook(f"layer_{idx}.attn"))
                    )
                if ffn_mod is not None:
                    hooks.append(
                        ffn_mod.register_forward_hook(_make_hook(f"layer_{idx}.ffn"))
                    )

            pairs = list(contrast_pairs) if contrast_pairs is not None else []
            if not pairs:
                # Default minimal synthetic contrast pair using valid vocab range
                vocab_lim = emb_mod.num_embeddings if emb_mod is not None else 32
                hi = max(min(vocab_lim - 1, 16), 2)
                pairs = [
                    {
                        "id": "default_contrast_0",
                        "a": [1, 2, min(3, hi), min(4, hi)],
                        "b": [1, min(5, hi), min(6, hi), min(4, hi)],
                    }
                ]

            def _run_one(token_ids: torch.Tensor) -> dict[str, torch.Tensor]:
                captured.clear()
                if forward_fn is not None:
                    _ = forward_fn(model, token_ids)
                else:
                    _ = model(token_ids)
                return dict(captured)

            # Accumulate per-layer statistics across all contrast pairs
            layer_accum: dict[int, dict[str, list[float]]] = {
                idx: {
                    "attn_l2": [],
                    "ffn_l2": [],
                    "block_l2": [],
                    "attn_ffn_cos": [],
                    "attn_diff_l2": [],
                    "ffn_diff_l2": [],
                    "block_diff_l2": [],
                    "attn_pair_cos": [],
                    "ffn_pair_cos": [],
                    "block_pair_cos": [],
                    "block_aligned_diff_l2": [],
                }
                for idx in range(len(blocks))
            }
            pair_reports: list[dict[str, Any]] = []

            for p_idx, pair in enumerate(pairs):
                pair_id = str(pair.get("id", f"pair_{p_idx}"))
                raw_a = pair["a_ids"] if "a_ids" in pair else pair["a"]
                raw_b = pair["b_ids"] if "b_ids" in pair else pair["b"]
                ids_a = _normalize_token_tensor(raw_a, tokenizer_obj, device)
                ids_b = _normalize_token_tensor(raw_b, tokenizer_obj, device)

                acts_a = _run_one(ids_a)
                acts_b = _run_one(ids_b)

                if "embedding" in acts_a:
                    cache_tensors[f"pair_{p_idx}_a_embedding"] = _pool_activation(
                        acts_a["embedding"]
                    ).to(torch.float32)
                if "embedding" in acts_b:
                    cache_tensors[f"pair_{p_idx}_b_embedding"] = _pool_activation(
                        acts_b["embedding"]
                    ).to(torch.float32)

                per_layer_pair: list[dict[str, Any]] = []
                for idx in range(len(blocks)):
                    acc = layer_accum[idx]
                    rec: dict[str, Any] = {"layer_index": idx}

                    for kind in ("attn", "ffn", "block"):
                        key = f"layer_{idx}.{kind}"
                        ta = acts_a.get(key)
                        tb = acts_b.get(key)
                        if ta is not None and tb is not None:
                            acc[f"{kind}_l2"].append(_mean_token_l2(ta))
                            acc[f"{kind}_l2"].append(_mean_token_l2(tb))
                            pa = _pool_activation(ta)
                            pb = _pool_activation(tb)
                            diff_l2 = float(torch.linalg.vector_norm(pa - pb).item())
                            pair_cos = _cosine_sim(pa, pb)
                            acc[f"{kind}_diff_l2"].append(diff_l2)
                            acc[f"{kind}_pair_cos"].append(pair_cos)
                            rec[f"{kind}_diff_l2"] = diff_l2
                            rec[f"{kind}_pair_cosine"] = pair_cos

                            if kind == "block" and ta.shape == tb.shape:
                                aligned = float(
                                    torch.linalg.vector_norm(
                                        (ta.to(torch.float64) - tb.to(torch.float64)),
                                        dim=-1,
                                    )
                                    .mean()
                                    .item()
                                )
                                acc["block_aligned_diff_l2"].append(aligned)
                                rec["block_aligned_diff_l2"] = aligned

                            cache_tensors[f"pair_{p_idx}_layer_{idx}_{kind}_diff"] = (
                                (pa - pb).to(torch.float32)
                            )

                    # Attention vs FFN cosine similarity on both sequences
                    for acts_side in (acts_a, acts_b):
                        t_attn = acts_side.get(f"layer_{idx}.attn")
                        t_ffn = acts_side.get(f"layer_{idx}.ffn")
                        if t_attn is not None and t_ffn is not None:
                            acc["attn_ffn_cos"].append(
                                _cosine_sim(
                                    _pool_activation(t_attn),
                                    _pool_activation(t_ffn),
                                )
                            )

                    per_layer_pair.append(rec)

                pair_reports.append(
                    {
                        "id": pair_id,
                        "len_a": int(ids_a.shape[-1]),
                        "len_b": int(ids_b.shape[-1]),
                        "layers": per_layer_pair,
                    }
                )

            def _mean_or_none(vals: list[float]) -> Optional[float]:
                return float(sum(vals) / len(vals)) if vals else None

            layer_summaries: list[dict[str, Any]] = []
            for meta in block_meta:
                idx = meta["layer_index"]
                acc = layer_accum[idx]
                layer_summaries.append(
                    {
                        **meta,
                        "attn_l2_norm": _mean_or_none(acc["attn_l2"]),
                        "ffn_l2_norm": _mean_or_none(acc["ffn_l2"]),
                        "block_l2_norm": _mean_or_none(acc["block_l2"]),
                        "attn_ffn_cosine": _mean_or_none(acc["attn_ffn_cos"]),
                        "contrast_attn_diff_l2": _mean_or_none(acc["attn_diff_l2"]),
                        "contrast_ffn_diff_l2": _mean_or_none(acc["ffn_diff_l2"]),
                        "contrast_block_diff_l2": _mean_or_none(acc["block_diff_l2"]),
                        "contrast_attn_cosine": _mean_or_none(acc["attn_pair_cos"]),
                        "contrast_ffn_cosine": _mean_or_none(acc["ffn_pair_cos"]),
                        "contrast_block_cosine": _mean_or_none(acc["block_pair_cos"]),
                        "contrast_block_aligned_diff_l2": _mean_or_none(
                            acc["block_aligned_diff_l2"]
                        ),
                    }
                )

            summary["num_blocks"] = len(blocks)
            summary["layers"] = layer_summaries
            summary["contrast_pairs"] = pair_reports
        finally:
            for handle in hooks:
                handle.remove()
            if was_training:
                model.train()

        checksum_after = compute_module_checksum(model)
        if checksum_before != checksum_after:
            raise RuntimeError(
                f"Read-only T3 probe detected weight mutation! "
                f"before={checksum_before}, after={checksum_after}"
            )
        summary["checksum_before"] = checksum_before
        summary["checksum_after"] = checksum_after
        summary["bit_exact_verified"] = True

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        if cache_tensors:
            cache_path = _save_probe_cache(cache_tensors, out_path, cache_format)
            summary["cache_path"] = str(cache_path)
        summary_path = out_path / "t3_probe_summary.json"
        with summary_path.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2, sort_keys=True)
        summary["summary_path"] = str(summary_path)

    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Read-only PyTorch forward-hook mechanistic probe for Chatterbox T3."
    )
    parser.add_argument(
        "--tokenizer-path",
        default=None,
        help="Path to monolingual EnTokenizer tokenizer.json.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        default=None,
        help="Optional Chatterbox checkpoint directory (loads T3 when chatterbox is installed).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory to write t3_probe_summary.json and activation cache.",
    )
    parser.add_argument(
        "--cache-format",
        choices=("npz", "pt"),
        default="npz",
        help="Activation cache format (default: npz).",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    t3_model: Optional[nn.Module] = None
    tokenizer_path = args.tokenizer_path

    if args.checkpoint_dir is not None:
        ckpt_dir = Path(args.checkpoint_dir)
        if tokenizer_path is None and (ckpt_dir / "tokenizer.json").is_file():
            tokenizer_path = str(ckpt_dir / "tokenizer.json")
        try:
            from chatterbox.tts import ChatterboxTTS  # type: ignore[import-not-found]

            device = "cuda" if torch.cuda.is_available() else "cpu"
            tts = ChatterboxTTS.from_local(str(ckpt_dir), device=device)
            t3_model = tts.t3
        except ImportError:
            if tokenizer_path is None:
                raise

    result = inspect_t3(
        model=t3_model,
        tokenizer_path=tokenizer_path,
        output_dir=args.output_dir,
        cache_format=args.cache_format,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
