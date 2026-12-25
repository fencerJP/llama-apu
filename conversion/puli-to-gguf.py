#!/usr/bin/env python3
"""Convert a packed Loyal Puli checkpoint (glimmer-ternary-v2) to GGUF.

Ternary matrices become PULI_T1 blocks with .ref and .d aux tensors.
4-bit matrices become Q4_1, 8-bit v_proj becomes Q8_0, the 3-bit embedding
is repacked losslessly to Q4_1 for now (TODO: PULI_E3).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

REPO = Path(__file__).resolve().parent.parent
if __package__ is None or __package__ == "":
    sys.path.insert(0, str(REPO / "gguf-py"))
import gguf

QK_PULI = 128
PULI_BLOCK_BYTES = 29
PULI_TRIT_BYTES = 26
HADAMARD_SIZE = 512
POW3 = np.array([1, 3, 9, 27, 81], dtype=np.uint16)

GGML_PULI_T1 = gguf.GGMLQuantizationType.PULI_T1
GGML_Q4_1 = gguf.GGMLQuantizationType.Q4_1
GGML_Q8_0 = gguf.GGMLQuantizationType.Q8_0


def to_numpy(t: torch.Tensor) -> np.ndarray:
    if t.dtype == torch.bfloat16:
        return t.float().numpy()
    return t.numpy()


def hadamard512() -> np.ndarray:
    """H[i][j] = (-1)^popcount(i & j) / sqrt(512)."""
    idx = np.arange(HADAMARD_SIZE)
    and_mat = idx[:, None] & idx[None, :]
    if hasattr(np, "bitwise_count"):
        pc = np.bitwise_count(and_mat.astype(np.uint16))
    else:
        pc = np.array([bin(int(v)).count("1") for v in and_mat.ravel()], dtype=np.uint8).reshape(and_mat.shape)
    return (np.where(pc & 1, -1.0, 1.0) / np.sqrt(HADAMARD_SIZE)).astype(np.float32)


def pack_puli_t1(q: np.ndarray, gains: np.ndarray, scale_codes: np.ndarray, rows: int, k: int) -> np.ndarray:
    """Repack the flat 5-trit stream into 128-weight blocks. Padding trits are 0."""
    nblk_row = k // QK_PULI
    nblocks = rows * nblk_row
    assert k % QK_PULI == 0
    assert q.size == (rows * k + 4) // 5, (q.size, rows, k)

    blocks = np.empty((nblocks, PULI_BLOCK_BYTES), dtype=np.uint8)

    chunk = 8192
    for b0 in range(0, nblocks, chunk):
        b1 = min(b0 + chunk, nblocks)
        start = b0 * QK_PULI
        stop = b1 * QK_PULI
        first = start // 5
        last = (stop - 1) // 5 + 1
        digits = (q[first:last].astype(np.uint16)[:, None] // POW3[None, :]) % 3
        flat = digits.reshape(-1)
        off = start % 5
        blk_digits = flat[off:off + (b1 - b0) * QK_PULI].reshape(-1, QK_PULI).astype(np.uint8)

        head = blk_digits[:, :125].reshape(-1, 25, 5)
        blocks[b0:b1, :25] = (head * POW3[None, None, :]).sum(-1).astype(np.uint8)
        blocks[b0:b1, 25] = blk_digits[:, 125] + 3 * blk_digits[:, 126] + 9 * blk_digits[:, 127]

    blocks[:, PULI_TRIT_BYTES:PULI_TRIT_BYTES + 2] = gains.reshape(-1, 2)
    blocks[:, PULI_TRIT_BYTES + 2] = scale_codes.reshape(-1)
    return blocks.reshape(rows, nblk_row * PULI_BLOCK_BYTES)


def unpack_nibbles(q: np.ndarray, rows: int, k: int) -> np.ndarray:
    assert q.shape == (rows, k // 2), (q.shape, rows, k)
    return np.stack((q & 15, q >> 4), axis=-1).reshape(rows, k).astype(np.uint8)


def unpack_3bit(q: np.ndarray, rows: int, k: int) -> np.ndarray:
    assert q.shape == (rows, k * 3 // 8), (q.shape, rows, k)
    a = q.reshape(rows, -1, 3).astype(np.uint32)
    y = a[:, :, 0] | (a[:, :, 1] << 8) | (a[:, :, 2] << 16)
    vals = np.stack([(y >> (3 * i)) & 7 for i in range(8)], axis=-1)
    return vals.reshape(rows, k).astype(np.uint8)


def pack_q4_1(vals: np.ndarray, d64: np.ndarray, m64: np.ndarray, rows: int, k: int) -> np.ndarray:
    nblk = k // 32
    v = vals.reshape(rows, nblk, 32)
    d = np.repeat(d64, 2, axis=1).astype(np.float16)
    m = np.repeat(m64, 2, axis=1).astype(np.float16)
    out = np.empty((rows, nblk, 20), dtype=np.uint8)
    out[:, :, 0:2] = d.view(np.uint8).reshape(rows, nblk, 2)
    out[:, :, 2:4] = m.view(np.uint8).reshape(rows, nblk, 2)
    out[:, :, 4:] = v[:, :, :16] | (v[:, :, 16:] << 4)
    return out.reshape(rows, nblk * 20)


def pack_q8_0(q: np.ndarray, d64: np.ndarray, rows: int, k: int) -> np.ndarray:
    nblk = k // 32
    qs = q.astype(np.int8).reshape(rows, nblk, 32)
    d = np.repeat(d64, 2, axis=1).astype(np.float16)
    out = np.empty((rows, nblk, 34), dtype=np.uint8)
    out[:, :, 0:2] = d.view(np.uint8).reshape(rows, nblk, 2)
    out[:, :, 2:] = qs.view(np.uint8)
    return out.reshape(rows, nblk * 34)


def unpermute_index(rows: int, n_heads: int) -> np.ndarray:
    """Invert transformers' _permute_for_rope on the output dim (rows)."""
    half = rows // n_heads // 2
    perm = np.empty(rows, dtype=np.int64)
    for h in range(n_heads):
        for j in range(half):
            for p in range(2):
                perm[(h * half + j) * 2 + p] = (h * 2 + p) * half + j
    return perm


class Converter:
    def __init__(self, args: argparse.Namespace):
        self.src = args.src
        self.writer = gguf.GGUFWriter(args.output, "muse-glimmer", use_temp_file=True)
        self.tensor_filter = args.tensor
        self.limit = args.limit
        self.n_written = 0
        self.cfg = json.loads((self.src / "config.json").read_text())
        self.tcfg = self.cfg["text_config"]
        self.name_map = gguf.TensorNameMap(gguf.MODEL_ARCH.MUSE_GLIMMER, self.tcfg["num_hidden_layers"])

    def wanted(self, name: str) -> bool:
        return self.tensor_filter is None or self.tensor_filter in name

    def gguf_name(self, hf_name: str) -> str:
        key = hf_name.replace("model.language_model.", "model.")
        name = self.name_map.get_name(key, try_suffixes=(".weight",))
        if name is None:
            raise KeyError(f"no GGUF tensor name for {hf_name}")
        return name

    def add_ternary(self, name: str, q: np.ndarray, g: np.ndarray, r: np.ndarray,
                    s: np.ndarray, d: np.ndarray, perm: np.ndarray | None = None) -> None:
        rows, nblk = s.shape
        k = nblk * QK_PULI
        blocks = pack_puli_t1(q, g, s, rows, k)
        if perm is not None:
            blocks = blocks.reshape(rows, -1)[perm]
            r = r.reshape(rows)[perm].reshape(rows, 1)
        print(f"{name}: puli_t1 [{k}, {rows}]", flush=True)
        self.writer.add_tensor(name, blocks, raw_dtype=GGML_PULI_T1)
        self.writer.add_tensor(name + ".ref", r.reshape(rows).astype(np.float16))
        self.writer.add_tensor(name + ".d", d.astype(np.float16))
        self.n_written += 1

    def add_q4(self, name: str, q: np.ndarray, s: np.ndarray, d: np.ndarray,
               perm: np.ndarray | None = None) -> None:
        rows, ngrp = s.shape
        k = ngrp * 64
        vals = unpack_nibbles(q, rows, k)
        blocks = pack_q4_1(vals, s, -7.5 * s.astype(np.float32), rows, k)
        if perm is not None:
            blocks = blocks.reshape(rows, -1)[perm]
        print(f"{name}: q4_1 [{k}, {rows}]", flush=True)
        self.writer.add_tensor(name, blocks, raw_dtype=GGML_Q4_1)
        self.writer.add_tensor(name + ".d", d.astype(np.float16))
        self.n_written += 1

    def add_q8(self, name: str, q: np.ndarray, s: np.ndarray, d: np.ndarray) -> None:
        rows, ngrp = s.shape
        k = ngrp * 64
        blocks = pack_q8_0(q, s, rows, k)
        print(f"{name}: q8_0 [{k}, {rows}]", flush=True)
        self.writer.add_tensor(name, blocks, raw_dtype=GGML_Q8_0)
        self.writer.add_tensor(name + ".d", d.astype(np.float16))
        self.n_written += 1

    def add_embed_q4(self, name: str, q: np.ndarray, s: np.ndarray, d: np.ndarray) -> None:
        # TODO: keep the 3-bit codes in a dedicated PULI_E3 type instead of expanding to Q4_1
        rows, ngrp = s.shape
        k = ngrp * 64
        vals = 2 * unpack_3bit(q, rows, k) + 1
        blocks = pack_q4_1(vals, s / 2, -4.0 * s.astype(np.float32), rows, k)
        print(f"{name}: q4_1 (3-bit repack) [{k}, {rows}]", flush=True)
        self.writer.add_tensor(name, blocks, raw_dtype=GGML_Q4_1)
        self.writer.add_tensor(name + ".d", d.astype(np.float16))
        self.n_written += 1

    def add_plain(self, name: str, t: np.ndarray) -> None:
        print(f"{name}: f32 [{t.size}]", flush=True)
        self.writer.add_tensor(name, t.astype(np.float32))
        self.n_written += 1

    def convert_layer(self, i: int, f, scales) -> None:
        layer_keys = set(f.keys())
        scales_keys = set(scales.keys())

        bases: list[str] = []
        for key in sorted(layer_keys):
            suffix = key.rsplit(".", 1)[-1]
            base = key[:-2] if suffix in ("q", "s", "g", "r", "d") else key
            if base not in bases:
                bases.append(base)
        prefix = f"{i}."
        for key in sorted(scales_keys):
            if not key.startswith(prefix):
                continue
            sub = key[len(prefix):]
            suffix = sub.rsplit(".", 1)[-1]
            base = sub[:-2] if suffix in ("q", "s", "g", "r", "d") else sub
            if base not in bases:
                bases.append(base)

        for base in bases:
            hf_name = f"model.language_model.layers.{i}.{base}"
            name = self.gguf_name(hf_name)
            if not self.wanted(name):
                continue
            if base + ".q" in layer_keys:
                q = to_numpy(f.get_tensor(base + ".q"))
                s = to_numpy(scales.get_tensor(prefix + base + ".s"))
                d = to_numpy(scales.get_tensor(prefix + base + ".d"))
                perm = None
                if base == "self_attn.q_proj.weight":
                    perm = unpermute_index(s.shape[0], self.tcfg["num_attention_heads"])
                elif base == "self_attn.k_proj.weight":
                    perm = unpermute_index(s.shape[0], self.tcfg["num_key_value_heads"])
                if base + ".g" in layer_keys:
                    g = to_numpy(f.get_tensor(base + ".g"))
                    r = to_numpy(f.get_tensor(base + ".r"))
                    self.add_ternary(name, q, g, r, s, d, perm)
                elif q.dtype == np.int8:
                    self.add_q8(name, q, s, d)
                else:
                    self.add_q4(name, q, s, d, perm)
            else:
                key = prefix + base
                t = scales.get_tensor(key) if key in scales_keys else f.get_tensor(base)
                t = to_numpy(t) + self.norm_shift(hf_name)
                self.add_plain(name, t)

    def norm_shift(self, hf_name: str) -> float:
        # HF RMSNorm is x * (1 + w); the final norm keeps the raw weight.
        return 1.0 if hf_name.endswith("layernorm.weight") else 0.0

    def add_qk_norms(self, i: int) -> None:
        # Muse Glimmer applies scaleless RMSNorm then qk_scale_factor; the converter
        # folds that into the norm weights.
        head_dim = self.tcfg["head_dim"]
        name = f"blk.{i}.attn_q_norm.weight"
        if self.wanted(name):
            print(f"{name}: f32 [{head_dim}]", flush=True)
            self.writer.add_tensor(name, np.full(head_dim, self.tcfg["qk_scale_factor"], dtype=np.float32))
        name = f"blk.{i}.attn_k_norm.weight"
        if self.wanted(name):
            print(f"{name}: f32 [{head_dim}]", flush=True)
            self.writer.add_tensor(name, np.ones(head_dim, dtype=np.float32))

    def puli_format(self) -> str:
        pack_path = self.src / "pack.json"
        if pack_path.exists():
            try:
                fmt = json.loads(pack_path.read_text(encoding="utf-8")).get("format")
            except (OSError, ValueError):
                fmt = None
            if fmt:
                return str(fmt)
        return "glimmer-ternary-v2"

    def write_meta(self) -> None:
        c = self.tcfg
        fmt = self.puli_format()
        self.writer.add_name("Puli 1.5 30B" if fmt.endswith("-v1") else "Puli 30B")
        self.writer.add_block_count(c["num_hidden_layers"])
        # Upstream config advertises 1048576; the model card documents a 131K context.
        self.writer.add_context_length(min(c["max_position_embeddings"], 131072))
        self.writer.add_embedding_length(c["hidden_size"])
        self.writer.add_feed_forward_length(c["intermediate_size"])
        self.writer.add_head_count(c["num_attention_heads"])
        self.writer.add_head_count_kv(c["num_key_value_heads"])
        self.writer.add_key_length(c["head_dim"])
        self.writer.add_value_length(c["head_dim"])
        self.writer.add_layer_norm_rms_eps(c["rms_norm_eps"])
        self.writer.add_rope_freq_base(c["rope_parameters"]["rope_theta"])
        self.writer.add_sliding_window(c["sliding_window"])
        self.writer.add_sliding_window_pattern([t == "sliding_attention" for t in c["layer_types"]])
        self.writer.add_final_logit_softcapping(c["final_logit_softcapping"])
        self.writer.add_logit_scale(c["output_multiplier"])
        self.writer.add_vocab_size(c["vocab_size"])
        self.writer.add_string("puli.format", fmt)
        self.writer.add_uint32("puli.block", QK_PULI)
        self.writer.add_uint32("puli.hadamard", HADAMARD_SIZE)

    def write_vocab(self) -> None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(self.src, local_files_only=True)
        vocab_size = self.tcfg["vocab_size"]
        reverse_vocab = {id_: tok for tok, id_ in tokenizer.vocab.items()}
        added_vocab = tokenizer.get_added_vocab()
        added_tokens_decoder = tokenizer.added_tokens_decoder

        tokens: list[str] = []
        toktypes: list[int] = []
        for i in range(vocab_size):
            if i not in reverse_vocab:
                tokens.append(f"[PAD{i}]")
                toktypes.append(gguf.TokenType.UNUSED)
            else:
                token = reverse_vocab[i]
                if token in added_vocab:
                    if added_tokens_decoder[i].special or token.startswith("<|"):
                        toktypes.append(gguf.TokenType.CONTROL)
                    else:
                        toktypes.append(gguf.TokenType.USER_DEFINED)
                else:
                    toktypes.append(gguf.TokenType.NORMAL)
                tokens.append(token)

        self.writer.add_tokenizer_model("gpt2")
        self.writer.add_tokenizer_pre(self.vocab_pre(tokenizer))
        self.writer.add_token_list(tokens)
        self.writer.add_token_types(toktypes)

        special_vocab = gguf.SpecialVocab(self.src, load_merges=True)
        special_vocab.add_to_gguf(self.writer)

        eot_id = tokenizer.convert_tokens_to_ids("<|eot|>")
        if isinstance(eot_id, int) and eot_id >= 0:
            self.writer.add_eot_token_id(eot_id)

    def vocab_pre(self, tokenizer) -> str:
        sys.path.insert(0, str(REPO))
        from conversion.base import TextModel

        class _Dir:
            dir_model = self.src

        return TextModel.get_vocab_base_pre(_Dir(), tokenizer)

    def convert(self) -> None:
        self.write_meta()
        self.write_vocab()

        h = hadamard512()
        if self.wanted("puli.hadamard"):
            print(f"puli.hadamard: f16 [{HADAMARD_SIZE}, {HADAMARD_SIZE}]", flush=True)
            self.writer.add_tensor("puli.hadamard", h.astype(np.float16))

        n_layers = self.tcfg["num_hidden_layers"]
        if self.limit is not None:
            n_layers = min(n_layers, self.limit)

        with safe_open(self.src / "scales.st", framework="pt") as scales:
            with safe_open(self.src / "embedding.st", framework="pt") as f:
                hf_name = "model.language_model.embed_tokens.weight"
                name = self.gguf_name(hf_name)
                if self.wanted(name):
                    self.add_embed_q4(name, to_numpy(f.get_tensor(hf_name + ".q")),
                                      to_numpy(f.get_tensor(hf_name + ".s")),
                                      to_numpy(f.get_tensor(hf_name + ".d")))

            for i in range(n_layers):
                with safe_open(self.src / f"layer-{i:02}.st", framework="pt") as f:
                    self.convert_layer(i, f, scales)
                self.add_qk_norms(i)

            with safe_open(self.src / "head.st", framework="pt") as f:
                hf_name = "lm_head.weight"
                name = self.gguf_name(hf_name)
                if self.wanted(name):
                    self.add_q4(name, to_numpy(f.get_tensor(hf_name + ".q")),
                                to_numpy(f.get_tensor(hf_name + ".s")),
                                to_numpy(f.get_tensor(hf_name + ".d")))
                hf_name = "model.language_model.norm.weight"
                name = self.gguf_name(hf_name)
                if self.wanted(name):
                    self.add_plain(name, to_numpy(f.get_tensor(hf_name)))

        self.writer.write_header_to_file()
        self.writer.write_kv_data_to_file()
        self.writer.write_tensors_to_file()
        self.writer.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("src", type=Path, help="packed Puli directory")
    ap.add_argument("output", type=Path, help="output GGUF file")
    ap.add_argument("--limit", type=int, default=None, help="convert only the first N layer files")
    ap.add_argument("--tensor", default=None, help="convert only tensors whose full name contains this string")
    args = ap.parse_args()
    Converter(args).convert()


if __name__ == "__main__":
    main()
