# PULI_T1: Puli ternary support in this llama.cpp fork

This fork adds runtime support for **Loyal Puli 30B**, a ternary checkpoint of
Muse Glimmer 30B packed in the `glimmer-ternary-v2` format.

- Base commit: `ce8caa6e60a03093351d6016a818720e0d46f0fb` (upstream `master`).
- Branch: `puli-ternary`.
- This is not upstream code. Stock llama.cpp cannot load the Puli GGUF.

## What the fork adds

- **`GGML_TYPE_PULI_T1` (enum value `109` in `llama-apu`, `43` in upstream fork)**, a 128-weight ternary block type:
  - `ggml/include/ggml.h`, `ggml-common.h`: block struct and type id.
  - `ggml-quants.c/h`: CPU dequantization (`dequantize_row_puli_t1`).
  - `ggml-cpu/quants.c/h`: CPU reference `vec_dot_puli_t1_q8_0` (Q8_0 activations).
- **CUDA backend** (`ggml/src/ggml-cuda/puli_t1.cuh` and hooks):
  - lossless SoA repack at load time (same 29 B per block, `set_tensor`/`get_tensor`),
  - custom GEMV kernel (`dp4a`, split-K with atomics where it wins),
  - Q8_0-expansion + existing Q8_0 MMQ for prefill,
  - FWHT-512 kernel for the Hadamard transform, with the per-channel sign fused,
  - per-row reference scale fused into the GEMV epilogue.
- **Muse Glimmer graph integration** (`src/models/muse-glimmer.cpp`): loads the
  `.ref` / `.d` aux tensors and `puli.hadamard`, applies `z = H512 @ (d * x)`,
  `y = W @ z`, `y = ref * y` around each ternary matrix, and `H` then `d` for the
  embedding lookup.
- **Converter**: `conversion/puli-to-gguf.py` plus the `PULI_T1` entry in
  `gguf-py/gguf/constants.py`.
- **Logits dump example**: `examples/puli-logits` (used to compare against the
  Python reference runner).
- **Tests**: `tests/test-backend-ops.cpp` covers `MUL_MAT(PULI_T1)` with odd shapes.

## The GGUF format

One `PULI_T1` block is 29 bytes for 128 weights (1.8125 bits per weight):

| Field | Bytes | Meaning |
|---|---:|---|
| `qs` | 26 | 130 base-3 trits, 5 per byte; the last 2 trits are padding (0) |
| `g` | 2 | eight 2-bit gain indices, LUT `{0.62, 0.86, 1.12, 1.48}` |
| `s` | 1 | uint8 log scale, factor `2^((s - 128) / 24)` |

A ternary weight dequantizes to
`w[row, col] = trit * gain * 2^((s - 128)/24) * ref[row]`.

Each ternary matrix has two aux tensors in the GGUF:
- `<name>.ref`: F16, shape `(rows,)`, a per-output-row scale,
- `<name>.d`: F16, shape `(K,)`, a per-input-channel sign.

`puli.hadamard` is a constant F16 512x512 normalized Hadamard matrix. The
runtime computes `z = H512 @ (d * x)` before the matmul and `y = ref * y`
after it. K must be a multiple of 512 (6656, 19968 and 4096 here).

Non-ternary tensors use existing types: k_proj and 4-bit v_proj `Q4_1`,
8-bit v_proj `Q8_0`, the head `Q4_1`, and the 3-bit embedding repacked to `Q4_1`.

## Build

Linux/macOS is untested for this fork. The build used for the measurements:

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build --config Release --target llama-cli llama-bench llama-server
```

- CUDA 13.3, RTX 5050 Laptop (sm_120a: CMake maps `120` to `120a`).
- Add `-DLLAMA_BUILD_UI=OFF` if the embedded Web UI assets are not available.
- CPU-only build: `-DGGML_CUDA=OFF` (the PULI_T1 CPU reference kernels run there).

## Convert

```powershell
python conversion/puli-to-gguf.py <packed Puli directory> <output.gguf>
```

Optional filters: `--limit N` (first N layer files), `--tensor SUBSTR`.

## Run

```powershell
llama-cli -m Loyal-Puli-30B-PULI_T1.gguf -ngl 99 -c 512 --temp 0 -n 16 -st -p "Answer in one sentence. Why does ice float?"

llama-server -m Loyal-Puli-30B-PULI_T1.gguf -ngl 99 -c 50000 -fa on -ctk q8_0 -ctv q8_0
```

## Measured performance (RTX 5050 Laptop, 8 GB)

| Metric | Value |
|---|---|
| generation `tg64` | ~23.5 t/s (`tg256` ~22.8) |
| prefill `pp128` | ~280-300 t/s (`pp512` ~406) |
| VRAM at `-c 50000`, KV `q8_0`, FA on | ~7.0 GB peak (7052 MiB with `llama-cli`; 6956 MiB in the server run), ~955 MiB free |
| KV `q4_0` instead of `q8_0` | -184 MiB, +1.7% perplexity |

The laptop GPU throttles (SM clock ~1.3-1.7 GHz under load), so generation
numbers vary by 10-20% between runs.

## Validation

- The 16-token chat output matches the Python reference runner exactly
  (`Answer in one sentence. Why does ice float?\n\nAnswer in one`).
- Full-vocabulary logits against the reference: cosine 0.999928 for an
  11-token prompt and 0.999962 for a 3649-token prompt (past the 2048 sliding
  window); argmax and top-5 are identical. Prefill sizes 1, 2, 17, 512 and 513
  tokens all match argmax.
- `test-backend-ops -o MUL_MAT_PULI_T1`: 27/27 shapes pass (CUDA vs CPU).

## Caveats

- Stock llama.cpp cannot load the GGUF: it needs `GGML_TYPE_PULI_T1` and the
  `puli.hadamard` tensor handling from this fork.
- `GGML_TYPE_PULI_T1 = 43` is assigned after the current upstream types and can
  collide with a future upstream enum value.
- Split-K uses `atomicAdd`, so the last bits of the result are not deterministic
  for the shapes that use it (K = 19968, and K = 6656/4096 with M below the
  split-K-1 thresholds).
- KV cache `q4_0` is an option, not the default: it saves 184 MiB at 50k
  context and costs about 1.7% perplexity on a small text.

## License

The fork keeps llama.cpp's MIT license. The Puli model weights are distributed
under the No Anthropic License v1.0 (NAL) by Loyal; see the model card.
