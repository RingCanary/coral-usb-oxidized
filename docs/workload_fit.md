# What to run on a Coral USB Accelerator

**Best fit here: classify frames in batches or test a quantized linear layer.**
The Edge TPU executes compatible neural network instructions. It has no
Blender render backend, programmable graphics pipeline or video codec.

| Goal | Practical use |
| --- | --- |
| Blender | Render with Cycles or Eevee on the CPU/GPU. The Coral can tag rendered frames for review; it cannot trace rays, rasterize geometry or run Blender shaders. |
| Video & Audio | Decode, STFT/DSP, and FFmpeg rendering stay on the workstation. The persistent Pi 5 `coral_worker` runs MobileNet embeddings (scene cuts), MobileNet tagging, `voice_commands` audio spectrograms, and custom 2688² quantized acoustic filterbanks in one session (`scripts/coral_media_engine.py`). |
| LLM experiments | Try `coral_worker`'s reset-free custom weight reload (`dense_2688`, ~51 ms load, 0.275 ms/row) with batched rows sharing weights. Keep attention, KV cache, normalization and sampling on the host. A GGUF model cannot run directly on the stick. |

## Measured on a Pi 5 over SSH/Tailnet, 2026-12-12

The workstation cross-compiled static ARM64 `rusb` binaries (`coral_worker` +
replay tools; zero compilation on Pi 5).

### Persistent `coral_worker` (4 models, 223 invokes, 3 reset-free switches, 0 recoveries)

| Model / Pass | Load / Select | Steady-state TPU | Throughput | Verification |
| --- | ---: | ---: | ---: | --- |
| `mobilenet_v1_224_embed` (1024-D) | 10.74 ms | 3.55 ms/frame | ~281 FPS | 4/4 exact scene cuts (`0.000 s` err) |
| `mobilenet_v1_224` (1001 classes) | 13.85 ms | 4.14 ms/frame | ~241 FPS | 100% top-1 parity on golden scenes |
| `dense_2688` custom audio filterbank | 51.44 ms | 0.275 ms/row | ~3,636 rows/s (~26.3 GMAC/s) | **0 / 10,752** byte mismatches vs CPU int32 |
| `voice_commands` v0.8 (`198×32` log-mel) | 1.69 ms | 0.984 ms/window | ~1,016 win/s | 152→149 wire trim, 99.6% negative on tones |

- **Tailnet TCP daemon (`100.81.81.15:8787`)**: resident model survives client
  disconnect/reconnect; 16 `dense_2688` rows completed in **4.52 ms TPU / 13.86 ms total wall time** over Tailscale.
- **End-to-end Media Studio (`scripts/test_coral_media_e2e.py`)**: 15.00 s 5-scene
  fixture with 1.0 s silence and 120 BPM pulses -> detected exact cuts `[3, 6, 9, 12] s`,
  silence `[7.5, 8.5] s`, `120.0 BPM`, rendered `13.80 s` (`av_drift = 0.000 s`) with
  two-pass EBU R128 `loudnorm`, HUD, EDL, and `storyboard.png` in **10.8 s total wall time**
  (only **286 ms** total Coral TPU time across all 4 passes).

### Full 18-Layer Tiny LLM on Pure-`rusb` (`unsloth/gemma-3-270m-it`, Pi 5 Coral)

- **Setup:** All 18 layers (90 linear projections: fused `[Q;K;V]`, `O`, `gate`, `up`, `down`) zero-padded into Coral's bundled `dense_2048` template (`0 / 16,384` mismatches vs `rint(acc / 127)`). Zero `edgetpu_compiler`, zero `libedgetpu`, zero tiling; RMSNorm, QK-norm, RoPE, GQA attention, KV cache, GeGLU, and 262k LM head run on the host (`scripts/coral_gemma3_270m.py`).
- **Stability breakthrough:** Draining the 16-byte `PARAMETER_CACHING` completion event on `EP 0x82` in `CoralEngine::preload_on_driver` eliminated the 6-deep event-FIFO deadlock. Verified across **1,169 consecutive 4.19 MB model switches** and **21,510 invocations** in one session with **`0` recoveries and `0` USB resets** (`16.65 ms/switch` over Tailscale SSH).
- **Parity (`"What is the capital of France? Answer in one short sentence."`, `qmax_x=64`):**
  - CPU fp32 output: `"Paris\n"`
  - Pi 5 Coral output (18/18 layers): `"The capital of France is Paris.\n\n"` (exact bit-for-bit match to local integer sim; logit correlation `0.778`, `coral_top1_in_cpu_top5=True`, saturation `0.047%`)
  - Hybrid 1/18 Coral layer: `"Paris\n"` (`top1_match=True`, logit correlation `0.995`)
- **Throughput (all 18 layers cached in Pi 5 RAM, over Tailscale SSH):**
  - Steady-state TPU compute: **`0.280 ms/row`**
  - Warm decode (`seq_len=1`): **`1,579 ms/token`** (~1.49 s spent streaming 90 × 4.19 MB matrices from Pi 5 RAM over USB 3)
  - Warm prefill scaling: `seq_len=1` → `0.64 tok/s`, `seq_len=16` → `7.08 tok/s`, `seq_len=64` → `14.66 tok/s`, **`seq_len=128` → `18.07 tok/s`**

### Decision & Reranker Models on Pure-`rusb` Pi 5 Coral (Zero `edgetpu_compiler`, `0` Recoveries)

| Model | Size / Layers | Coral Matrices | CPU vs Coral Parity | Warm Wall Time (Tailscale SSH) | Steady-State TPU |
| --- | --- | ---: | --- | ---: | ---: |
| **`cross-encoder/ms-marco-MiniLM-L-6-v2`** | 88 MB, 6L BERT (`d=384, mlp=1536`) | 24 × `dense_2048` (zero tiling) | **NDCG@3 `1.000/1.000/0.972` (exact match)**, Top-1 **3/3**, **Pearson `0.99948`**, **Spearman `1.00000`**, sat `0.031%` | 11.01 s / 12 pairs (**917.7 ms/pair**, 643 tok) | `0.28 ms/row` |
| **`LiquidAI/LFM2.5-ColBERT-350M`** | 679 MB, 16L hybrid (10 conv + 6 attn) | 138 × `dense_2048`/`2304` (exact 2-tile `4608` MLP) | **NDCG@3 `0.9823`** vs CPU `1.0000`, Top-1 **3/3**, **Pearson `0.9871`**, **Spearman `0.9650`**, **token cos `0.996112`**, sat `0.038%` | 49.74 s / 15 texts (**16.6 s/query**, 462 tok) | `0.279 ms/row` |
| **`unsloth/gemma-3-270m-it` (zero-shot)** | 545 MB, 18L (`d=640, mlp=2048`) | 90 × `dense_2048` (zero tiling) | Mean logit corr `0.7109`, agreement `69.2%`, prob MAE `0.191`, sat `0.045%` *(note: 270M zero-shot is weak even on CPU fp32: 50% pred / 25% choice)* | **4.03 s/decision** (13 tasks, 62,910 rows) | `0.280 ms/row` |

**Takeaway:** Dedicated small decision encoders (`ms-marco-MiniLM-L-6-v2`, `LFM2.5-ColBERT-350M`) preserve near-exact fp32 ranking quality on Coral's fixed `/127` int8 hardware (`0.987–0.9995` Pearson, `0.996` token cosine, `0` recoveries across >200k total rows), while zero-shot 270M generative prompting is bottlenecked by model capability even on fp32 CPU. For remote SSH batches, transport of padded 2048/2304-byte rows dominates wall time over TPU compute (`0.28 ms/row`).

### One-shot bridge baseline (for comparison)

- **Dense replay:** 10/10 [reference hashes](dense_gemm_replay_benchmark_2026-03-06.md)
  matched for each of 2048², 2304² and 2688². Mean run times were 0.315,
  0.313 and 0.443 ms respectively. These bundled identity-like weights
  check transport and repeatability.
- **Custom weights:** a 2688² cyclic shift matched all 21,504 output bytes
  across eight inputs. A seeded random projection matched all 43,008 bytes
  of the workstation's int32 reference after requantization (16 rows,
  0.317 ms/row). This tests one shape and scale, not a language model.
- **Video:** a four-frame lossless clip made from Coral's
  [test images](https://github.com/google-coral/test_data/tree/104342d2d3480b3e66203073dac24f4e2dbb4c41)
  (`parrot.jpg`, `cat_720p.jpg`, `hot_dog.jpg`, `parrot.jpg`) produced
  macaw, Egyptian cat, hot dog, macaw. Top-1 matched the uncompiled
  `mobilenet_v1_1.0_224_quant.tflite` on CPU for all four frames. Six of
  4,004 score bytes differed, by at most four. Mean invocation: 4.762 ms;
  one complete four-frame job including FFmpeg and SSH: 3.44 s.

The current bridge resets a warm device and loads weights once per job.
Sending a separate job for every frame or token would spend most time in
setup. **Next experiment:** compare batches of 1, 8, 32 and 128 rows,
recording wall time and numerical error. For interactive video, measure a
persistent worker with a resident model before investing in more kernels.

## Earlier results and limits

The [Pi CPU comparison](dense_replay_vs_pi_cpu_2026-03-07.md) measured
2.9–3.9× faster **resident** int8 matrix-vector replay than that Pi CPU
benchmark. It does not predict end-to-end LLM speed. The earlier
[Function Gemma 270M experiment](function_gemma_decode_loop.md) reported
about 84 s setup and 995 ms/token at 18 layers with `coral-preload`.
That used `legacy-runtime`, external weights and additional compiled
templates. The [native Conv2D families](active_path.md) describe which
single operations can be materialized here, separate from replaying a
precompiled network such as MobileNet.
