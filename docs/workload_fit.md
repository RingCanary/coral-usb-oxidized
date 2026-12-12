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
