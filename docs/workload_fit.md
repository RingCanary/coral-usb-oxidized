# What to run on a Coral USB Accelerator

**Best fit here: classify frames in batches or test a quantized linear layer.**
The Edge TPU executes compatible neural network instructions. It has no
Blender render backend, programmable graphics pipeline or video codec.

| Goal | Practical use |
| --- | --- |
| Blender | Render with Cycles or Eevee on the CPU/GPU. The Coral can tag rendered frames for review; it cannot trace rays, rasterize geometry or run Blender shaders. |
| Video | Decode and resize on the workstation. Use [MobileNet on the Pi](pi_bridge.md#classify-video-samples) to label samples. Classification gives one scene label per frame, not bounding boxes or motion tracking. Encode with FFmpeg on the host. |
| LLM experiments | Try the [custom projection](pi_bridge.md#check-a-custom-linear-projection) with many rows sharing weights. Keep attention, KV cache, normalization and sampling on the host. A GGUF model cannot run directly on the stick. |

## Measured on a Pi 5 over SSH, 2026-12-12

The workstation cross-compiled the Rust `rusb` binaries. The Pi ran them
against one USB 3 Coral. **Run time** below includes the Pi-side invocation
and USB transfers, excluding container startup, reset, preload and SSH.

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
