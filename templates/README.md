# Bundled templates

## Dense

These EdgeTPU-compiled TFLite templates are bundled for zero-setup GEMM experiments:

- `dense_2048x2048_quant_edgetpu.tflite`
- `dense_2304x2304_quant_edgetpu.tflite`
- `dense_2688x2688_quant_edgetpu.tflite`

Generation provenance:

- Produced locally with `tools/dense_template_pipeline.sh`
- Fully INT8 single-layer Dense models
- Compiled by `edgetpu_compiler` and validated on Coral USB hardware

The [Pi bridge](../docs/pi_bridge.md) replays these directly with `rusb`.
With `legacy-runtime`, the Rust API in `src/gemm.rs` also exposes:

- `TEMPLATE_2048`
- `TEMPLATE_2304`
- `TEMPLATE_2688`

Use `DenseGemmTemplate::from_bundled_2048()` / `from_bundled_2304()` / `from_bundled_2688()` to instantiate directly.

## Conv2D

Phase 4–7 directories retain `family.json`, field rules and executable data
for offline instruction generation. Model paths in a family spec describe
the original lab layout. This checkout includes TFLite pairs only for
Phase 7 `12x128` (anchor) and `12x176/184/192`, for 32, 64 and 128 channels.
See the [published scope](../docs/active_path.md#published-bounded-families).
