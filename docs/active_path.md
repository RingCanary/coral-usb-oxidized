# Active Path

This page describes the current repo front door. Use `docs/index.md` for the broader map and `docs/archive_index.md` for older milestone notes.

## What Is Active

- pure-`rusb` runtime execution
- native Rust reverse-engineering and materialization helpers
- Frontier 00 historical capture normalization under `captures/` (no claim widening)
- bounded checked-in family assets only when unavoidable
- Pi replay helpers under `scripts/`

## What Is Not Active

- `libedgetpu`
- TensorFlow Lite delegate execution
- `edgetpu_compiler`
- old Python/Bazel artifact-creation flows

Those remain compatibility or archival surfaces.

## Current Status

For current control boundaries and completion results:

- `docs/phase7_full_control_boundary_2026-03-16.md`
- `docs/phase7_conv2d_k3_h12_corridor_completion_2026-03-16.md`
- `docs/phase4_conv2d_k3_completion_2026-03-16.md`
- `docs/phase6_conv2d_k3_h8_corridor_completion_2026-03-16.md`
- `docs/frontier00_trace_contract_stub_2026-03-16.md`
- `templates/phase4_conv2d_k3_sameprod_6512/family.json`
- `templates/phase6_conv2d_k3_h8_corridor_6496/family.json`
- `templates/phase7_conv2d_k3_h12_corridor_6512/family.json`
- `captures/frontier00_claim_map.tsv`
- `WORKLOG.md`

## Validation Entry Points

For a remote Pi, use the [SSH bridge](pi_bridge.md). It builds on the
workstation and runs the USB driver on the Pi. For a locally attached stick:

```bash
cargo check --lib
cargo run --example rusb_control_plane_probe -- --verbose-configs
cargo run --example rusb_serialized_exec_replay -- --help
```

For Frontier 00 capture corpus checks:

```bash
python3 captures/importers/validate_frontier00_contract.py
```

The [inventory and import scripts](../captures/README.md) require external
historical traces and regenerate data. They are not validation steps.

For offline instruction generation (no device or external model required):

```bash
cargo run --bin conv_k3_eo_emit -- --family-spec templates/phase4_conv2d_k3_sameprod_6512/family.json --channels 64 --target-height 64 --out-report /tmp/conv_k3_eo_emit.json

cargo run --bin conv_k3_eo_emit -- --family-spec templates/phase5_conv2d_k3_h8_band_6496/family.json --channels 64 --target-height 8 --target-width 140 --out-report /tmp/conv_k3_eo_emit_phase5.json

cargo run --bin conv_k3_eo_emit -- --family-spec templates/phase6_conv2d_k3_h8_corridor_6496/family.json --channels 64 --target-height 8 --target-width 192 --out-report /tmp/conv_k3_eo_emit_phase6.json

cargo run --bin conv_k3_eo_emit -- --family-spec templates/phase7_conv2d_k3_h12_corridor_6512/family.json --channels 64 --target-height 12 --target-width 192 --out-report /tmp/conv_k3_eo_emit_phase7.json
```

## Published Bounded Families

The families below describe historical validation. Only Phase 7 widths
128 (anchor), 176, 184 and 192 have Conv2D TFLite assets in this checkout.
The old `phase4_conv2d_k3_completion_demo.sh` harness builds on its target Pi
and assumes a separate lab environment.

Bounded Phase 4 completion is now achieved for:

- single-op Conv2D
- `kernel_size=3`
- `stride=1`
- `padding=same`
- `bias=off`
- same-product spatial moves
- pure-`rusb` replay on Pi
- no `edgetpu_compiler` in the active artifact-creation loop

Bounded Phase 6 completion is now also achieved for:

- single-op Conv2D
- `kernel_size=3`
- `stride=1`
- `padding=same`
- `bias=off`
- mixed-product `fixed_height=8` family
- frozen widths `72,76,80,...,192`
- symmetric `p32/p64/p128`
- pure-`rusb` replay on Pi
- no `edgetpu_compiler` in the active artifact-creation loop
- `lookup_rules <= 96` for every non-anchor target

Bounded Phase 7 completion is now also achieved for:

- single-op Conv2D
- `kernel_size=3`
- `stride=1`
- `padding=same`
- `bias=off`
- mixed-product `fixed_height=12` family
- frozen widths `64,72,80,...,192`
- symmetric `p32/p64/p128`
- pure-`rusb` replay on Pi
- no `edgetpu_compiler` in the active artifact-creation loop
- `lookup_rules <= 96` for every non-anchor target

## Immediate Frontier

The active frontier is now beyond the completed `H=8` and `H=12` corridors:

- extend Frontier 00 historical capture normalization without widening any claim
- measure end-to-end workload costs including transfers and model switching
- compress lookup residue further toward a more reusable law
- test whether the schema-v2 corridor model extends beyond `fixed_height=8` and `fixed_height=12`
- close the remaining Dense EO target-state gap for unseen target dimensions
- decide whether the project wants only strong host/runtime control or full firmware ownership

## Related Docs

- `docs/index.md`
- `docs/examples.md`
- `captures/README.md`
- [Workload fit](workload_fit.md)
- [Pi bridge](pi_bridge.md)
- `docs/legacy_compatibility.md`
- `docs/archive_index.md`
