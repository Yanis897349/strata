# Strata

Strata is an offline chest X-ray research viewer built with Rust and
[GPUI](https://gpui.rs/). Open one uncompressed grayscale CR or presentation
DX DICOM image, or a grayscale PNG or JPEG. Adjust window and level, invert,
pan and zoom without editing the file.

An optional [local quality model](docs/models.md) checks inspiration and
rotation on upright adult PA chest radiographs in 8-bit grayscale PNG format.
We trained both estimators from scratch and run them on the CPU.

**Research only.** These checks can miss problems. Strata makes no diagnosis,
overall acceptability decision or recommendation to repeat an exposure.

## Run locally

Install [rustup](https://rustup.rs/) and the [platform prerequisites](CONTRIBUTING.md).
From the repository root, run

```sh
rustup toolchain install --no-self-update
cargo run --locked
```

The first build downloads dependencies. The viewer works offline without
an account, dataset or model. The app never downloads weights.

Choose **Test pattern** to try the viewer on a generated 12-bit image. Drag
right to widen the window, scroll to zoom and press `R` to reset. Press
`?` for shortcuts or see the [viewer guide](docs/viewer.md) for controls,
supported files and limits.

For the optional checks, [install the reviewed export](docs/models.md#install-locally),
open a supported image and press `Q`. Confirm the view before running the
[quality checks](docs/viewer.md#image-quality). The [model card](docs/quality-v1.md)
reports the internal test results and limitations.

Run `cargo verify` before sending changes. See [Contributing](CONTRIBUTING.md)
for focused checks, [Architecture](docs/architecture.md) for the offline
boundary and [Model development](docs/models.md) for data and evaluation rules.
