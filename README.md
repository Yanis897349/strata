# Strata

Strata is an offline chest X-ray research viewer built with Rust and
[GPUI](https://gpui.rs/). Open one uncompressed grayscale CR or presentation
DX DICOM image, or a grayscale PNG or JPEG. Adjust window and level, invert,
pan and zoom without editing the file.

**Research only.** Strata is not a diagnostic workstation. This build performs
no automated analysis. Our longer-term goal is to train our own models to
assess image quality and flag possible abnormalities on consumer hardware.

## Run locally

Install [rustup](https://rustup.rs/) and the [platform prerequisites](CONTRIBUTING.md).
From the repository root, run

```sh
rustup toolchain install --no-self-update
cargo run --locked
```

The first build downloads dependencies. The app runs without a network
connection, account, dataset or model weights.

Choose **Test pattern** to try the viewer on a generated 12-bit image. Drag
right to widen the window, scroll to zoom and press `R` to reset. Press
`?` for shortcuts or see the [viewer guide](docs/viewer.md) for controls,
supported files and limits.
The [dataset review](docs/datasets.md) covers available collections and
their suitability for future research.

Run `cargo verify` before sending changes. See [Contributing](CONTRIBUTING.md)
for focused checks, [Architecture](docs/architecture.md) for the offline
boundary and [Model development](docs/models.md) for data and evaluation rules.
