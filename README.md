# Strata

Strata is an offline chest X-ray research viewer built with Rust and
[GPUI](https://gpui.rs/). Open one uncompressed grayscale CR or presentation
DX DICOM image, or a grayscale PNG or JPEG. Adjust window and level, invert,
pan and zoom without editing the file.

Press `Q` on an eligible grayscale PNG to [identify the view](docs/view-v1.md)
locally. Strata's 594 KiB classifier estimates whether the image is a chest
X-ray and distinguishes PA, AP and lateral views. It can also report
uncertainty. Only a likely PA can proceed to [inspiration and rotation
checks](docs/quality-v1.md), after you confirm the upright adult PA view.
Both graphs run on the CPU.

**Research only.** These checks can miss problems. Strata makes no diagnosis,
overall acceptability decision or recommendation to repeat an exposure.
In a [cross-hospital comparison](docs/view-v2.md#external-results), view v1
offered PA confirmation on 306 of 2,588 AP research conversions. View v2
missed the PA and lateral targets and remains outside the viewer.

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

For [image quality](docs/viewer.md#image-quality), [install both reviewed
exports](docs/models.md#install-locally). The weights stay private. Read the
[data terms](docs/datasets.md#data-used-for-view-v1) before reproducing the
noncommercial research run.

Run `cargo verify` before sending changes. See [Contributing](CONTRIBUTING.md)
for focused checks, [Architecture](docs/architecture.md) for the offline
boundary and [Model development](docs/models.md) for data and evaluation rules.
