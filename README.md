# Strata

Strata is a native Rust and [GPUI](https://gpui.rs/) desktop app for offline
chest X-ray research. The goal is to train our own models to assess image
quality and flag possible abnormalities on consumer hardware.

**Research only.** The current build opens a desktop window. It cannot import
images, run a model or provide clinical results.

## Run locally

Install [rustup](https://rustup.rs/) and the [platform prerequisites](CONTRIBUTING.md).
From the repository root, run

```sh
rustup toolchain install --no-self-update
cargo run --locked
```

The first build downloads dependencies. The app runs without a network
connection, account, dataset or model weights.

Run `cargo verify` before sending changes. See [Contributing](CONTRIBUTING.md)
for focused checks, [Architecture](docs/architecture.md) for the offline
boundary and [Model development](docs/models.md) for data and evaluation rules.
