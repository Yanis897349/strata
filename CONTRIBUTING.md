# Contributing to Strata

## Build

Use Git and [rustup](https://rustup.rs/). Rustup installs the compiler, rustfmt
and Clippy specified in [rust-toolchain.toml](rust-toolchain.toml).

- **macOS** needs the Command Line Tools (`xcode-select --install`) and Metal.
  We use [runtime shaders](https://gpui.rs/docs/platforms/macos/) so the
  standalone Metal compiler is optional.
- **Linux** needs a graphics driver and a Wayland or X11 session to open a window.
  Follow [GPUI's package list](https://gpui.rs/docs/platforms/linux/) for your distribution.
  The native file picker uses the XDG desktop portal with a file chooser
  backend for your desktop. If it is unavailable, drop a local file instead.
- **Windows** needs the MSVC Rust toolchain, C++ build tools and Windows SDK.
  See [GPUI installation](https://gpui.rs/docs/installation/).

Follow the [first run](README.md#run-locally). If the compiler differs from
the pin, check `rustup show active-toolchain`. An exported `RUSTUP_TOOLCHAIN`
overrides the project file. With [mise](https://mise.jdx.dev/lang/rust.html#version-files),
use `MISE_IDIOMATIC_VERSION_FILE_ENABLE_TOOLS=rust mise exec -- cargo verify`
to read the same file. Keep dependency updates focused and commit `Cargo.lock`.

## Writing code

Use the [coding guide](docs/coding.md) to choose where behavior belongs,
how to represent failures and which tests to write. It covers Rust, GPUI,
Python and changes that cross the model boundary.

## Verification

| Change | Check |
| --- | --- |
| Prose only | `cargo verify --repo` checks repository files, links to local files and Markdown headings, and whether readers can reach the guides. |
| Code or build configuration | Run `cargo verify`. It adds formatting, Clippy, core API documentation, workspace tests and a desktop build without test features. |
| Imaging or inference | Iterate with `cargo test --locked -p strata-core` to test the library and parity probe independently of GPUI. |
| Window or input | Iterate with `cargo test --locked -p strata`. Launch the binary with networking blocked, resize the window and close it via the native controls and keyboard. |
| Dependencies | Review `cargo tree --locked --workspace -e normal` and run `cargo deny --workspace --locked check advisories sources` with the [CI version](.github/workflows/ci.yml) of cargo-deny. |
| Python, shared core or model contract | Run [`sh training/check.sh`](docs/models.md#check-the-pipeline) on generated inputs. Follow the [evaluation protocol](docs/models.md#bring-a-model-to-the-desktop) for an export change. Include the baseline, changed variable, hardware and limits of the comparison. |

`cargo verify` tests the default probe and the opt-in
[v2 comparison](docs/models.md#verify-a-frozen-v2-candidate) separately.
To iterate on the latter, use `cargo test --locked -p strata-core --features view-comparison`.

After a successful build, `cargo run --frozen` uses Cargo's local cache. This
only restricts Cargo. Check the executable separately to verify offline behavior.

For a [viewer](docs/viewer.md) smoke test, start the built binary offline and
open **Test pattern**. Change the window and level, invert, pan and resize.
Check that **Fit** keeps the grayscale changes and **Reset** undoes them.
Cancel the file picker and verify that the image stays visible. Drop an empty
temporary file. The error should replace the image without showing a path.
Press `Q` on **Test pattern** and verify that analysis is unsupported.
With a generated 8-bit grayscale PNG, verify that `Q` starts local view screening
and that missing models and uncertain views produce no measurements. Use the
generated [viewer tests](src/viewer/tests/quality.rs) for likely PA, AP, lateral,
other images, confirmation, cancellation and replacement during either stage.
With both pinned models installed, use the [simulation](docs/models.md#exercise-confirmation-without-a-study)
to exercise the confirmation step and the second model together.
Use only generated files for picker and drop checks. On Wayland, check the
title bar, move and resize gestures with a compositor that expects the app
to draw the window controls.

CI uses generated inputs only. Markdown-only pull requests run the repository
checks. Other changes also run the Rust and dependency checks and a no-display
startup test on Ubuntu. Changes under `training/` or `core/`, to the root Cargo
manifest or lockfile, or to the CI workflow also run the Python checks.
Pushes to `main` run all checks. Review the [dependency exceptions](deny.toml) when updating GPUI.
Check native behavior on affected systems and name any platform you couldn't exercise.

Before committing, review staged files privately and run `cargo verify --repo`.
The check applies both the staged and working copies of the root `.gitignore`
to tracked files, ignoring case. Inspect matches locally with
`git -c core.ignoreCase=true ls-files --cached --ignored --exclude-from=.gitignore`.
The check also looks for a [DICOM file header](https://dicom.nema.org/medical/dicom/current/output/chtml/part10/chapter_7.html)
in the index and non-ignored working files. It cannot detect all sensitive data
or check earlier commits. Keep run records and evaluation reports outside
the repository. The [v2 study contract](training/view2/evaluation.json)
contains only the reviewed digests. CI runs after upload.

## Documentation

Keep the [README](README.md) focused on purpose, status and the first run.
Use this guide for procedures, [coding](docs/coding.md) for implementation
and review decisions, the [viewer guide](docs/viewer.md) for controls
and supported inputs, [architecture](docs/architecture.md) for design
constraints, [model development](docs/models.md) for experiments,
the [view v1](docs/view-v1.md), [view v2](docs/view-v2.md) and
[quality](docs/quality-v1.md) cards for measured evidence, the
[v2 experiments](docs/view-v2-experiments.md) for training comparisons and
[AGENTS.md](AGENTS.md) for agent-specific instructions.

Edit the existing guide when a decision changes. Add a page for a distinct
reader task and link it from the relevant guide. Keep examples runnable and
commands tested. Put temporary plans, logs and screenshots in local scratch
space. Preserve decisions and unresolved risks in the appropriate guide or PR.

## Commits and pull requests

Use [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/)
for commit subjects and PR titles. Keep that format when merging or squashing.
Start with the type, an optional scope and a short description, as in
`fix(linux): handle missing displays` or `docs: clarify offline setup`.

Explain the behavior change and how a reviewer can reproduce it. Include
only synthetic examples. Identify any new data flows, dependencies or untested
platforms. Review generated code and evidence before submitting it.
