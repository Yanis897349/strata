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

## Verification

| Change | Check |
| --- | --- |
| Prose only | `cargo verify --repo` checks repository files, links to local files and Markdown headings, and whether readers can reach the guides. |
| Rust or build configuration | Run `cargo verify`. It adds formatting, Clippy, workspace tests and a build without test features. |
| Window or input | Iterate with `cargo test --locked -p strata`. Launch the binary with networking blocked, resize the window and close it via the native controls and keyboard. |
| Dependencies | Review `cargo tree --locked --workspace -e normal` and run `cargo deny --workspace --locked check advisories sources` with the [CI version](.github/workflows/ci.yml) of cargo-deny. |
| Model or preprocessing | Run the [pipeline checks](docs/models.md#check-the-pipeline) on generated inputs. Follow the [evaluation protocol](docs/models.md#bring-a-model-to-the-desktop) for an export change. Include the baseline, changed variable, hardware and limits of the comparison. |

After a successful build, `cargo run --frozen` uses Cargo's local cache. This
only restricts Cargo. Check the executable separately to verify offline behavior.

For a [viewer](docs/viewer.md) smoke test, start the built binary offline and
open **Test pattern**. Change the window and level, invert, pan and resize.
Check that **Fit** keeps the grayscale changes and **Reset** undoes them.
Cancel the file picker and verify that the image stays visible. Drop an empty
temporary file. The error should replace the image without showing a path.
Press `Q` on **Test pattern** and verify that analysis is unsupported.
With a generated 8-bit grayscale PNG, check that analysis waits for confirmation,
closing a pending check cancels it and choosing another file clears the result.
Use only generated files for picker and drop checks. On Wayland, check the
title bar, move and resize gestures with a compositor that expects the app
to draw the window controls.

CI uses generated inputs only and never needs the research environment or
installed weights. Run the Python suite separately. CI runs the repository
checks on Markdown-only pull requests. Other changes
also run the dependency checks, full suite and a no-display startup test on
Ubuntu. Review the [dependency exceptions](deny.toml) when updating GPUI.
Check native behavior on affected systems and name any platform you couldn't exercise.

Before committing, review staged files privately and run `cargo verify --repo`.
The check applies both the staged and working copies of the root `.gitignore`
to tracked files, ignoring case. Inspect matches locally with
`git -c core.ignoreCase=true ls-files --cached --ignored --exclude-from=.gitignore`.
The check also looks for a [DICOM file header](https://dicom.nema.org/medical/dicom/current/output/chtml/part10/chapter_7.html)
in the index and non-ignored working files. It cannot detect all sensitive data
or check earlier commits. CI runs after upload.

## Documentation

Keep the [README](README.md) focused on purpose, status and the first run.
Use this guide for procedures, the [viewer guide](docs/viewer.md) for controls
and supported inputs, [architecture](docs/architecture.md) for design
constraints, [model development](docs/models.md) for experiments,
the [model card](docs/quality-v1.md) for measured evidence and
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
