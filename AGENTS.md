# Working on Strata

Strata is an offline chest X-ray research app. [README](README.md) states
what actually ships. Keep planned capabilities separate from working ones.

## Before editing

- Follow the [Rust](docs/coding.md#rust) or [Python](docs/coding.md#python)
  guidance. Trace the input through its consumer and nearby tests. Define
  the behavior you can verify before choosing an abstraction.
- For desktop, storage or inference changes, check the [architecture](docs/architecture.md).
- For datasets, preprocessing, training, exports or benchmarks, follow
  [model development](docs/models.md). Use generated inputs for repository work.
- Keep patient data, identifying paths, pixels, metadata and weights out of Git,
  prompts, logs, screenshots and CI. A file without a patient name can still identify someone.
- The app must work offline, including first launch. No telemetry, remote assets,
  model downloads or network fallback.

## Make the change

- Keep the diff focused. For multi-step work, state the acceptance criteria,
  risks and verification plan. Update the plan when evidence changes.
- Apply the [file length review](docs/coding.md#file-length) to changed Rust
  and Python files, including tests. Split independent responsibilities or
  explain why a long file belongs together.
- Keep GPUI responsive. Put work that can block off the UI thread. Make
  cancellation, unsupported input and failures visible without exposing study data.
- Never present unavailable or failed analysis as a negative finding.
- For a bug, reproduce it first. Test the observable failure at the lowest layer
  that owns it. Avoid duplicating coverage or waiting on arbitrary sleeps.
- When changing shared behavior, check [both implementations](docs/coding.md#shared-behavior).
  Derive expectations independently. Never relax a tolerance, change a model
  pin or suppress a check just to make a failing test pass.
- Update the [owning guide](CONTRIBUTING.md#documentation) in the same change.
  Keep this file short. Add a rule here only when it prevents a recurring mistake
  or protects a project boundary that the tools cannot enforce.

## Verify and hand off

Run `cargo verify --repo` for prose alone or `cargo verify` for code.
Use the [additional checks](CONTRIBUTING.md#verification) for the affected area,
including `sh training/check.sh` for Python and shared model changes.
Follow [Conventional Commits](CONTRIBUTING.md#commits-and-pull-requests) for
commit messages, PR titles and the final merge message.
Review the complete diff, including new files and lockfile changes. Report
observed behavior, checks run, untested platforms and remaining risks.
