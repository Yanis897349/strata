# Writing and reviewing code

Start with one observable claim. For example, a cancelled quality check
must never update a replacement image. Find the code that owns the decision,
the caller that relies on it and the smallest test that can disprove it.
Check the [architecture](architecture.md) before changing ownership.

## File length

If a handwritten Rust or Python file has **500 lines or more**, review its
responsibilities when you change it. Count comments, blank lines and tests.
Split earlier when parts change independently. Keep an algorithm and its
invariants together when splitting would make them harder to follow. Explain
that choice in the review if the file stays long. Never remove useful
comments or compress code to meet the number.

- In Rust, give a [child module](https://doc.rust-lang.org/stable/book/ch07-05-separating-modules-into-different-files.html)
  a specific job. Changing a [key binding](../src/viewer/interaction.rs)
  should leave the [display worker](../src/viewer.rs) untouched.
- In Python, use imports to check the boundary. The [installer tests](../training/test_artifact.py)
  can run without importing the training stack.
- Group tests by behavior, as in [rust-analyzer’s completion tests](https://github.com/rust-lang/rust-analyzer/blob/master/crates/ide-completion/src/tests.rs)
  and [CPython’s JSON tests](https://github.com/python/cpython/tree/main/Lib/test/test_json).
  Share [setup](../src/viewer/tests.rs) only where several groups need it.
  After moving tests, compare the discovered cases and run the full suite.

## Rust

- **Keep the core independent of GPUI.** Parse and transform images in
  [`strata-core`](../core/src/lib.rs). The [viewer](../src/viewer.rs) owns
  GPUI entities, textures and focus. The probe uses the same core as the
  desktop. Like [rust-analyzer’s parser](https://rust-analyzer.github.io/book/contributing/architecture.html),
  the core can be exercised without its host application.
- **Validate before allocating or indexing.** Check lengths against the
  remaining slice and bound dimensions before multiplying. Let a constructor
  establish the invariant and keep the fields private, as in
  [`WindowLevel`](../core/src/imaging/window.rs). Use the narrowest useful
  visibility. See the [Rust API Guidelines on validity](https://rust-lang.github.io/api-guidelines/dependability.html).
- **Make failure visible to callers.** Propagate recoverable errors with
  `?` and document the public function’s failure modes. Map raw errors to
  safe categories where they arise. Match owned states exhaustively when
  choosing a user action. In [quality checks](../core/src/quality.rs),
  `Err` carries no assessment. With `Ok`, either estimate can still be
  inconclusive.
- **Borrow for synchronous work.** Pass slices and references while the
  caller owns the data. Share immutable samples with `Arc` when work outlives
  the borrow. Keep a weak viewer handle across an await. Upgrade it on the
  foreground executor. Check cancellation before publishing a frame and
  verify the source image before publishing an assessment. Dropping the
  viewer is a normal outcome.
- **Test the event order.** Hold a result at the worker callback, replace
  the image, then deliver the result. Use [GPUI’s test scheduler](https://github.com/zed-industries/gpui/blob/main/AGENTS.md)
  and [existing viewer helpers](../src/viewer/tests.rs) to advance frames.
  A retry can hide the ordering that caused the failure.

## Python

- **Narrow at the boundary.** Parse records and arguments before passing
  them to typed functions. A type annotation on decoded JSON cannot check
  its contents. Prefer a validated value to a cast. Use [`Task`](../training/contract.py)
  to distinguish estimators and keyword-only flags for independent options.
  See [pandas’ typing guidance](https://pandas.pydata.org/docs/development/contributing_codebase.html#type-hints).
- **Check array contracts before information is lost.** Verify shape and
  dtype before indexing, casting or broadcasting. Check finite values and
  bounds before computing decisions. [`measure_one`](../training/network.py)
  checks the entire batch because selecting row zero can hide extra rows.
  Keep the column order and decision rules in [one place](../training/measurements.py).
  Widening an FP32 measurement before comparing it with a decimal cutoff
  can change the decision at the boundary.
  [scikit-learn](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/utils/validation.py)
  similarly centralizes checks at input boundaries.
- **Keep side effects explicit.** Pass the run directory, keep file handles
  in context managers and publish complete artifacts through
  [the storage helpers](../training/artifact.py). Keep installation usable
  with the standard library. Catch specific exceptions near the operation.
  Only the [CLI](../training/run.py) prints progress and catches unexpected
  errors. Return counts or report [checkpoint progress](../training/fit.py)
  after the save succeeds. Use a fixed [`Reason`](../training/errors.py)
  for errors the CLI may display.
- **Protect reproducibility.** Include new production modules in the
  appropriate [fit](../training/fit.py) or [release](../training/release.py)
  source hashes. Keep test-only inputs separate. Follow the
  [model protocol](models.md) before changing a split, threshold or export.

## Shared behavior

Use one definition for shared data, as with [image rules](../core/image-rules.json)
and the [release contract](../training/quality-v1.json). Check the two
implementations against the same [generated cases](../training/quality-v1-cases.json).
The tensor digest covers the probe’s odd-sized pattern after reduction
and little-endian FP32 normalization. Decision pairs are in inspiration,
rotation order. A value of `-1` means inconclusive, `0` below cutoff and
`1` flagged. Add a case at the boundary that would distinguish the old
and new behavior. Derive expected values from the [contract](models.md#bring-a-model-to-the-desktop)
or a separate calculation. Keep them independent of the code under test.

Use [strict array assertions](https://numpy.org/doc/stable/reference/testing.html)
for exact results. For approximate results, state the tolerance and why the
operation needs it. A small score error can still change a decision.
Run [both suites](../CONTRIBUTING.md#verification) and report any gap between
generated checks and verification of a reviewed model.

## Review checklist

- Can the compiler, a constructor or a focused test enforce the new rule?
  Keep the reason for a non-obvious choice beside the code that depends on it.
- Inspect any new dependency, allocation, clone or blocking call on a hot
  path. For performance claims, compare the same input, build and hardware.
- Resolve warnings at their cause. For an unavoidable exception, name the
  specific rule and explain why it is safe at that line. Prefer Rust’s
  [`#[expect]`](https://doc.rust-lang.org/reference/attributes/diagnostics.html)
  so a stale exception fails verification. Ruff and mypy also check for
  unused suppressions.

## Working with coding agents

Give the agent an observable outcome and a boundary to preserve. For a
preprocessing change, ask it to predict which generated case will change,
derive the expected value independently and run the focused test in each
language. Review any edits to the fixtures, pins and tolerances alongside
the implementation. A passing test with a rewritten expectation needs
an explanation.

Follow [uv’s example](https://github.com/astral-sh/uv/blob/main/AGENTS.md)
of naming concrete testing and review practices. Keep [AGENTS.md](../AGENTS.md)
short. Put repeatable checks in the [verification commands](../CONTRIBUTING.md#verification)
and demonstrate that an intentional violation fails before relying on a
new check. Studies of context files found [efficiency gains on some tasks](https://arxiv.org/abs/2601.20404)
and [no general improvement in task success](https://arxiv.org/abs/2602.11988).
Judge each rule by the errors it prevents here.
