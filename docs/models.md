# Model development

Strata quality v1 has two separately trained anatomical estimators in one
CPU graph. Read the [model card](quality-v1.md) for its intended use,
training choices, test results and limitations. The [dataset guide](datasets.md)
covers the original sources and terms.

## Data handling

Use generated inputs for tests, screenshots, prompts and issues. Keep studies,
identifiers, derivatives, training records and weights outside the checkout
and CI. Removing names cannot remove all identifying information from pixels
or overlays. See [DICOM PS3.15, Annex E](https://dicom.nema.org/medical/dicom/current/output/chtml/part15/sect_E.3.html).

Before fetching, check access, permitted use, storage, attribution and
redistribution for the specific data release. Use an approved, encrypted
local volume outside cloud sync. Use an owner-only run directory outside
all Git checkouts. Only one command can hold the directory lock at a time.
Keep checkpoints and run records private. Never open untrusted checkpoints.
The desktop uses only the pinned ONNX file.

## Check the pipeline

For development on a POSIX host, install [uv](https://docs.astral.sh/uv/getting-started/installation/)
and run the same [check script](../training/check.sh) as CI from the repository root.

```sh
sh training/check.sh
```

The script creates separate temporary environments for Ruff and mypy and
for the pinned CPU pipeline. The first run can download Python and packages.
Use `UV_OFFLINE=1 sh training/check.sh` with a populated cache. The tests
include a small two-task fit and export on generated inputs. They require
no experiment directory, archives or installed model. With an existing
training environment, run a focused case with
`python -m unittest discover -s training -k odd_sized_pattern`.
To check storage and installation with third-party packages disabled, use
`python -ISB -m unittest discover -s training -p test_artifact.py` on Python 3.14.

## Reproduce a result

The reference run used macOS arm64, Python 3.14.7 and the versions in
[requirements.txt](../training/requirements.txt). Start from the repository
root on a POSIX host with the [Rust prerequisites](../CONTRIBUTING.md#build).
Keep the path in `run` for later commands or resuming training. These steps
need network access for package installation, Cargo dependencies and the
explicit archive fetch.

```sh
umask 077
parent="$HOME/.local/share/strata-research"
mkdir -p "$parent"
run=$(mktemp -d "$parent/quality-v1.XXXXXXXX")
python3.14 -m venv "$run/env"
. "$run/env/bin/activate"
python -m pip install --only-binary=:all: -r training/requirements.txt
python -m pip check
python -m unittest discover -s training
cargo build --locked --release --example check_quality
python training/run.py --root "$run" fetch
```

For Linux CPU-only development, use the following package installation
command in the active environment. The run records the complete PyTorch
build, including the `+cpu` suffix.

```sh
uv pip install --only-binary=:all: --torch-backend cpu -r training/requirements.txt
```

The [loader](../training/data.py) verifies the byte count and SHA-256 of
both data archives, reuses verified downloads and reads ZIP members without
extracting them. It ignores the providers' code and pretrained models.
The remaining commands work offline.

```sh
python training/run.py --root "$run" audit
python training/run.py --root "$run" fit inspiration
python training/run.py --root "$run" fit rotation
python training/run.py --root "$run" freeze
python training/run.py --root "$run" verify
python training/run.py --root "$run" stress
python training/run.py --root "$run" evaluate
```

1. Check the [cohort counts](quality-v1.md#cohort-audit) before training.
   Both fits recalculate the joint split before any augmentation.
2. Each [fit](../training/fit.py) starts from random initialization. Rerun
   the same command after interruption to restore model, optimizer, schedule,
   random stream, history and best checkpoint. The first epoch and each fifth
   epoch are saved. Resume checks the signature, history, selected epoch,
   schedule position and weight shapes and dtypes. A completed checkpoint
   stops the run. Each private JSON record binds the environment, source
   hashes, Git revision when available, archives, split counts, configuration,
   history and weights.
   If a recorded source changes, keep the old run intact. Use the original
   revision to resume it or start in a new run directory.
3. [Freeze](../training/release.py) fixes validation choices and publishes
   the self-contained graph before `frozen.json`. After interruption, rerun
   the command. A partial pair can be completed only with identical bytes.
   Verify checks the graph, checkpoints, training records, environment and
   validation choices before comparing generated fixtures. Build the parity
   probe in Cargo's default release target directory.
4. [Stress](../training/probe.py) runs a second comparison on six generated
   patterns at twelve sizes. It also counts non-radiographs that still produce
   measurements. These checks cannot validate projection or anatomy.
5. Evaluate once, after verification. This requires the same source hashes
   as training and freeze. It publishes aggregate `evaluation.json` only
   after all comparisons succeed and refuses to replace an existing report.
   Keep every case in the denominator, including abstentions. Do not tune
   the model on these results.

The [release contract](../training/quality-v1.json) pins the graph and the
digest of both checkpoints, thresholds and validation reports. It also
identifies the exact three original training and freeze records, which
predate the current verifier. Those archived records can still run
`verify`, `stress` and `bench` on generated inputs. This exception never
authorizes another held-out evaluation.

To check reproducibility, repeat through `freeze` in a new shell with the
same checkout and pinned packages. Keep the second test set sealed. In the
first shell, set `replay` to the second run directory. Compare training
histories, checkpoints, frozen cutoffs and export byte for byte. This exits
on the first difference without printing file contents.

```sh
(
  set -e
  for file in inspiration.json inspiration.pt rotation.json rotation.pt frozen.json quality-v1.onnx
  do
    cmp -s "$run/$file" "$replay/$file"
  done
  echo "Both runs match."
)
```

Different platforms, kernels or library builds may change numerical results.
A different export is a new candidate. Review it separately, including the
input contract, provenance and validation results, before changing the pin
and rebuilding both the probe and desktop.

## Install locally

The [pinned digest](../training/quality-v1.json) identifies the reviewed
`quality-v1.onnx`. With that file already present in `$run`, installation
needs only the Python 3.14 standard library on POSIX. Use a local, owner-only
model directory without symlinks in its path. The installer refuses to
replace different bytes. Reinstalling identical bytes is safe.

```sh
python3.14 training/run.py --root "$run" install
cargo run --locked
```

The app looks in `~/.strata/models/quality-v1.onnx`. Alternatively, set
`STRATA_QUALITY_MODEL` to the absolute path of the same local file. Both
routes enforce the same digest. The app has no downloader. It needs neither
the training environment nor the data archives. See [Image quality](viewer.md#image-quality)
for the checks and supported inputs.

## Bring a model to the desktop

Quality v1 accepts the [original 8-bit PNG samples](viewer.md#image-quality).
Both readers reject APNG, including a single animation frame, and follow
the same [orientation rules](architecture.md#ingestion). Include the
[image rules](../core/image-rules.json) in the training source hashes.
For each axis of length `n`, bin `i` spans `floor(i × n / 512)` up to,
excluding, `floor((i + 1) × n / 512)`. Average each disjoint rectangle,
round ties up and reject a reduced raster with standard deviation below
eight gray levels. Divide by 255 to get FP32 NCHW `[1, 1, 512, 512]`.
[Python](../training/preprocess.py) and [Rust](../core/src/quality.rs) implement this
independently. All further normalization is inside the [graph](../training/network.py).
Average within each row, then across rows, for both the mean and the mean
squared deviation. Summing an entire field at once amplified rounding
differences beyond the score tolerance on a generated fixture.

The opset 20 graph maps `image` to `measurements` of shape `[1, 6]`.
Check the full FP32 input and output shapes before selecting a row in
Python and check the serialized graph interface before publication.
The [six FP32 values](../training/measurements.py) are the weighted rib
fraction outside the lungs, mean lung activation, mean squared rib activation,
absolute rotation index, signed clavicle span divided by 512 and the frozen
inspiration cutoff.
They are geometric proxies. No probability calibration applies.

The [probe](../core/examples/check_quality.rs) accepts length-prefixed files over
POSIX pipes and rejects redirection to regular files. Before sending any
image, its [Python client](../training/probe.py) checks the digests of both
the model contract and the image rules embedded in the binary. Rebuild
the probe after changing either file, the decoder or the protocol. For each input,
require bit-identical preprocessed tensors, maximum absolute error at most
0.0001 across all six values and identical threshold and abstention decisions.
Check four generated sizes first, then every held-out input. Never send
individual results to a terminal or log.

After installation, benchmark the same generated 2,788 × 2,446 input.
These are macOS commands for peak memory and batch-one latency.

```sh
/usr/bin/time -l python training/run.py --root "$run" bench
/usr/bin/time -l target/release/examples/check_quality bench
```

For future changes, compare the reference and export on identical cases.
Record cold load plus first prediction, warm median and p95, peak memory,
artifact size, hardware, backend, precision, coverage, accuracy and any
calibration changes. Report each task separately with its reference standard,
support, uncertainty and subgroup limitations. Keep independent external
testing separate from internal results. See the [CLAIM checklist](https://pmc.ncbi.nlm.nih.gov/articles/PMC11304031/).
