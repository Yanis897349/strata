# Model development

Strata trains on a GPU by default and exports two independent CPU graphs.
[View v1](view-v1.md) screens the image and projection.
[View v2](view-v2.md) missed its release targets. It runs only in the
research pipeline and the private comparison probe.
[Quality v1](quality-v1.md) contains separate
inspiration and rotation estimators. Each model card describes its intended
use, training choices, evidence and limitations. Read the [dataset guide](datasets.md)
for the original sources and terms.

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
The desktop uses only pinned ONNX files.

Keep verified archives and split files immutable, including files shared
by hard links between runs. [Readers](../training/artifact.py) hash the
open file and rewind the same handle for decoding. A replacement at the
original path cannot redirect that read. A size or modification time
change during streaming invalidates the result.

## Check the pipeline

For development on a POSIX host, install [uv](https://docs.astral.sh/uv/getting-started/installation/)
and run the same [check script](../training/check.sh) as CI from the repository root.

```sh
sh training/check.sh
```

The script creates separate temporary environments for Ruff and mypy and
for the pinned pipeline. The first run can download Python and packages.
Use `UV_OFFLINE=1 sh training/check.sh` with a populated cache. The tests
include small fits, interrupted runs and CPU exports on generated inputs.
They require no experiment directory, archives or installed model.

| Check | Fit device |
| --- | --- |
| `sh training/check.sh mps` | Apple Silicon with Metal |
| `sh training/check.sh cuda` | NVIDIA CUDA on Linux |
| `sh training/check.sh cpu` or `sh training/check.sh` | Explicit CPU tests, including CI |

Each hardware check requires the selected device. With an existing
training environment, run a focused case with
`python -m unittest discover -s training -k odd_sized_pattern`.
To check acquisition, storage and installation with third-party packages
disabled, use these commands on Python 3.14.

```sh
python -ISB -m unittest discover -s training -p test_acquire.py
python -ISB -m unittest discover -s training -p test_artifact.py
```

## Choose a training device

`fit`, `view fit` and `view2 fit` accept `--device auto|mps|cuda|cpu`. The default
(`auto`) requires MPS on Apple Silicon or CUDA on an NVIDIA GPU. The CLI
prints the resolved device before fitting. Training requires deterministic
FP32 execution with autocast disabled. Missing hardware, unsupported operations
and insufficient device memory stop the fit. There is no CPU retry.

- **Apple Silicon** uses the native macOS PyTorch wheel. Leave the
  [MPS options](https://docs.pytorch.org/docs/2.16/mps_environment_variables.html)
  `PYTORCH_ENABLE_MPS_FALLBACK`, `PYTORCH_MPS_FAST_MATH` and
  `PYTORCH_MPS_PREFER_METAL` unset before starting Python. In the pinned
  wheel, even `PYTORCH_MPS_PREFER_METAL=0` changed the first epoch of a
  [matched replay](view-v2.md#reproduction-and-cpu-verification). The
  [training guard](../training/execution.py) rejects any value for that
  variable. MPS fallback warnings stop training.
  The training kernels use contiguous NCHW tensors because channels-last
  convolution backward can abort on Metal.
- **NVIDIA** uses the first visible GPU. Set `CUDA_VISIBLE_DEVICES` before
  launch to select a card. For the CUDA 13.2 wheel, add `--torch-backend cu132`
  to the `uv pip install` commands below. The
  [training setup](../training/execution.py) disables cuDNN benchmarking
  and TF32 and sets
  [`CUBLAS_WORKSPACE_CONFIG=:4096:8`](https://docs.nvidia.com/cuda/cublas/index.html#results-reproducibility).
  Remove conflicting overrides such as `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE`
  before launch.
- **CPU** requires `--device cpu` on each fit, for example
  `python training/run.py --root "$run" fit rotation --device cpu` or
  `python training/run.py --root "$view" view fit 64 --device cpu`.
  On Linux, add `--torch-backend cpu` at installation for a CPU-only environment.

Archive decoding, the split audit and the view cache use host memory.
The development tensors, random permutations, augmentation, both forward
passes, losses, gradients and AdamW moments stay on the selected device.
The view training and selection tensors alone need about 3 GiB, before
activations and temporary storage. Each process loads its own tensors.
On a Mac with limited unified memory, run audits and fits one at a time
across run directories. Freeze, calibration, ONNX export, parity, evaluation
and benchmarking use the CPU. They never select a training GPU. The desktop
still runs the pinned graphs offline with RTen.

### Recover a fit

Rerun the same command after interruption. Both pipelines atomically save
the first completed epoch and every fifth epoch. Each
[checkpoint](../training/checkpoint.py) contains the run settings,
CPU snapshots of the current and best weights,
AdamW buffers, schedule, loss history, selected epoch and random states for
the CPU and the active GPU. Tied validation losses keep the earliest epoch.
Recovery checks the archive checksums and tensors, reconstructs the schedule
and restores the random streams before the next shuffle. A completed fit
refuses to overwrite its weights.

All fits in a run must use the same device, hardware, precision, software
environment (including the full PyTorch build), configuration, source hashes
and Git revision when available. Each fit checks its partner's saved settings
before loading development tensors, even if the partner was interrupted.
Resume also checks the task or resolution and cohort information. Start
a fresh run after a change. There is no checkpoint conversion.
[PyTorch determinism](https://docs.pytorch.org/docs/2.16/notes/randomness.html)
does not imply equal results across devices or versions.

## Train a view candidate

Review the [data terms](datasets.md#data-used-for-view-v1) first. This run
needs about 50 GiB for verified archives, plus space for the environment,
temporary files and development tensors. Use a fresh encrypted, owner-only
directory. On a POSIX host with the [build prerequisites](../CONTRIBUTING.md#build),
run from the checkout root. Python 3.14.7, the [base requirements](../training/requirements.txt)
and [PyArrow](../training/view/requirements.txt) reproduce the research environment.

```sh
umask 077
parent="$HOME/.local/share/strata-research"
mkdir -p "$parent"
view=$(mktemp -d "$parent/view-v1.XXXXXXXX")
uv venv --python 3.14.7 "$view/env"
. "$view/env/bin/activate"
uv pip install --only-binary :all: \
    -r training/requirements.txt -r training/view/requirements.txt
uv pip check
python training/run.py --root "$view" view fetch
```

Only `fetch` contacts data providers. It verifies archive sizes and hashes
before reuse. The [downloader](../training/acquire.py) can resume NIH
and Open-i partials after interruption. A response that ignores a requested
offset cannot be appended. A completed partial with a wrong digest is
discarded so the next attempt can start cleanly. The four loose-file
releases become deterministic ZIPs. Read archives in place. Verify the
rest offline.

```sh
python training/run.py --root "$view" view audit
python training/run.py --root "$view" view fit 64
python training/run.py --root "$view" view fit 128
python training/run.py --root "$view" view freeze
```

1. Compare the [audit counts](view-v1.md#cohort-audit) before fitting.
   The private cache holds pooled development fields, labels, grouped test
   indices and integrity hashes. It contains no test tensors. Each consumer
   verifies its file digest, layout and row count before using a partition.
2. Fit both resolutions on the [same device](#choose-a-training-device).
   For an exact replay of the published v1 run, append `--device cpu` to
   both fit commands.
   Freeze selects one checkpoint, sets temperatures and
   decision thresholds, tests sensitivity to hidden corners and altered
   orientation, and fixes the PA/AP comparisons. The held-out labels never
   choose these values.
3. Repeat through freeze in a second private directory, without evaluation.
   With `replay` pointing to that directory, compare two runs made with
   the same hardware, checkout, revision and environment.

```sh
(
  set -e
  for file in view-cohort/audit.json view-cohort/TRAIN.npz view-cohort/SELECT.npz \
              view-cohort/CALIBRATE.npz view-cohort/TEST.npz \
              view-64.json view-64.pt view-128.json view-128.pt \
              view-frozen.json view-v1.onnx
  do
    cmp -s "$view/$file" "$replay/$file"
  done
  echo "Both view runs match."
)
```

4. A new fit is a candidate. Matching another run does not authorize
   installation or held-out evaluation. For the generated comparisons below,
   set `view` to the reviewed private archive and rebuild the parity probe
   with the [view contract](../training/view-v1.json).

```sh
cargo build --locked --release --example check_quality
python training/run.py --root "$view" view verify
/usr/bin/time -l python training/run.py --root "$view" view bench
STRATA_VIEW_MODEL="$view/view-v1.onnx" /usr/bin/time -l target/release/examples/check_quality bench-view
```

The timing flags above are for macOS. The reference and Rust each time
one cold load and prediction, then 101 warm predictions on the same generated
image. See [input and comparison rules](#bring-a-model-to-the-desktop).

### Verify a view run

The [verifier](../training/view/publish.py) checks both checkpoint files,
their histories, the selected resolution, thresholds and actual graph bytes.
It distinguishes two kinds of evidence.

- `published_records_sha256` identifies the exact frozen record, the 64 and
  128 training records and the audit, in that order. Only this archive may
  use historical source hashes for generated verification and timing.
- A new run must match the current source hashes at every stage. The audit
  includes source hashes, so changing code changes the audit digest inside
  the validation record. Verify the actual digest first, then substitute
  only the published audit digest to check the original validation pin.
  Both runs must match `reproduction_sha256`, which covers the split hashes,
  counts, test-stream digest, training settings, histories, checkpoints,
  calibration, decisions and graph. It omits the Git revision, independently
  checked source hashes and references to those hashes.

The published v1 records predate device selection. The verifier checks the
full execution record before comparing a new run with the historical proof.
Only host CPU FP32 matches the implicit device in that proof. The current
record still includes the device, hardware and precision. V2 binds all
three in its proof.

Neither the published archive nor a reproduction that needs the original
audit digest substituted can authorize another held-out evaluation. For a
separately reviewed experiment with a fresh test cohort, `view evaluate`
requires current records and the exact reviewed audit. It validates the
group index before inference and publishes the aggregate report only after
verifying the full test stream. It refuses to replace an existing report.
Never tune against those results.

## Reproduce the view v2 experiment

Read the [source terms](datasets.md#data-used-for-view-v2) and
[training experiments](view-v2-experiments.md) before acquiring data.
Use a new directory for each fit series. Allow about 65 GiB per development
run including the audit cache, plus about 55 GiB for the independent
releases. Allow extra space for environments, working files and archive
construction. Development and evaluation are independent of the installed
desktop weights.

With the same POSIX prerequisites as view v1, run from the repository root.

```sh
umask 077
parent="$HOME/.local/share/strata-research"
mkdir -p "$parent"
candidate=$(mktemp -d "$parent/view-v2.XXXXXXXX")
uv venv --python 3.14.7 "$candidate/env"
. "$candidate/env/bin/activate"
uv pip install --only-binary :all: -r training/requirements.txt \
    -r training/view/requirements.txt -r training/view2/requirements.txt
uv pip check
python training/run.py --root "$candidate" view2 fetch
python training/run.py --root "$candidate" view2 audit
```

Check the [cohort counts](view-v2.md#cohorts) before starting. The extra
PA and AP releases go through the same global duplicate and group audit as
the original data. The [reader](../training/view2/development.py) reserves
every Aachen test subject from the verified stream, including rejected
images, before checking the six training shards. It checks the source of
each label before dropping its identifiers. Training, selection and
calibration use the included counts from the same audit that authenticates
the split files. Only the two explicit acquisition commands, `view2 fetch`
and `view2 fetch-external`, need network access after setup.

```sh
(
  set -e
  for arm in standard augmented compact consistent
  do
    python training/run.py --root "$candidate" view2 fit "$arm" --device mps
  done
  python training/run.py --root "$candidate" view2 freeze
)
```

Repeat through freeze in an independent private directory on the same
hardware, software and Git revision. Set `replay` to that directory. The comparison
below exits on the first difference without printing file contents.

```sh
(
  set -e
  for name in audit.json TRAIN.npz SELECT.npz CALIBRATE.npz TEST.npz
  do
    cmp -s "$candidate/view-cohort/$name" "$replay/view-cohort/$name"
  done
  for arm in standard augmented compact consistent
  do
    for suffix in json pt
    do
      cmp -s "$candidate/view2-$arm.$suffix" "$replay/view2-$arm.$suffix"
    done
  done
  cmp -s "$candidate/view2-frozen.json" "$replay/view2-frozen.json"
  cmp -s "$candidate/view-v2.onnx" "$replay/view-v2.onnx"
  echo "Both v2 runs match."
)
```

### Verify a frozen v2 candidate

The [verifier](../training/view2/publish.py) binds the exact freeze record,
four ordered training records, split audit, validation report and graph.
Even an unused checkpoint must have its reviewed digest. The reproduction
digest excludes the revision and source hashes checked separately. Only an
exact archived record set can use historical sources for generated checks.
A new run needs current sources and must reproduce the scientific results.

Build the private comparison example with its additional contract. Run
the following commands with the reviewed private run or an exact
reproduction. The [v2 contract](../training/view2/view-v2.json) pins
a single network with four shared-weight passes and its own PA threshold.
Test the [decision boundaries](../training/view2/view-v2-cases.json) in
both languages. The probe never installs either model. Python reads
the same research contract as the Rust comparison feature and supplies
the absolute graph path over `STRATA_VIEW_MODEL`. The opt-in probe
requires that path even when a file with the expected name is in the
desktop model directory. There is no v2 install command. The desktop
still accepts only view v1 for screening.

```sh
cargo build --locked --release -p strata-core --example check_quality --features view-comparison
python training/run.py --root "$candidate" view2 verify
/usr/bin/time -l python training/run.py --root "$candidate" view2 bench
STRATA_VIEW_MODEL="$candidate/view-v2.onnx" /usr/bin/time -l target/release/examples/check_quality bench-view2
```

### Verify the sealed comparison

The [external results](view-v2.md#external-results) are final. To check
the original private comparison, set `holdout` to the directory containing
its report, external audit and group index. The [verifier](../training/view2/study.py)
authenticates all three files, the development audit identity and the two
model contracts. It checks each reported graph digest against its contract.
The contracts also fix the thresholds used outside the graphs. This check
needs only the Python standard library. It never reads images or weights,
generates predictions or writes to the report.

```sh
python -EBS training/run.py --root "$holdout" view2 verify-report
```

The following steps document acquisition and audit for reproducibility. These sources
cannot supply an independent test of a successor. The
[audit](../training/view2/external.py) verifies all input hashes, checks
against prior development and regression images and
fixes the order and group membership without predicting. It stores only
aggregate counts, digests and private group indices.

```sh
python training/run.py --root "$candidate" view2 fetch-external
python training/run.py --root "$candidate" view2 audit-external
```

Review the aggregate audit, both model contracts and evaluation code before
any comparison. The [evaluation record](../training/view2/evaluation.json)
binds the SHA-256 digests of both contract files to the audit.
Only a new reviewed record for fresh institutions with `report_sha256`
set to JSON `null` can authorize one run of
`view2 evaluate --baseline "$view"`, where `view` is the reviewed private
v1 archive. The comparison checks the original cohort against v2's retained
fields and regression index. It compares both graphs on the new sources
and runs v2 alone on the historical regression set. Results are published
only after both streams and both probes finish successfully. An existing
report or a published report digest closes the test. Do not reopen it for
model selection, calibration or a revised analysis.

## Quality v1 reference run

The published **quality v1** run predates a presentation check on PNG text
profiles. The [joint audit](quality-v1.md#cohort-audit) now excludes the
affected STRAIGHT training participant from both pipelines. A fresh quality
fit trains a **new candidate**. Keep the published graph and pins intact.
View training uses the audited transfer cohort and requires no quality refit.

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
uv venv --python 3.14.7 "$run/env"
. "$run/env/bin/activate"
uv pip install --only-binary :all: \
    -r training/requirements.txt -r training/view/requirements.txt
uv pip check
cargo build --locked --release --example check_quality
python training/run.py --root "$run" fetch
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
```

1. Check the [cohort counts](quality-v1.md#cohort-audit) before training.
   Both fits recalculate the joint split before any augmentation.
2. Each [fit](../training/fit.py) starts from seeded random initialization.
   Use the [recovery procedure](#recover-a-fit) after an interruption.
3. [Freeze](../training/release.py) fixes validation choices and publishes
   the self-contained graph before `frozen.json`. After interruption, rerun
   the command. A partial pair can be completed only with identical bytes.
   Keep new candidates separate until reviewed. For a pinned run, `verify`
   checks the graph, checkpoints, training records, environment and validation
   choices before comparing generated fixtures. Build the parity probe in
   Cargo's default release target directory.
4. [`stress`](../training/probe.py) runs a second comparison on six generated
   patterns at twelve sizes. It also counts non-radiographs that still produce
   measurements. These checks cannot validate projection or anatomy.
5. Reserve `evaluate` for a new, verified experiment. This requires the same source hashes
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

With `run` pointing to the original private archive, check the published
quality model offline.

```sh
python training/run.py --root "$run" verify
python training/run.py --root "$run" stress
```

To check reproducibility, repeat through `freeze` in a new shell with the
same hardware, checkout and pinned packages. Keep the second test set
sealed. In the first shell, set `replay` to the second run directory.
Compare training histories, checkpoints, frozen cutoffs and export byte
for byte. This exits on the first difference without printing file contents.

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

The [view](../training/view-v1.json) and [quality](../training/quality-v1.json)
digests identify the reviewed exports. With `view-v1.onnx` already in `$view`
and `quality-v1.onnx` in `$run`, installation needs only the Python 3.14
standard library on POSIX. Use a local, owner-only
model directory without symlinks in its path. The installer refuses to
replace different bytes. Reinstalling identical bytes is safe.

```sh
python3.14 training/run.py --root "$view" view install
python3.14 training/run.py --root "$run" install
cargo run --locked
```

The app looks in `~/.strata/models/`. Alternatively, set `STRATA_VIEW_MODEL`
and `STRATA_QUALITY_MODEL` to absolute paths to the corresponding local files.
Both routes enforce the same pins. Screening alone needs only view v1.
The app has no downloader. It needs neither
the training environment nor the data archives. See [Image quality](viewer.md#image-quality)
for the checks and supported inputs.

### Exercise confirmation without a study

This deliberately synthetic arrangement of ovals looks enough like a chest
to reach confirmation in view v1. Use it to check the desktop workflow
with both models installed. No real images or training records are needed.
In an environment with NumPy and Pillow, run

```sh
example=$(mktemp -d)
python - "$example/simulation.png" <<'PY'
import sys

import numpy as np
from PIL import Image

rng = np.random.default_rng(2401)
y, x = np.ogrid[-1:1:640j, -1:1:640j]

def oval(cx, cy, w, h):
    return (1 + np.tanh(8 * (1 - ((x - cx) / w)**2 - ((y - cy) / h)**2))) / 2

image = 25 + 145 * oval(0, .35, .91, 1.22)
for side in (-1, 1):
    image -= 90 * oval(.36 * side, -.07, .29, .66)
    for row in range(9):
        center = -.64 + row * .135 + (x - .38 * side)**2
        image += 21 * oval(.42 * side, center, .36, .021)
image += 55 * oval(.07, .33, .29, .39)
image += rng.normal(0, 4, image.shape)
Image.fromarray(image.round().clip(0, 255).astype(np.uint8)).save(sys.argv[1])
PY
```

Drop `$example/simulation.png` into Strata and press `Q`. Verify that
**Likely PA** appears without any quality readings. Close and reopen the
panel. On this generated fixture only, exercise **Confirm PA & check** and
verify the two result rows. The [simulation](view-v1.md#reproduction-and-deployment)
has no reference anatomy or meaningful measurements. A future model
may correctly reject it. Never tune a classifier to accept a test pattern.

## Bring a model to the desktop

Both graphs accept the [original 8-bit PNG samples](viewer.md#image-quality).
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

The view graph maps `image` to three FP32 `probabilities` of shape `[1, 3]`.
The [view model](../training/view/model.py) includes pooling, normalization
and temperature scaling. The [decision rules](../training/view/scoring.py)
and [Rust implementation](../core/src/quality/view.rs) share
[boundary cases](../training/view-v1-cases.json). Compare all three scores
within the same 0.0001 absolute tolerance and require identical decisions.
The view probe checks the additional view contract digest and returns an
explicit low-contrast status without predicting.

The quality graph maps `image` to `measurements` of shape `[1, 6]`.
Both exports use ONNX opset 20.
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
