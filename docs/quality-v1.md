# Strata quality v1

**Research only, adult upright PA chest radiographs.** Two separate checks
estimate low inspiration and sagittal rotation. They cannot determine
diagnostic adequacy, recommend a repeat exposure or detect disease.
The [view screen](view-v1.md) must first suggest PA. The user still confirms
projection, population, posture and orientation. The results below describe
the estimators on their original cohorts, independently of this new screen.
See [supported inputs](viewer.md#image-quality) and [reproduction steps](models.md).

## Cohort audit

Both [source datasets](datasets.md#data-used-for-quality-v1) come from one
hospital in Thailand. Their anatomical annotations support separate,
interpretable quality criteria, an approach also studied by
[Nousiainen et al.](https://www.sciencedirect.com/science/article/abs/pii/S1120179721001307).
Disease labels and artificial blur would not establish these target conditions.

| Task and split | Images | Reported subjects | Linked groups | Positive images |
| --- | ---: | ---: | ---: | ---: |
| Inspiration training | 125 | 93 | 93 | 68 |
| Inspiration validation | 27 | 20 | 20 | 12 |
| Inspiration test | 51 | 40 | 40 | 18 |
| Rotation training | 386 | 327 | 327 | 253 |
| Rotation validation | 38 | 35 | 35 | 28 |
| Rotation test | 100 | 96 | 92 | 66 |

- DeepInspire contains 223 images from 166 subjects. Three subjects crossed
  the supplied training and validation sets. Their three training images
  moved to validation before grouping.
- STRAIGHT contains 648 images from 538 subjects. The provider excluded
  25 additional images of test participants. They contribute only to
  overlap detection. One training PNG had identical RGB channels and fully
  opaque alpha. We collapsed it losslessly to grayscale. These counts
  and results describe the original run.
- The [audit](../training/data.py) connects subject IDs within each release,
  identical 512-square input rasters and pairs with Pearson correlation above
  0.99 on 64-square block means. It takes the transitive closure across both
  archives. There were 73 cross-collection matches, including four involving
  excluded images and 22 training–test pairs. File hashes alone missed these
  links. We discarded the separate-split pilot models and refit from scratch.
- Keep the two original test sets intact. Drop lower-priority development
  images from a linked group, with test taking precedence over validation,
  then training. Remove repeated identical development rasters within each
  task to avoid weighting duplicates or choosing between conflicting labels.
  Test repeats stay in the denominator and share a bootstrap group.

The current presentation rule rejects a STRAIGHT training PNG with an
unsupported text profile. The audit still checks the participant's other
image for overlap, then excludes the linked training group. This leaves
384 rotation training images from 326 subjects in 326 groups, including
251 positives. The 73 cross-collection matches, validation and test counts
and all inspiration counts are unchanged.

We repeated both 80-epoch fits offline with that exclusion. The inspiration
history, checkpoint and validation results matched the original. Rotation
selected epoch 56 and produced a different checkpoint and export. Its
geometric cutoff stayed at 0.20. The release verifier rejected the new
candidate. We left it uninstalled and did not repeat held-out evaluation.
The results below belong to the original release.

The units are images. The releases do not establish distinct study counts
or a shared person identifier across collections. Correlation can miss related
images and can join different subjects. Do not sum the cohorts or treat them
as independent external tests.

## Model and decisions

The two [networks](../training/network.py) have 761,518 trainable parameters
in total. Each standardizes its 256-square input by subtracting the mean
and dividing by `sqrt(variance + 0.0001)`. They share only the
[input raster](models.md#bring-a-model-to-the-desktop).
We trained from random initialization on CPU with seed 2401, four PyTorch
threads, batch size eight and 80 epochs of AdamW. The initial learning rate
of 0.002 follows cosine decay and weight decay is 0.001. Training augments
position, scale, reflection, gain and noise. Masks and landmark coordinates
move with the image, and reflection exchanges the two clavicle labels.

**Low inspiration.** Average-pool the full field by two. A small
[U-Net-style](https://arxiv.org/abs/1505.04597) encoder and decoder with skip
connections predicts lung and ninth posterior rib masks at 128 × 128.
Train with mean binary cross-entropy plus
soft Dice loss. The two annotated sides are combined per structure. Select
the epoch with the lowest validation loss. For lung activation `L` and rib
activation `R`, the score is `sum(R² × (1 − L)) / sum(R²)`. Squaring reduces
the influence of weak background responses. This differs from the provider's
binary-mask overlap measure. Flag at or above the validation cutoff. Abstain
if mean `L` is outside 0.06–0.65 or mean `R²` outside 0.001–0.12.

**Rotation.** Take the top 256 rows and central 256 columns. Preserve
32 feature columns while reducing height to eight rows. A learned vertical
filter combines the rows. Each column predicts four two-pixel bins per
landmark. Decode the expected position from
[coordinate distributions](https://arxiv.org/abs/2107.03332) for the two
medial clavicles and spinous midline. Train against Gaussian targets with
three-pixel standard deviation. Add smooth L1 penalties on the coordinates
(weight 0.025) and half the signed difference between the two clavicle-to-spine
distances (weight 0.05, transition at two pixels). Select the epoch
with the lowest validation mean absolute horizontal error. Let `a` and `b`
be the distances from the midline. Flag `abs(a − b) / (a + b) ≥ 0.20`
using the source rule. Abstain when the signed clavicle span is outside
0.04–0.32 of image width. This index cannot recover a rotation angle.
[Body morphology affects the appearance](https://pubmed.ncbi.nlm.nih.gov/31052116/).

The plausibility limits are engineering safeguards. They cannot recognize
every unsupported input. A reduced raster with standard deviation below
eight gray levels makes both checks inconclusive. Neither score is a
probability.

## Development comparisons

The first rotation estimator applied the mask decoder to three heatmaps
and took a maximum over rows. It underestimated asymmetry. On the 28
positive validation images the median reference index was 0.322 and
the median estimate was 0.173. Lowering the cutoff was unstable when
excluding one validation group at a time. We kept 0.20 and tested two
changes on the same 38 validation images. The horizontal network preserves
more feature columns and learns which rows matter. The distance loss
penalizes error in the signed asymmetry directly.

| Rotation network | Distance loss | Seed | Horizontal error, px | Positives flagged | False alarms | Balanced accuracy |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Vertical maximum | No | 2401 | 3.26 | 11/28 | 2/10 | 59.6% |
| Vertical maximum | Yes | 2401 | 3.32 | 13/28 | 1/10 | 68.2% |
| Horizontal | No | 2401 | 1.58 | 20/28 | 1/10 | 80.7% |
| Horizontal | Yes | 2401 | 1.61 | 23/28 | 0/10 | 91.1% |
| Horizontal | No | 2402 | 1.90 | 20/28 | 1/10 | 80.7% |
| Horizontal | Yes | 2402 | 1.37 | 24/28 | 0/10 | 92.9% |

We chose the horizontal network with distance loss and retained the original
seed. These exploratory runs used a single reduction for normalization.
We refit both estimators with [staged reductions](models.md#bring-a-model-to-the-desktop)
to meet the original numerical tolerance. Changing floating-point arithmetic
also changes training trajectories. The validation sample is small, especially
the ten negatives, and was reused for model selection.

## Evaluation design

Use validation only to choose checkpoints and thresholds. For inspiration
and both controls, take the midpoint between distinct scores that maximizes
balanced accuracy, preferring similar sensitivity and specificity, then the
lower cutoff. If rounding lands on the lower score, use the upper score
to preserve the inclusive decision boundary. Rotation uses the fixed
reference threshold above.

The primary comparison is balanced accuracy against a ridge classifier on
a 16 × 16 grid of image means. A second control uses only the grid's outer
ring to investigate [shortcut learning](https://journals.plos.org/plosmedicine/article?id=10.1371/journal.pmed.1002683).
Both controls use training means and scales, a ridge penalty equal to the
number of training images and the same splits. A predictive border alone
cannot determine whether a model depends on a shortcut.

The [evaluator](../training/evaluate.py) compares PyTorch and Rust on each
file, then reports the Rust decisions. Sensitivity, specificity, their mean
and AUROC use decided images. Report all abstentions separately. Calculate
95% percentile intervals with 10,000 [cluster bootstrap](https://pubmed.ncbi.nlm.nih.gov/10845400/)
draws, seed 2401. Resample entire linked groups, using the same draws and
cases for the paired accuracy difference. Ignore draws missing either class.
When no decision is available for a class, keep the original counts and
report undefined rates and paired estimates as `null`. With no valid draws,
omit the interval by reporting `null`. Unrecognized sex labels form a
separate unknown group.
These intervals reflect sampling variation within these test sets. They
exclude variation from refitting, reference errors and site changes.

For a secondary check, compare both the provider labels and the model with
the strict majority of the supplied visual readings. Combine both rotation
directions before voting. Exclude tied panels from agreement and abstentions
from model agreement. This measures agreement on the same images. It cannot
establish reader equivalence or performance at another hospital.

Separately, compare the PyTorch model's internal estimates with the provided
anatomy. Compute soft Dice on 128-square mask activations against area-pooled
annotations, without smoothing. Average absolute horizontal error across
three landmarks per image on the 512-square raster. Use all annotated test
images and resample the same linked groups for confidence intervals.

## Frozen validation choices

| Check | Epoch | Selection metric | Cutoff | Positives flagged | False alarms | Balanced accuracy |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Low inspiration | 51 | 0.2760 mask loss | 0.10197007 | 11/12 | 1/15 | 92.5% |
| Rotation | 55 | 1.5893 px horizontal error | 0.20 | 24/28 | 0/10 | 92.9% |

Both checks covered their entire validation set. These estimates include
the effect of model selection. The inspiration threshold is stored in the
graph at FP32 precision.

## Internal test

We ran the frozen graph once on the two provider test sets. There were
no read, inference or parity failures and no abstentions for the scored
task in either set. Each image has a reference for its own task only.
All 10,000 resamples contained both classes. Parentheses give 95% intervals.

| Rust result | Low inspiration, 51 images | Rotation, 100 images |
| --- | ---: | ---: |
| Positive images flagged | 18/18 | 53/66 |
| False alarms | 6/33 | 0/34 |
| Sensitivity | 100% (see below) | 80.3% (69.2–90.3) |
| Specificity | 81.8% (65.6–96.3) | 100% (see below) |
| **Balanced accuracy** | **90.9% (82.8–98.1)** | **90.2% (84.6–95.2)** |
| AUROC | 0.944 (0.863–0.997) | 0.978 (0.953–0.995) |
| Whole-field ridge balanced accuracy | 78.3% (63.2–91.5) | 54.5% (43.5–65.0) |
| Border-only ridge balanced accuracy | 59.1% (42.4–73.4) | 61.7% (52.1–70.8) |
| Paired gain over whole-field ridge, percentage points | +12.6 (+0.9 to +26.4) | +35.7 (+24.8 to +46.7) |

The model missed 13 rotations. All six inspiration errors were false
alarms. Some signal remains in the borders, particularly for rotation.
Positioning, collimation, acquisition and site-specific cues may contribute.
These controls cannot rule out reliance on such cues.

**Zero observed errors.** Resampling cannot introduce unseen errors.
The bootstrap gave 100–100% for inspiration sensitivity and rotation
specificity and can understate uncertainty in balanced accuracy too.
As a post hoc check, count each linked group once and require every image
of the relevant class in that group to be correct. This gives 12/12 groups
for low-inspiration positives and 34/34 for rotation negatives. Assuming
independent groups, the two-sided 95% [exact binomial](https://nvlpubs.nist.gov/nistpubs/TechnicalNotes/NIST.TN.2119.pdf)
interval runs from `0.025^(1 / groups)` to 1. The lower bounds are **73.5%**
and **89.7%** for these group outcomes. Image-level sensitivity and
specificity have different denominators.

### Where the estimates differ

| Recorded sex | Images | True positives | Misses | True negatives | False alarms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Inspiration, female | 24 | 8 | 0 | 11 | 5 |
| Inspiration, male | 27 | 10 | 0 | 16 | 1 |
| Rotation, female | 57 | 33 | 8 | 16 | 0 |
| Rotation, male | 43 | 20 | 5 | 18 | 0 |

Inspiration specificity was 11/16 versus 16/17. Rotation sensitivity
was 33/41 versus 20/25. These are small, unadjusted image counts with
repeat participants. They cannot establish subgroup equivalence or the
cause of any gap. We have no cross-site, device or age-stratified estimates.

- **Visual readings.** For inspiration, the model agreed with the majority
  of nine technologists on 41/51 images. The provider label agreed on 47/51.
  All nine agreed on 33 images. For rotation, two of the 20-reader votes
  were tied. The model agreed with the majority on 83/98 images and the
  geometric label on 84/98. Only ten panels were unanimous. Agreement
  depends on how the target is defined.
- **Anatomy.** Mean lung soft Dice was 0.956 (0.952–0.959) and rib soft
  Dice was 0.605 (0.540–0.667). The thin ribs were harder to localize.
  Mean horizontal landmark error was 1.34 pixels (1.16–1.54). These are
  measurements of the PyTorch intermediates. The desktop shows only indices.

## Reproduction and offline inference

On an Apple M5 with 10 CPU cores and 24 GiB of memory, running macOS
27.0.1 arm64, two independent runs in separate environments used the same
seed and opposite task orders. Both produced identical training histories,
checkpoint files, validation records and the same [ONNX digest](../training/quality-v1.json).
Training and export ran with network access denied. A generated training
probe hit an assertion on the Metal backend, so both full runs used CPU.
The [current training setup](models.md#choose-a-training-device) uses a
different tensor layout on MPS. The measurements here apply to the reviewed run.

Rust and Python produced exactly the same input tensor digest on the four
generated fixtures, 72 [stress patterns](../training/probe.py) and every
test input. The worst absolute errors across six FP32 outputs were
0.00000221, 0.00000942, 0.00000626 and 0.00000579 for the fixtures,
patterns, inspiration test and rotation test respectively. All were below
0.0001. Decisions and abstentions matched for both outputs. Sensitivity,
specificity, balanced accuracy and AUROC changed by zero. The graph has no
probability outputs to calibrate.

| Batch one, FP32 CPU | Checkpoints or graph | Cold | Warm median | Warm p95 | Peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| PyTorch 2.16.0, four threads | 3,114,600 bytes | 38.13 ms | 22.12 ms | 25.61 ms | 549.9 MiB |
| RTen 0.28.0, one inference thread | 3,066,753 bytes | 22.27 ms | 19.29 ms | 19.87 ms | 54.5 MiB |

The [benchmark](models.md#bring-a-model-to-the-desktop) used a generated,
already decoded 2,788 × 2,446 image on the same Mac. Cold includes one
model load and first prediction. The 101 warm runs include preprocessing,
inference and decisions with a resident model. Strata verifies and reloads
the graph for each requested check. Times exclude process startup, image
decoding, rendering and UI scheduling. Peak resident memory covers the
entire benchmark process including libraries and fixture creation. It does
not measure total desktop memory.

## Limits on use

The app relies on the user to confirm an upright adult PA chest radiograph.
**A plausible index does not verify the input.** On 47 of 72 generated
non-radiograph patterns, at least one estimate passed its plausibility
limits. These patterns exercise software boundaries and do not estimate
performance on unsupported medical images.

Both cohorts come from one institution. The rotation set consists of
adult volunteers. The class mix, reference labels, framing and appearance
can differ in routine care. Other projections, pediatric cases, different
pixel pipelines and unfamiliar anatomy may give misleading results.
Neither cohort establishes sensitivity to exposure, blur, clipping or
other quality problems. These checks have no independent external or
clinical validation. Do not use them for diagnosis, image acceptance,
repeat exposure decisions or patient care.
