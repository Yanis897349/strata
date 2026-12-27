# Strata view v1

**Research only.** The [quality panel](viewer.md#image-quality) first asks
whether the original pixels resemble a chest radiograph. For likely chest
images it distinguishes frontal from lateral, then posteroanterior (PA)
from anteroposterior (AP). Only a likely PA can reach manual confirmation.
It cannot establish upright posture, age, orientation, diagnostic adequacy
or disease. An uncertain result carries no quality measurement.

**Main limitation.** The desktop model retained 98.90% of labeled PAs.
It offered confirmation on 0.29% of NIH APs but **4.53% of bedside APs
from Aachen**, missing the 2% target there. See the [held-out results](#held-out-results)
before interpreting the aggregate rates. A subsequent [external comparison](view-v2.md#external-results)
also found false PA offers on AP images from all five new AP sources.

## Why these decisions

- [Projection classification with CNNs](https://pubmed.ncbi.nlm.nih.gov/32615636/)
  is feasible on pixels. Published accuracy varies across collections. In
  [one external comparison](https://pubmed.ncbi.nlm.nih.gov/40408059/),
  a classifier for AP, PA and their left-right reversals trained only on
  NIH achieved 98.9% accuracy there and 87.8% on PadChest. This illustrates
  the risk of changing sites. Its four classes differ from Strata's.
- A [multi-institution study](https://pmc.ncbi.nlm.nih.gov/articles/PMC13035548/)
  evaluated anatomy and projection separately. Two radiologists checked
  the external projection labels. The authors also distinguished incomplete
  chest coverage. Here most references come from provider metadata. An
  apparent view match says nothing about whether both lungs are in frame.
- A forced three-way choice would label a wrist or a screenshot as some
  chest view. Use real non-chest radiographs, [outlier exposure](https://openreview.net/forum?id=HyxCxhRcY7)
  with generated textures, and [abstention](https://proceedings.mlr.press/v97/geifman19a.html).
  This covers only a sample of possible inputs. File eligibility still runs first.
- A single shared encoder with three conditional outputs can learn from
  partially labeled images. In particular, an Indiana frontal is evidence
  for chest and frontal, with **no PA/AP gradient**. Treating all frontals
  as PA would introduce false references.
- [Site and acquisition shortcuts](https://doi.org/10.1371/journal.pmed.1002683)
  can survive random image splits. Keep related images together, test on
  other collections, fit a border-only control and repeat a paired check
  with the corners hidden. A strong border control shows information is
  available there. It cannot prove which features the CNN uses.
- [Lightweight network design](https://openaccess.thecvf.com/content_ECCV_2018/papers/Ningning_Light-weight_CNN_Architecture_ECCV_2018_paper.pdf)
  calls for measurement on the target runtime. Compare two input resolutions
  with the same parameter count, seed, data order, augmentation, optimizer
  and training duration. Time the actual FP32 graph in the Rust CPU runtime.

The engineering targets set before fitting were at least 80% of PA images
reaching confirmation, at most 2% of AP and 1% each of lateral and other
images doing so, an export below 2 MiB and warm batch-one RTen p95 below
15 ms on the reference Mac. These operating targets have no clinical status.
Report the sources separately, including misses and abstentions.

## Cohort audit

See [source terms and attribution](datasets.md#data-used-for-view-v1) and
[training steps](models.md#train-a-view-candidate). Only image intensities
reach the model. The [readers](../training/view/sources.py) use identifiers
for grouping and NIH demographics for aggregate test slices.

- Preserve the NIH official test list. Reject any patient crossing that
  boundary. On development data use a fixed hash of patient ID for 80%
  training, 10% selection, 10% calibration buckets. Only training is capped
  to one examination per patient and projection, selected by filename hash.
- Use Indiana labels only for images on exactly one view list. Link all
  entries sharing a study or IM token, including conflicting and unlisted
  images, before hashing groups into 60%
  training, 10% selection, 10% calibration and 20% test buckets. These are
  conservative study groups, with no verified patient key.
- FracAtlas has no reliable patient key. Keep it entirely on the training
  side. Omit provider validation and test IDs, ambiguous filenames and JPEGs
  without an end marker. Take one image per Graz patient and split
  those patients between selection and calibration. Hold back all other sites.
- The original quality collections share subjects. Exclude the STRAIGHT
  training participant with a rejected PNG profile and apply the
  [joint quality audit](quality-v1.md#cohort-audit) to accepted rasters.
  Only surviving training or validation images can enter the transfer check.
- The [view audit](../training/view/cohort.py) links subject groups,
  exact 512-square rasters and pairs with Pearson correlation above 0.99
  on 16-square block means. Take the transitive closure. Test takes priority,
  followed by calibration, selection and training. Remove repeated development
  rasters and low-contrast development examples. Keep the full test denominator.
  Correlation may miss near copies or group different people together.

**Native** means the original file satisfies Strata's input rules. A
**conversion** is an offline research proxy from a pinned source. Decode
JPEG or PNG, convert to grayscale, map unsigned 16-bit values linearly
between the image extrema when needed, and bilinearly resize to 512 square.
The private probe receives a grayscale PNG of that raster. This does not
add desktop support for the original encoding, geometry or precision.

The [research reader](../training/view/raster.py) checks the full PNG
presentation even for images requiring conversion. In FracAtlas, 33 JPEGs
had data after a complete frame. The audit uses those frames only to link
32 clean duplicates and excludes all copies from training. It stops if a
trailing copy has no clean match. Another 25 training negatives have a
non-default EXIF orientation. Only these non-chest targets use the stored
orientation. No projection label or evaluation input gets that exception.

### Observed split

| Reference | Train | Select | Calibrate | Test |
| --- | ---: | ---: | ---: | ---: |
| PA | 21,111 | 5,395 | 5,476 | 11,871 |
| AP | 6,319 | 2,794 | 2,976 | 18,078 |
| Lateral | 2,281 | 291 | 390 | 874 |
| Other anatomy | 3,765 | 777 | 722 | 903 |
| Frontal, PA/AP unknown | 2,390 | 306 | 402 | 716 |
| Chest, view unknown | 0 | 0 | 0 | 353 |
| **Images** | **35,866** | **9,563** | **9,966** | **32,795** |
| Linked groups | 27,788 | 3,725 | 3,700 | 5,864 |

After source-specific selection, 88,295 images entered the joint audit.
One NIH training AP had an unsupported PNG text profile. Among the remaining
rasters there were 123 exact repeats and 292 highly correlated pairs, including
three pairs spanning splits. Group isolation and deduplication removed 102
development images, and low contrast removed two more. A low-contrast test
AP counts as an abstention. All 26,421 native test images and 6,374 research
conversions remain in the denominators. Groups are resampling units. The
number of unique patients is unknown.

Of 7,470 Indiana images, 3,818 appeared only on the frontal list and 3,644
only on the lateral list. Four conflicting and four unmatched images
contributed no labels. The Thai transfer subsets come from the separate
quality development splits. They test transfer of the view model and
cannot establish independent end-to-end quality performance.

## Model and selection

The [classifier](../training/view/model.py) starts from random weights.
Average-pool the common 512-square input by four, then optionally by two.
Standardize each field by its own mean and `sqrt(variance + 0.0001)`.
Five blocks of two 3 × 3 convolutions, batch normalization and ReLU use
12, 20, 32, 48 and 80 channels. The first convolution in each block halves
the dimensions. Average-pool the larger candidate's final feature map to
the same 2 × 2 grid. One linear layer gives three logits. Each network has
150,591 trainable parameters. The convolutions and linear layer cost
4.79 million multiply-accumulates at 64 and 19.17 million at 128. These
counts omit pooling, preprocessing, normalization and activations.

The reviewed run used seed 3097, four CPU threads, 30 epochs, batches of 96
and AdamW with cosine decay from 0.002 and weight decay 0.005. Training
alone applies horizontal flips, small rotations, translations, scaling,
gamma changes, noise and random corner masks. Add 2,240 generated negatives
at four scales.
Balance positive and negative binary log losses within each batch and mask
unknown targets. Weight chest and frontal at 25% each and PA at 50%.

Choose the first minimum selection loss for each candidate and then the
lower loss, preferring the smaller resolution on ties. On a separate
calibration split, fit [temperature scaling](https://proceedings.mlr.press/v70/guo17a.html)
independently for each known target. Search 0.5 through 4 in steps of 0.025
for minimum unweighted log loss. Report Brier score and expected calibration
error in ten equal-width bins. The scores depend on this sample mix.
[Calibration can change at a new site](https://proceedings.neurips.cc/paper/2019/hash/8558cb408c1d76621371888657d2eb1d-Abstract.html).
The viewer reports a likely view or abstains. It does not display a
percentage as assurance about an individual image.

A chest score at most 0.10 indicates other anatomy or input. Require at
least 0.95 to continue. A frontal score at most 0.10 indicates lateral.
Require at least 0.90 for projection. A PA score at most 0.20 indicates AP.
For PA use the lowest [candidate cutoff](../training/view/scoring.py) from
0.80 through 0.999 admitting at most 1% of calibration AP images. Any gap
means uncertain. No child score can reverse a parent rejection. The
[contract](../training/view-v1.json) fixes the thresholds and export together.

### How to read the evaluation

- The primary event is **offering PA confirmation**. Divide by all images
  with that reference, including upstream rejections and abstentions. High
  PA retention and low AP, lateral and other admission rates are desirable.
  An AP stopped as uncertain is a successful rejection for this purpose,
  but it is still a missed AP classification.
- Score chest on every image, frontal versus lateral only where known,
  and PA versus AP only on labeled frontals. Each stage counts earlier
  rejections as abstentions. Report the complete terminal decisions so a
  model that rejects everything cannot look useful.
- Compute image-level rates and [95% percentile intervals](../training/view/scoring.py)
  from 10,000 bootstrap draws of whole linked groups, with replacement
  and seed 2401. A single group or no variation gives no interval. Zero
  observed errors cannot establish zero risk. This procedure cannot
  capture systematic label errors or uncertainty about a new site.
- [Stress the fixed decision](../training/view/publish.py) on calibration
  data only. Zero a 21 × 21 patch in each corner of the pooled 128 × 128
  fields and count changed decisions. Also take the reference PAs that
  reached confirmation, rotate the fields 90° clockwise or 180°, or mirror
  them left to right, and count how many would still pass. These transforms
  change presentation while preserving the original projection.
- Separately [force a PA/AP choice](../training/view/controls.py) on all
  usable NIH test images. Fit two ridge classifiers on training-set
  16 × 16 block means, using either all 256 cells or just the outer 60.
  Choose a threshold for each control and the CNN's PA score that maximizes
  calibration balanced accuracy. These comparisons measure discrimination.
  The desktop always applies the full decision rules above.

## Development results

| Model | Selected epoch | Selection loss | Last epoch loss |
| --- | ---: | ---: | ---: |
| 64 × 64 | 21 | 0.027203 | 0.039296 |
| 128 × 128 | 10 | 0.024768 | 0.032494 |

Both columns of losses are on the selection split. **128 × 128 at epoch
10** won the prespecified comparison. The two 30-epoch fits took 11 and
24 minutes on the reference Mac. Background work differed, so use these
times for planning only. Repeating one seed checks replayability. It
cannot establish how much the ranking would vary across seeds.

| Output | Temperature | Calibration examples | Log loss before | Log loss after |
| --- | ---: | ---: | ---: | ---: |
| Chest | 1.275 | 9,966 | 0.009098 | 0.008686 |
| Frontal | 1.625 | 9,244 | 0.010843 | 0.008581 |
| PA | 0.925 | 8,452 | 0.027574 | 0.027323 |

The first PA threshold, **0.80**, already met the calibration AP budget.
The screen offered confirmation for 5,420 of 5,476 PAs (98.98%), 18 of
2,976 APs (0.60%), none of 390 laterals and none of 722 wrists. It also
offered confirmation for 363 of the 402 Indiana frontals, for which PA/AP
correctness is unknown. In total it abstained on 178 images. These rates
describe the same data used for calibration.

Masking corners changed 112 of 9,966 terminal decisions (1.12%). It left
5,419 PAs and 19 APs above the PA cutoff after both earlier gates. Among
the 5,420 originally admitted PAs, zero still passed after a clockwise
quarter turn, 491 (9.06%) after a half turn and 5,400 (99.63%) after
mirroring. A mirror preserves the PA label during training. The model
cannot verify laterality or original orientation.

## Held-out results

We froze the model and cutoffs before evaluating 32,795 images once. The
following rates use the Rust decisions. The final column measures how
often the user could choose to run quality checks. A dash means there
is no reference to judge whether offering PA confirmation was correct.

| Collection | Reference | Total | PA | AP | Lateral | Other | Unsure | Called PA (95% interval) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| NIH | PA | 11,096 | 10,973 | 28 | 10 | 0 | 85 | 98.89% (98.66%–99.11%) |
| NIH | AP | 14,500 | 42 | 13,868 | 8 | 30 | 552 | 0.29% (0.20%–0.38%) |
| Indiana | Lateral | 680 | 0 | 0 | 634 | 5 | 41 | 0.00% |
| Indiana | Frontal | 716 | 632 | 66 | 0 | 1 | 17 | — |
| Tomsk | PA | 201 | 195 | 1 | 3 | 0 | 2 | 97.01% (94.50%–99.01%) |
| Tomsk | Lateral | 194 | 0 | 0 | 190 | 0 | 4 | 0.00% |
| Aachen | AP | 3,578 | 162 | 2,869 | 0 | 15 | 532 | **4.53% (3.64%–5.48%)** |
| Thai rotation | PA | 422 | 422 | 0 | 0 | 0 | 0 | 100.00% |
| Thai inspiration | PA | 152 | 150 | 1 | 0 | 0 | 1 | 98.68% (96.58%–100.00%) |
| Anatomy | Other | 903 | 0 | 0 | 1 | 704 | 198 | 0.00% |
| Anatomy | Chest | 353 | 35 | 90 | 1 | 29 | 198 | — |

### Confirmation and recognition

| Reference | Exact match | Unsure | Offered PA confirmation | Rate (95% interval) | Target |
| --- | ---: | ---: | ---: | ---: | ---: |
| PA | 98.90% | 0.74% | 11,740 / 11,871 | 98.90% (98.67%–99.11%) | ≥80% |
| AP | 92.58% | 6.00% | 204 / 18,078 | 1.13% (0.92%–1.36%) | ≤2% |
| Lateral | 94.28% | 5.15% | 0 / 874 | 0.00% | ≤1% |
| Other anatomy | 77.96% | 21.93% | 0 / 903 | 0.00% | ≤1% |

On the 31,726 images with a complete reference, 30,005 decisions matched
(94.58%), 306 differed and 1,415 were uncertain. Among the 30,311 images
with a definite prediction, 98.99% matched. This last percentage leaves
out abstentions. Neither measure estimates accuracy in a different case mix.

The pooled confirmation rates meet the numerical targets, but the
**external AP result does not**. In the first Aachen test shard, 112 of
779 groups had at least one AP admitted. The [acquisition protocol](https://doi.org/10.1038/s41597-026-07271-7)
specifies mobile AP imaging. No independent expert re-read these images
for Strata. The observed difference cannot isolate the effects of site,
patient population, positioning, pixel processing or reference errors.

At the first decision, the model recognized 31,312 of 31,892 chest images
(98.18%), called 80 other and abstained on 500. The anatomy collection
alone illustrates the limits of that aggregate. Of 353 chest images it
recognized 228, called 29 other and abstained on 96. Later decisions could
still abstain. Of 903 non-chest images, five passed the chest threshold,
704 were recognized as other and 194 were uncertain at that stage. Only
one received a specific view, incorrectly labeled lateral.

### Native inputs and subgroups

Among native inputs, 11,723 of 11,852 PAs reached confirmation (98.91%),
as did 41 of 14,461 APs (0.28%) and zero of 108 laterals. All native APs
came from NIH. All 903 non-chest radiographs and all Aachen images were
research conversions. The original files in those collections could not
enter the desktop model. Evidence for native negatives and multi-site
native APs is missing.

In the NIH metadata, 10,694 of 10,789 adult PAs and 278 of 306 pediatric
PAs reached confirmation. AP admissions were 32 of 13,752 for adults
and 10 of 745 for patients reported under 18. Four images had unknown
age. By recorded sex, AP admissions were 20 of 5,840 for females and 22
of 8,660 for males. These are descriptive slices of repeated examinations.
The model does not determine age or restrict itself to adults.

### Shortcut and calibration checks

The forced-choice comparison covers 25,595 usable NIH frontals. It
excludes the one low-contrast input and bypasses the chest, frontal and
uncertainty rules. The border result shows that even coarse peripheral
intensities hold substantial projection information.

| PA versus AP | Balanced accuracy | AUROC |
| --- | ---: | ---: |
| Border ridge | 74.00% | 0.84589 |
| Full-field ridge | 81.85% | 0.91361 |
| CNN PA score | 99.39% | 0.99888 |

Temperature scaling optimized log loss. It slightly worsened both Brier
score and expected calibration error (ECE) for chest and frontal on the
calibration split. Before and after refer to that split. Test scores use
the final temperatures on all usable images with the applicable reference.
Each row excludes the one low-contrast AP.

| Output | Brier before | Brier after | Test Brier | ECE before | ECE after | Test ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Chest | 0.00204 | 0.00207 | 0.00574 | 0.00162 | 0.00216 | 0.00494 |
| Frontal | 0.00177 | 0.00181 | 0.00240 | 0.00223 | 0.00284 | 0.00580 |
| PA | 0.00559 | 0.00554 | 0.01318 | 0.00438 | 0.00336 | 0.01544 |

## Reproduction and deployment

We used an Apple M5 with ten CPU cores, 24 GiB of memory and macOS 27.0.1
arm64. After acquisition, the audits, fits and exports ran with networking
blocked. The [second run](models.md#train-a-view-candidate) reused the pinned
archives, repeated preprocessing and trained from scratch in a fresh
Python 3.14.7 environment. The split files, audit, both training records
and checkpoints, calibration record and ONNX export matched byte for byte.
Only the first run proceeded to held-out evaluation.

We repeated the experiment offline three more times. The first used
stricter image readers and resumed the interrupted 128 × 128 fit from
its first saved epoch. We ran the other two CPU reproductions before
and after adopting [verified archive readers](models.md#data-handling).
Each reproduced all four split files, both 30-epoch histories, both
checkpoints, calibration and the ONNX bytes. Source hashes and the records
containing them changed. For the final two runs the
[verifier](models.md#verify-a-view-run) also checked that the recorded
device and precision matched the original CPU FP32 setup. It accepted
the reproductions for generated checks and blocked another held-out
evaluation.

The 608,530-byte export has one FP32 input and three FP32 scores. The
[local runtime](../core/src/quality/runtime.rs) checks the compiled digest
and loads a self-contained graph on demand. The desktop never imports
PyTorch or downloads model files. The weights stay private under the
[research terms](datasets.md#data-used-for-view-v1).

On four generated fixtures and 72 stress patterns, the [Rust and Python
comparison](models.md#bring-a-model-to-the-desktop) found identical inputs
and decisions. The maximum absolute score errors were 0.00000018 and
0.00000215 respectively. On the same 72 patterns, [quality v1 alone](quality-v1.md#limits-on-use)
produced at least one measurement 47 times. The new screen classified 60
as other and abstained on 12. **None reached PA confirmation.** These
generated patterns do not establish rejection rates on photographs,
screenshots or other medical imaging modalities.

In a separate check after freezing, we drew a simplified chest using
ovals and curved bands. All 32 [simulations](models.md#exercise-confirmation-without-a-study)
with noise seeds 2401 through 2432 reached PA confirmation. These are
variations of one construction, outside the held-out counts. The screen
recognizes appearance and cannot establish that a file is a radiograph.

The two implementations agreed on all 32,795 held-out outcomes, including
the low-contrast refusal. The remaining 32,794 inputs matched exactly after
preprocessing. Maximum absolute score error was 0.00000155, below the
0.0001 tolerance. The largest change in a test Brier score or ECE was
less than 0.000000015.

| Batch one, FP32 CPU | File | Cold | Warm median | Warm p95 | Peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| PyTorch 2.16.0, four threads | 625,001 bytes | 21.50 ms | 12.97 ms | 15.76 ms | 579.1 MiB |
| RTen 0.28.0, one inference thread | 608,530 bytes | 3.24 ms | 2.57 ms | 2.62 ms | 39.8 MiB |

The [benchmark](models.md#train-a-view-candidate) starts with a decoded,
generated 2,788 × 2,446 image. Cold includes loading the checkpoint or
export and the first prediction. The 101 warm trials include reduction,
normalization, inference and the decision. Peak resident memory covers
the benchmark process, including the fixture and libraries. The table
shows the first run. Across five RTen runs warm p95 was 2.62–2.80 ms.
The desktop verifies and loads the graph on each new screen, so cold
timing is closer to the work it performs. These times exclude decoding,
UI scheduling and rendering.

## Limits on use

Use this as a research filter. A PA prediction cannot authorize automatic
quality measurement. Verify the projection, posture, adult population and
orientation independently. If unsure, close the panel. Do not use the
screen for diagnosis, image acceptance, repeat exposure decisions or
patient care.

For a future model, prioritize training examples from multiple sites that
include both portable AP and upright PA. Add native non-chest radiographs,
incomplete chest images and other modalities. Reserve new sites with
independently reviewed labels for testing. The results here informed
those priorities, so these images cannot serve as a fresh independent
test of that next model.
