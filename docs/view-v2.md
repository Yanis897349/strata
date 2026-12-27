# Strata View v2

**Release withheld.** On 11,416 images from new sources, v2 cut false PA
offers on anteroposterior (AP) views from 306 to 8. On posteroanterior
(PA) views it lost 3,549 offers and gained only four. It missed the 80%
PA floor at four sources and the 1% lateral ceiling in one. The
[CPU export](#reproduction-and-cpu-verification) met the engineering
limits. Strata continues to use [view v1](view-v1.md). Both models
can offer confirmation for the wrong view.

The table counts images that reached **PA confirmation**. Higher is better
only on the PA row. Intervals use [linked groups](#evaluation-protocol).
The [per-source results](#external-results) determine eligibility.

| Reference and target | Images | V1 offers (95% interval) | V2 offers (95% interval) | Paired change in percentage points (95% interval) |
| --- | ---: | ---: | ---: | ---: |
| AP ≤2% | 2,588 | 306 · 11.82% (10.38 to 13.38) | 8 · 0.31% (0.11 to 0.57) | −11.51 (−13.03 to −10.08) |
| PA ≥80% | 8,252 | 8,148 · 98.74% (98.49 to 98.98) | 4,603 · 55.78% (54.69 to 56.84) | −42.96 (−44.05 to −41.88) |
| Lateral ≤1% | 71 | 4 · 5.63% (1.32 to 11.48) | 2 · 2.82% (0.00 to 6.94) | −2.82 (−7.46 to +0.00) |
| Other ≤1% | 474 | 6 · 1.27% (0.40 to 2.39) | 0 · 0.00% | −1.27 (−2.39 to −0.40) |

See the [training experiments](view-v2-experiments.md) for the research
review, controlled comparisons and sensitivity checks. The
[historical results](#historical-regression) and [proposed next study](#decision-and-next-experiment)
are separate from the external comparison.

## What the experiment tests

View screening determines whether Strata offers the user a chance to confirm
a posteroanterior (PA) image before running separate quality estimators. An
anteroposterior (AP) image incorrectly offered that option is a failure even
if the user could notice the error. An abstention on PA is also a failure
to retain that image. We count both, alongside exact recognition of AP,
lateral and other inputs. The screen cannot establish age, orientation,
upright posture, field coverage, technical adequacy or disease.

[View v1](view-v1.md#held-out-results) retained 98.90% of reference PAs.
Its 1.13% overall AP admission rate concealed 4.53% on Aachen bedside APs.
We used that observation to design v2, so the entire historical test set
serves as a regression check. The primary comparison uses new institutions.

### Frozen candidate

In the final development round we trained four 150,591-parameter
classifiers from scratch on Apple Silicon with PyTorch MPS. The
[selected model](view-v2-experiments.md#selection-on-pa-retention)
uses the same 128-square network for four presentations of the image.
It learned from two versions of each training example, with a penalty
for disagreeing about known labels. We chose epoch 19. On calibration
patients, the [PA cutoff](view-v2-experiments.md#calibration-and-threshold-controls)
of 0.9929 retained 84.46% of PA images and admitted 4/2,976 NIH and
0/2,509 Aachen APs. The other five thresholds are unchanged from v1.

## Release criteria

Apply the [existing engineering targets](view-v1.md#why-these-decisions)
to each observed source and reference, including small strata. Require
at least 80% of PA and at most 2% of AP, 1% of lateral and 1% of other
images to be called PA. Compare integer counts before rounding. A pooled
success cannot cancel a local miss. Missing reference classes are untested.
Require a self-contained FP32 graph smaller than 2 MiB and single-thread
RTen batch-one warm p95 below 15 ms on the reference Mac.

Before a desktop change, independently reproduce the audit, fits and
export. Compare every usable tensor byte for byte, all three probabilities
to absolute tolerance 0.0001, and every terminal decision exactly. Both
readers must reject the same low-contrast images. The same limits apply
to both models. Performance targets are engineering choices for research,
with no clinical status.

## Cohorts

See [sources, attribution and terms](datasets.md#data-used-for-view-v2).
All acquisitions were public research releases. The private run used
encrypted local storage. Acquisition and computation were separate.
The only model input was image intensity. We supplied no separate
identifiers, demographics, reports, site codes or projection metadata.
Markings within the pixels can still reveal the source or acquisition.

### Development and historical regression

Keep the [v1 split](view-v1.md#cohort-audit), including NIH's official
test list. Add the following sources before the joint duplicate audit.

- **Aachen.** Scan 22,314 bedside AP images in the first six 512-pixel
  training shards. None of their 4,886 patient keys occurred in the
  original test shard. Hash patients into 80/10/10 buckets. In training
  keep the smallest image hash per patient across all six shards. Keep
  all 1,841 selection exams from 476 patients and 2,509 calibration exams
  from 529 patients. The original 3,578 test images now measure within-site
  transfer to different patients.
- **Shenzhen.** Use the adult PA acquisition protocol as a weak training
  reference. Of 662 cases, 607 met the explicit adult age rule. Exclude
  28 pediatric cases and 27 without a qualifying age. The 601 indexed
  PNG files included 307 descending and 294 ascending grayscale palettes.
  Resolve the palette before resizing. Six more had identical RGB channels.
  Group by release key and keep the entire collection on the training side.

| Reference | Train | Select | Calibrate | Regression |
| --- | ---: | ---: | ---: | ---: |
| PA | 21,718 | 5,395 | 5,476 | 11,871 |
| AP | 10,200 | 4,635 | 5,485 | 18,078 |
| Lateral | 2,281 | 291 | 390 | 874 |
| Other | 3,765 | 777 | 722 | 903 |
| Frontal, projection unknown | 2,390 | 306 | 402 | 716 |
| Chest, view unknown | 0 | 0 | 0 | 353 |
| **Images** | **40,354** | **11,404** | **12,475** | **32,795** |
| Linked groups | 32,276 | 4,201 | 4,229 | 5,864 |

The [joint audit](../training/view/cohort.py) found 123 exact repeats
and 292 highly correlated pairs, including three across partitions.
The same 105 images as in v1 were excluded, including one unsupported
PNG, 102 linked or repeated images and two low-contrast images.
Only NIH contributes both PA and AP to development. The supplemental
sites therefore cannot rule out a model learning the site instead of
the projection.

### Independent sources

The new [IDC streams](../training/view2/releases.py) come from COVID-19
collections. Take every CR/DX instance in Arkansas and RICORD. At Stony
Brook choose one chest series per patient by hash before accessing view
labels. Also take all 393 abdomen images from 86 patients and retain any
links to the chest exams. This limits the influence of frequent bedside
imaging while testing whether the screen rejects nearby anatomy.

Use the normalized body region from the index. Exclude one unassigned
instance each from Arkansas and RICORD. Count abdomen and pelvis as other
even when the beam direction is AP. For chest images use explicit AP, PA
and lateral view tags. Missing or unfamiliar views supervise chest only.
RICORD describes four sites. Its public grouping keys distinguish three
strata, which we call A, B and C. A stratum can contain more than one
hospital. Treat them separately without inferring identities.

For these [research conversions](../training/view2/dicom.py), authenticate
the ordered collection and recheck the exact bytes sent to the decoder.
Verify the subject and series against the index. Reject explicit conflicts
between recognized body regions. The raw tag often uses a different
spelling or an unsupported value. Require the matching CR or presentation
DX storage class, single-frame unsigned grayscale and identity rescaling.
Check every window pair and use the first linear window. If no window is
present, clamp indices into the first [VOI lookup table](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.11.2.html)
before reducing precision. [DX](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.8.11.3.html)
specializes the entry depth to 10–16 bits. In the pinned bundles, 75
[CR](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_A.2.3.html)
objects used 12-bit entries outside the general 8- or 16-bit rule. We
preserved the study conversion for these objects as a research exception.

Round to 8 bits, apply polarity once and resample bilinearly to 512 square. The probe
reads a lossless grayscale PNG of the result. This does not establish
desktop DICOM compatibility or validate the original rendering.

For [CRADI](https://zenodo.org/records/5493595), the provider describes
one PA per case. Its [study](https://doi.org/10.1038/s43856-021-00043-x)
and release table describe three external groups totaling 9,930 cases.
The actual ZIP has 10,440 unique PNGs. All joined to the workbook by
release key. The only grouping column is `folder`. Interpreting it as
the documented source code gives the following discrepancies.

| Code | Published source | Listed | In test ZIP | Used |
| --- | --- | ---: | ---: | ---: |
| 0 | First hospital, training | 74,082 | 2,299 | 0 |
| 1 | Second hospital, inpatients and outpatients | 5,996 | 2,136 | 2,136 |
| 2 | Second hospital, screening | 2,130 | 6,005 | 6,005 |
| 3 | Community clinics | 1,804 | 0 | 0 |

Exclude code zero, which may belong to the provider's training data.
Codes one and two nearly reverse the published sizes. Report the 8,141
retained images as a single Shanghai source. Hospital assignment,
subgroup and patient independence are uncertain. Do not claim a
community clinic test.

These references come from protocols and metadata. No independent
radiologist adjudicated the labels for Strata. The comparison estimates agreement
with those references. It cannot separate a wrong tag from a model error.

### Audit before external inference

| Source | PA | AP | Lateral | Other | Chest only | All |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Arkansas | 6 | 216 | 6 | 5 | 28 | 261 |
| Stony Brook | 4 | 1,360 | 1 | 393 | 0 | 1,758 |
| RICORD A | 9 | 615 | 15 | 0 | 3 | 642 |
| RICORD B | 0 | 76 | 0 | 0 | 0 | 76 |
| RICORD C | 92 | 321 | 49 | 76 | 0 | 538 |
| Shanghai | 8,141 | 0 | 0 | 0 | 0 | 8,141 |
| **All** | **8,252** | **2,588** | **71** | **474** | **31** | **11,416** |

The [external audit](../training/view2/external.py) checked 11,415
decodable images against all 97,028 prior images. No pooled field matched
exactly or exceeded 0.99 Pearson correlation on 16-square block means
across streams. Within the new sample, subject keys, exact matches and
87 highly correlated pairs yielded 9,918 linked groups. Different releases
have no common patient index. Similarity screening cannot prove patient
independence or detect every duplicate.

The sample includes 8,110 viewer-eligible PNGs as supplied, all from
Shanghai, and 3,305 research conversions. The provider had already
converted and resized the Shanghai images to 8 bits. Native here refers
only to Strata accepting the released file unchanged. One more Shanghai
PNG exceeded the viewer's dimension limit. We kept its file digest and
counted it in the PA denominator without decoding pixels for correlation
or inference. There were no low-contrast exclusions in the new sample.
We could not test AP, lateral or non-chest performance on native PNGs
from the new sites. Only 111 of 8,252 nominal PAs come from sources that
also supply APs.

After tightening the archive readers and DICOM checks, we repeated the
input audit offline in a directory without models. The full stream digest,
source counts, correlated pairs and group assignments matched the original.
The [report verifier](models.md#verify-the-sealed-comparison) also checked
the original report against both complete model contracts. Neither check
ran inference.

## Evaluation protocol

Compare the frozen models on **identical new images**. Use v2 alone on
the original regression stream and compare those counts to the archived
v1 results. Verify the earlier development fields and targets against
the original run before scoring. Recheck each stream's order, references,
group file and digest before publishing the [aggregate report](../training/view2/testing.py).
Once sealed, [check the report](models.md#verify-the-sealed-comparison)
without repeating inference.

Count PA offers on the original denominator, including upstream refusals.
Separate a reader rejection from a model abstention. Count exact terminal
decisions only where all labels are known. Score each head on usable
images with a reference for it. Measure conditional Brier scores and
ten-bin expected calibration error (ECE). A PA-head AUROC uses usable
AP and PA images before thresholding, even if an earlier stage stopped.
It does not measure the number of incorrect offers.

Estimate [paired changes](../training/view2/comparison.py) as v2 minus
v1 in percentage points. Sample whole linked groups with replacement,
keeping both outcomes together, for 10,000 draws with seed 2401. Report
the 2.5th and 97.5th percentiles. A single group or no variation cannot
give an informative bootstrap interval. Even zero observed failures
in 100 independent cases is compatible with a failure probability near
3% at a [one-sided 95% limit](https://jhanley.biostat.mcgill.ca/Reprints/If_Nothing_Goes_1983.pdf).
These descriptive intervals do not account for hospital selection,
systematic reference errors or multiple comparisons.

## External results

We ran the [frozen comparison](../training/view2/evaluation.json) once.
The table counts PA offers on the same images, with **missed targets**
in bold. The two exclusive counts show how often only one model made
the offer. Differences are percentage points (pp). A missing interval
means the bootstrap could not estimate variation. Empty source and
reference combinations are omitted.

| Source | Reference | Images | V1 | V2 | V1 only / v2 only | Change in pp (95% interval) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Arkansas | AP | 216 | **56 (25.93%)** | 0 (0.00%) | 56 / 0 | −25.93 (−33.18 to −18.59) |
| Arkansas | PA | 6 | 5 (83.33%) | **1 (16.67%)** | 4 / 0 | −66.67 (−100.00 to −14.29) |
| Arkansas | Lateral | 6 | 0 (0.00%) | 0 (0.00%) | 0 / 0 | +0.00 |
| Arkansas | Other | 5 | 0 (0.00%) | 0 (0.00%) | 0 / 0 | +0.00 |
| Stony Brook | AP | 1,360 | **68 (5.00%)** | 1 (0.07%) | 67 / 0 | −4.93 (−6.10 to −3.82) |
| Stony Brook | PA | 4 | **3 (75.00%)** | **2 (50.00%)** | 1 / 0 | −25.00 (−75.00 to +0.00) |
| Stony Brook | Lateral | 1 | 0 (0.00%) | 0 (0.00%) | 0 / 0 | +0.00 |
| Stony Brook | Other | 393 | 2 (0.51%) | 0 (0.00%) | 2 / 0 | −0.51 (−1.29 to +0.00) |
| RICORD A | AP | 615 | **148 (24.07%)** | 5 (0.81%) | 143 / 0 | −23.25 (−29.98 to −18.36) |
| RICORD A | PA | 9 | 9 (100.00%) | 9 (100.00%) | 0 / 0 | +0.00 |
| RICORD A | Lateral | 15 | 0 (0.00%) | 0 (0.00%) | 0 / 0 | +0.00 |
| RICORD B | AP | 76 | **7 (9.21%)** | 0 (0.00%) | 7 / 0 | −9.21 (−15.00 to −4.12) |
| RICORD C | AP | 321 | **27 (8.41%)** | 2 (0.62%) | 25 / 0 | −7.79 (−11.41 to −4.70) |
| RICORD C | PA | 92 | **71 (77.17%)** | **56 (60.87%)** | 15 / 0 | −16.30 (−24.42 to −9.09) |
| RICORD C | Lateral | 49 | **4 (8.16%)** | **2 (4.08%)** | 2 / 0 | −4.08 (−10.87 to +0.00) |
| RICORD C | Other | 76 | **4 (5.26%)** | 0 (0.00%) | 4 / 0 | −5.26 (−10.96 to −1.22) |
| Shanghai | PA | 8,141 | 8,060 (99.01%) | **4,535 (55.71%)** | 3,529 / 4 | −43.30 (−44.38 to −42.22) |

V2 met the 2% AP limit at all five sources with AP references. V1 missed it
at all five. The eight AP images that reached confirmation with v2 also
reached it with v1. The number of linked groups with at least one such
offer fell from 244 to 7 of 1,757. Two of 55 groups with laterals still
had a false offer. Both were in RICORD C, where four of the 49 laterals
got through v2's frontal decision. Two then got through its PA decision.

**Where PA retention failed.** V2 accepted 8,134 of 8,141 Shanghai
images as chest and 8,129 as frontal. Of those, it called 4,535 PA,
16 AP and left 3,578 undecided at the last step. The high cutoff costs
coverage even after both earlier stages succeed. On the 8,110 native
PNGs, v1 retained 8,039 (99.12%) and v2 retained 4,521 (55.75%). On the
30 converted Shanghai images those counts were 21 and 14 respectively.
Both readers rejected the remaining oversized image.

Outside Shanghai, PA retention fell from 88/111 (79.28%) to 68/111
(61.26%). In RICORD C, v2 lost 15 PA offers and removed 25 false AP
offers. The Arkansas and Stony Brook PA estimates each depend on six
or fewer images. There is little evidence about PAs at those sites.

### How often did a group have at least one false offer?

Some people had many AP exposures. From the sealed counts, give each
linked group one vote and count any PA offer on its APs as an event.
The last column is a one-sided [exact binomial limit](https://itl.nist.gov/div898/software/dataplot/refman2/auxillar/exacbino.htm)
for v2, assuming independently sampled groups within each source.
The original release rule still applies per image.

| AP source | Groups | Groups with an offer, v1 | Groups with an offer, v2 | V2 upper 95% limit |
| --- | ---: | ---: | ---: | ---: |
| Arkansas | 98 | 37 (37.76%) | 0 (0.00%) | 3.01% |
| Stony Brook | 1,360 | 68 (5.00%) | 1 (0.07%) | 0.35% |
| RICORD A | 165 | 113 (68.48%) | 4 (2.42%) | 5.46% |
| RICORD B | 18 | 7 (38.89%) | 0 (0.00%) | 15.33% |
| RICORD C | 116 | 19 (16.38%) | 2 (1.72%) | 5.33% |

In RICORD B, 76 AP images represented only 18 linked groups. Observing
zero errors there gives little precision. In RICORD A, five false offers
on 615 APs affected four of 165 groups. The chance of at least one
offer depends on how many exams a group contains. Patient linkage is
imperfect and the limits do not adjust for comparisons across sites.

### Recognition on new sources

| Reference | Version | PA | AP | Lateral | Other | No call | Exact |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PA | v1 | 8,148 | 2 | 15 | 3 | 84 | 98.74% |
| PA | v2 | 4,603 | 17 | 17 | 3 | 3,612 | 55.78% |
| AP | v1 | 306 | 1,188 | 3 | 377 | 714 | 45.90% |
| AP | v2 | 8 | 2,025 | 4 | 75 | 476 | 78.25% |
| Lateral | v1 | 4 | 0 | 58 | 3 | 6 | 81.69% |
| Lateral | v2 | 2 | 1 | 62 | 2 | 4 | 87.32% |
| Other | v1 | 6 | 63 | 0 | 280 | 125 | 59.07% |
| Other | v2 | 0 | 89 | 2 | 211 | 172 | 44.51% |
| Chest only | v1 | 8 | 16 | 1 | 1 | 5 | — |
| Chest only | v2 | 1 | 23 | 1 | 0 | 6 | — |

Only 11,385 images have complete references. The no-call column combines
abstention and reader rejection. Across all 11,416 images there was one
reader rejection per model and 933 v1 versus 4,269 v2 model abstentions.
Chest-only cases cannot establish whether a PA offer was appropriate.

| Fully labeled images | V1 | V2 |
| --- | ---: | ---: |
| Exact across all attempts | 9,674/11,385 (84.97%) | 6,901/11,385 (60.61%) |
| Definite decision | 10,456/11,385 (91.84%) | 7,121/11,385 (62.55%) |
| Exact among definite decisions | 9,674/10,456 (92.52%) | 6,901/7,121 (96.91%) |

Restricting accuracy to definite decisions hides much of the loss.
Averaging the four class recalls equally gives **71.35% for v1 and
66.47% for v2**, with no calls counted as misses. Conversely, outside
Shanghai, v2 improved exact recognition in each of the five remaining
source groups. On those 3,244 fully labeled images, v1 got 1,614 right
(49.75%) and v2 got 2,366 right (72.93%). Of those images, 2,588 are AP.
This describes a different case mix and leaves all release targets intact.

V2 correctly identified more AP and lateral images. It recognized fewer
non-chest images, with 137/474 passing the chest decision versus 93/474
for v1. None of those 137 reached confirmation, but 89 were called AP
and two lateral. The non-chest sample covers only abdomen and pelvis.

### Where decisions stop

At each stage include all images with a reference for that stage. An
earlier refusal or wrong branch counts as unresolved at the later stage.
The last two columns score the corresponding raw probability on every
usable image with that reference, including cases stopped upstream.

| Stage | Model | Correct positive | Correct negative | Unresolved | Brier | ECE |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Chest vs other | v1 | 10,114/10,942 | 280/474 | 545 | 0.05695 | 0.05818 |
| Chest vs other | v2 | 10,675/10,942 | 211/474 | 313 | 0.02622 | 0.02376 |
| Frontal vs lateral | v1 | 9,992/10,840 | 58/71 | 837 | 0.00387 | 0.00680 |
| Frontal vs lateral | v2 | 10,542/10,840 | 62/71 | 280 | 0.00289 | 0.00301 |
| PA vs AP | v1 | 8,148/8,252 | 1,188/2,588 | 1,196 | 0.03732 | 0.03840 |
| PA vs AP | v2 | 4,603/8,252 | 2,025/2,588 | 4,187 | 0.01721 | 0.01017 |

The first two stages let more true frontals through. By the PA stage,
4,187 reference frontals were unresolved, including 3,632 PAs. These counts overlap
across stages and cannot be added.

### PA score calibration on new sources

| Source | Usable AP and PA | AUROC, v1 / v2 | Brier, v1 / v2 | ECE, v1 / v2 |
| --- | ---: | ---: | ---: | ---: |
| All | 10,839 | 0.9875 / 0.9949 | 0.03732 / 0.01721 | 0.03840 / 0.01017 |
| Arkansas | 222 | 0.8272 / 0.8912 | 0.29729 / 0.14652 | 0.38742 / 0.21406 |
| Stony Brook | 1,364 | 0.7941 / 0.8768 | 0.06316 / 0.02137 | 0.10438 / 0.04004 |
| RICORD A | 624 | 0.9937 / 0.9986 | 0.26984 / 0.10774 | 0.33659 / 0.14879 |
| RICORD B | 76 | — | 0.12133 / 0.05300 | 0.17574 / 0.07594 |
| RICORD C | 413 | 0.8914 / 0.9820 | 0.13804 / 0.05417 | 0.15629 / 0.05831 |
| Shanghai | 8,140 | — | 0.00218 / 0.00384 | 0.01032 / 0.01619 |

AUROC measures the ranking of AP and PA scores and is undefined at
single-projection sources. The pooled improvement and lower average
calibration errors coexist with poor PA retention at the fixed cutoff.
Brier score and ECE both worsened in Shanghai. The high pooled AUROC
also compares many Shanghai PAs with APs from other sources, so it cannot
establish within-hospital discrimination. Even RICORD C's 0.9820 AUROC
did not give adequate coverage at the chosen operating point.

## Historical regression

V2 passed all per-source PA offer targets on 32,795 historical images.
V1 counts below are from the [archived evaluation](view-v1.md#held-out-results).
These cases informed the experiment. The new Aachen training data include
different patients from the same hospital.

| Source | Reference | Images | V1 PA | V2 PA | V2 AP | V2 lateral | V2 other | No call | V2 PA rate (95% interval) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NIH | PA | 11,096 | 10,973 | 9,740 | 31 | 10 | 0 | 1,315 | 87.78% (86.51 to 88.98) |
| NIH | AP | 14,500 | 42 | 7 | 14,335 | 8 | 22 | 128 | 0.05% (0.01 to 0.09) |
| Aachen | AP | 3,578 | 162 | 0 | 3,540 | 0 | 5 | 33 | 0.00% |
| Indiana | Lateral | 680 | 0 | 0 | 0 | 671 | 2 | 7 | 0.00% |
| Indiana | Frontal only | 716 | 632 | 546 | 84 | 0 | 0 | 86 | — |
| Tomsk | PA | 201 | 195 | 183 | 1 | 3 | 0 | 14 | 91.04% (87.00 to 95.00) |
| Tomsk | Lateral | 194 | 0 | 0 | 0 | 194 | 0 | 0 | 0.00% |
| Thai rotation | PA | 422 | 422 | 418 | 0 | 0 | 0 | 4 | 99.05% (98.07 to 99.77) |
| Thai inspiration | PA | 152 | 150 | 149 | 1 | 0 | 0 | 2 | 98.03% (95.42 to 100.00) |
| Anatomy | Other | 903 | 0 | 0 | 2 | 17 | 703 | 181 | 0.00% |
| Anatomy | Chest only | 353 | 35 | 0 | 143 | 0 | 18 | 192 | — |

Across sources, v2 retained 10,490/11,871 PAs (88.37%, 95% interval
87.19–89.50%) and offered confirmation on 7/18,078 APs (0.04%, interval
0.01–0.07%), 0/874 laterals and 0/903 other images. One low-contrast AP
was refused before prediction. On the 31,726 fully labeled images,
v1 made 30,005 exact decisions (94.58%) and v2 made 29,933 (94.35%).
The number of images without a definite decision rose from 1,415 to 1,684.

In NIH, v2 retained 9,481/10,789 adult and 258/306 pediatric PAs. It
admitted 7/13,752 adult APs and 0/745 pediatric APs. One PA and three APs
had unknown age. By recorded sex, it retained 4,316/4,874 female and
5,424/6,222 male PAs and admitted 4/5,840 female and 3/8,660 male APs.
These are descriptive slices of one source. A retained pediatric PA
illustrates why age still needs separate confirmation.

## Reproduction and CPU verification

The [independent run](models.md#reproduce-the-view-v2-experiment) reused
the authenticated source archives, repeated preprocessing and trained
from scratch in a separate Python 3.14.7 environment. Both runs used
PyTorch 2.16.0 on an Apple M5 with ten CPU cores, 24 GiB of memory and
macOS 27.0.1 arm64. After acquisition, networking was blocked. The audit,
four split files, four complete training histories and weight files,
selection and calibration records and final ONNX export matched byte for
byte. This checks reproducibility on one configuration and seed.

After the decision, we removed an unused installer path and made the
Python probe use the contract embedded by the Rust comparison feature.
A third run from the original archives reproduced the split files,
training, selection, calibration and export.

A later reproducibility check found a dispatch difference in the local
PyTorch wheel. With the same audited fields, seed and standard arm,
setting only `PYTORCH_MPS_PREFER_METAL=0` changed first-epoch selection
loss from 0.608706 to 0.977347. Starting a fresh process with the variable
unset reproduced the original training and selection losses exactly.
Setting only `PYTORCH_MPS_FAST_MATH=0` or only
`PYTORCH_ENABLE_MPS_FALLBACK=0` also reproduced them. We excluded the
divergent run from all selection and evaluation.

With the variable unset, we repeated the experiment offline before and
after adopting [verified archive readers](models.md#data-handling). Both
runs reproduced all four split files, 120 epochs of losses, four checkpoint
files, selection, calibration and the exact 709,755-byte graph. Source
hashes and dependent records changed. The [reproduction digest](../training/view2/publish.py)
matched the original. The verifier accepted both runs for generated checks
and blocked another held-out evaluation.

The [research contract](../training/view2/view-v2.json) binds the model
digest, records and decision thresholds. ONNX validation found one FP32
input of shape `[1, 1, 512, 512]` and one FP32 output of shape `[1, 3]`
at opset 20. The four passes share ten convolution filter sets. The
[comparison probe](../core/examples/check_quality.rs) rejects a swapped
graph, a stale contract or a different image rule digest. The [client](../training/probe.py)
uses private pipes. Neither implementation downloads weights.

On all 11,415 usable external inputs for both models and 32,794 usable
regression inputs for v2, the readers produced bit-identical tensors.
PyTorch and RTen agreed on every terminal decision and both reader
refusals. The maximum absolute score differences were 0.00000146 for
external v1, 0.00000188 for external v2 and 0.00000125 for regression
v2, rounded to eight decimal places. Overall Brier and ECE differences
were below 0.000000018 for every head.

### Generated checks

All four generated sizes and 72 stress patterns produced identical
preprocessed tensors and terminal decisions. Maximum absolute score
error was 0.00000215 for v1 and 0.00000030 for v2. Both refused an
oversized file and a low-contrast image before inference. On 12 further
generated pairs, reversing the order of the 128 pooled columns left
all three v2 scores unchanged within each runtime.

With networking blocked and the comparison feature disabled, the
[desktop screen](../core/src/quality/view.rs) loaded the installed v1
graph on a generated simulation. Pointing the model path at the v2
graph or the quality graph returned an incompatibility error. A missing
graph, cancellation and unsupported input returned distinct errors.
This check exercised the core entry points outside the UI.

| Generated inputs | V1 | V2 |
| --- | --- | --- |
| 72 stress patterns | 60 other, 12 uncertain | 72 other |
| 32 [chest simulations](models.md#exercise-confirmation-without-a-study) | 32 PA | 32 uncertain |

The simulations reuse the same oval construction with seeds 2401
through 2432. They were checked after freezing. Their outcome cannot
estimate rejection of real non-chest inputs or demonstrate that either
classifier can verify a genuine radiograph.

### Batch-one timing

Both models used the same decoded, generated 2,788 × 2,446 image. Cold includes
loading the model plus the first prediction. Each of 101 warm trials
includes reduction, normalization, inference and the decision. Peak
resident memory covers the process, libraries and fixture. The desktop
loads a graph for each new screen, so cold timings are relevant.
Times exclude image decoding, UI scheduling and rendering. Measurements share
a workstation with other activity. Times vary with load.

The table gives the median of five process measurements per model and
runtime. We alternated v1 and v2, with FP32 and one image per batch.
File size refers to the checkpoint for PyTorch and the self-contained
ONNX graph for RTen. Times are milliseconds.

| CPU runtime | File, bytes | Cold | Warm median | Warm p95 | Peak RSS, MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| V1 PyTorch 2.16.0, four threads | 625,001 | 23.06 | 13.53 | 14.56 | 580.59 |
| V2 PyTorch 2.16.0, four threads | 625,001 | 70.25 | 15.25 | 15.93 | 592.28 |
| V1 RTen 0.28.0, one thread | 608,530 | 4.92 | 3.52 | 6.07 | 41.27 |
| V2 RTen 0.28.0, one thread | 709,755 | 7.96 | 6.66 | 9.40 | 46.92 |

RTen warm p95 ranged from 5.89 to 7.06 ms for v1 and 8.59 to 13.27 ms
for v2. Both met the 15 ms target on every run. PyTorch warm p95 ranged
from 12.80 to 31.12 ms for v1 and 15.02 to 52.87 ms for v2. Only the
Rust runtime is used in the desktop.

## Decision and next experiment

Keep v2 out of the desktop. The test is closed. The new sources can
document failure modes but cannot independently validate a revised
model or cutoff. V1 also missed targets. Its confirmation prompt remains
a necessary safeguard and cannot guarantee that a view is suitable.

Only one development hospital provided both AP and PA.
[Development controls](view-v2-experiments.md#development-sensitivity-after-freezing)
distinguished the two AP sources from peripheral intensities alone.
Resizing a central crop also pushed v2 below the PA floor. In a
[five-seed study](view-v2-experiments.md#does-the-consistency-penalty-help-across-seeds)
the agreement penalty helped some fits and hurt others. Copying the
frozen PA cutoff to the 15 fits left five outside the calibration limits.
Recalibrate each fit and compare recipes across seeds before selecting
a model for another independent test.

For the next study, obtain portable AP, upright PA and lateral images
**within each of several hospitals**, including original eligible PNGs
and incomplete exams. Link repeated visits, document
presentation transforms and seek independent review of uncertain view
tags and all projection classes on a prespecified sample. Include
non-chest inputs close to the target anatomy.

Hold out whole hospitals in development. Compare the current training
recipe with controls that balance projections within each site. Select
one operating point using the worst PA retention and the worst false
offer rates, with separate limits for AP, lateral and other inputs.
Measure the number of correct decisions over all attempts as well.
Increasing abstentions alone can look like an improvement on APs.

Test the frontal decision separately. The [PA head](../training/view/model.py)
has no projection target on laterals. The calibration set admitted no
laterals at the selected PA cutoff, yet four laterals in RICORD C
passed the frontal decision. In a new training cohort, compare uniform
sampling of laterals against oversampling laterals that the frontal
head misclassifies on held-out training folds. Measure any loss of true
frontals and the final false PA offers on different patients.

The [sampling check](view-v2-experiments.md#how-sensitive-is-the-cutoff-to-the-calibration-sample)
shows that the empirical AP budget is sensitive to a few groups.
For a future comparison, set aside patients specifically for choosing
the cutoff, separate from fitting temperatures. Compare the empirical
rule with [Neyman–Pearson threshold selection](https://pmc.ncbi.nlm.nih.gov/articles/PMC5804623/)
on independent APs. Use one prespecified image per patient for that
calculation. Its assumptions concern new samples from the same
population. They cannot bound error after a hospital change.

### Planning an independent test

Use the [data access review](datasets.md#fresh-sources-for-projection-studies)
before committing to a design. To see how little a zero count in a small
group tells us, suppose every person supplies one independent image. With
zero false offers the one-sided 95% upper limit is `1 − 0.05^(1/n)`.
It takes at least 149 such AP images to put that limit at or below 2%,
and 299 laterals or other images to put it at or below 1%. The entire
external lateral sample has only 55 linked groups.

The stricter 0.2% AP **development** budget would require 1,497 such
independent cases with zero errors to put the limit at or below 0.2%
for an already fixed cutoff. Aachen contributed 2,509 calibration APs
but only 529 groups. The development budget was a selection criterion
and cannot establish a 0.2% error bound.

The following is an example for **one new hospital**, using independent
patients and [exact one-sided binomial limits](https://itl.nist.gov/div898/software/dataplot/refman2/auxillar/exacbino.htm).
It illustrates planning precision. The v2 decision above used the
original point targets. The assumed rates below are hypothetical.

| Error | Limit | Assumed rate | Patients | Most errors with 95% upper bound within limit | Chance of clearing the bound |
| --- | ---: | ---: | ---: | ---: | ---: |
| Missed PA | 20% | 10% | 120 | 16 | 91.0% |
| AP offered PA | 2% | 0.5% | 600 | 6 | 96.7% |
| Lateral offered PA | 1% | 0.25% | 1,200 | 6 | 96.7% |
| Other offered PA | 1% | 0.25% | 1,200 | 6 | 96.7% |

For each row, choose the largest count with cumulative probability
at most 0.05 under the error limit. Evaluate that same cumulative
probability at the assumed rate for the last column. These are separate
per-view probabilities. Joint coverage across sites and views, repeated
exams, reference uncertainty and [calibration precision](https://www.bmj.com/content/384/bmj-2023-074821)
need their own design. Enriching for rare views also changes the mix,
so prevalence-dependent estimates would need appropriate sampling weights.
