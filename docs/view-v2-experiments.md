# Strata View v2 training experiments

The [v2 model card](view-v2.md) covers the release decision and results on
new sources. This guide explains the development choices, what changed
when we varied one part of the training pipeline and where the comparisons
remain inconclusive. See the [cohorts](view-v2.md#cohorts) for split
sizes and [model development](models.md#reproduce-the-view-v2-experiment)
for commands.

The aim is to retain posteroanterior (PA) chest radiographs while
limiting false PA offers on anteroposterior (AP), lateral and non-chest
images. We chose the frozen model before external inference. The
[follow-up analyses](#development-sensitivity-after-freezing) use only
development patients and leave the release decision unchanged.

## Evidence behind the design

- **Measure transfer directly.** A [frontal projection classifier](https://pubmed.ncbi.nlm.nih.gov/30972585/)
  reported 99.6% accuracy within NIH. [Ohta et al.](https://pubmed.ncbi.nlm.nih.gov/40408059/)
  studied four projection and reversal states. A model trained on NIH
  scored 98.9% there and 87.8% on PadChest. With mixed training data they
  reported 96.4% accuracy, falling to 76.0% on COVID-CXNet. None of those
  metrics measures how often an AP passes all three of Strata's gates at
  a new hospital.
- **Separate anatomy, view and orientation.** [Multi-institution work](https://pmc.ncbi.nlm.nih.gov/articles/PMC13035548/)
  evaluated anatomy and projection separately with radiologist review of
  external projection references. Strata can learn from a chest-only or
  frontal-only reference by masking the unknown targets. A lateral film
  provides no PA/AP supervision. Mirroring preserves projection and
  cannot establish correct laterality.
- **Test for shortcuts.** [Zech et al.](https://doi.org/10.1371/journal.pmed.1002683)
  showed that site information can confound chest radiograph models.
  [DeGrave et al.](https://www.nature.com/articles/s42256-021-00338-7)
  found reliance on acquisition and annotation cues. [Compton et al.](https://proceedings.mlr.press/v219/compton23a.html)
  found that pooling two hospitals worsened the weakest group's accuracy
  in 43% of the settings they tested. These studies concern disease
  classifiers. Each supplemental hospital here supplies one projection,
  so its presentation may predict the label without any anatomy.
- **Keep the distinction between label mix and appearance.** [Zhao et al.](https://proceedings.mlr.press/v97/zhao19a.html)
  describe the limits of forcing identical feature distributions when
  the label mix differs. Erasing all differences between the PA-only
  and AP-only sources could erase projection evidence. Instead, compare
  AP errors within each domain. [Sagawa et al.](https://arxiv.org/abs/1911.08731)
  also show why reducing worst-group training loss need not improve
  unseen groups. We use the worse AP domain for checkpoint selection
  on separate patients and keep the training loss class-balanced.
- **Change the presentation while preserving the reference.** The
  [AugMix experiments](https://openreview.net/forum?id=S1gmrxHFvB) motivate
  testing consistency across transformations. We use a narrower set of
  X-ray presentation changes, preserve polarity and evaluate matched
  acquisition changes on development cases. Masking corners can expose
  sensitivity to them. A stable result cannot rule out other shortcuts.
- **Compare against matched controls.** [Gulrajani and Lopez-Paz](https://openreview.net/forum?id=lQdXeXDoWtI)
  show how model selection can change domain generalization comparisons.
  Keep data order, initialization, optimizer and epoch budget paired.
  Vary the input presentation, resolution or training objective and report
  single networks alongside the selected export. Tuning a cutoff directly
  on another hospital would spend that hospital as development data.
- **Keep preprocessing explicit.** [DICOM processing research](https://pmc.ncbi.nlm.nih.gov/articles/PMC12572459/)
  reports different transfer performance across display transforms.
  Apply the declared grayscale mapping before reduction. Treat converted
  inputs separately from actual viewer-eligible PNG files.
- **Reserve data for calibration and testing.** [Temperature scaling](https://proceedings.mlr.press/v70/guo17a.html)
  can change confidence without improving rank. [Ovadia et al.](https://proceedings.neurips.cc/paper/2019/hash/8558cb408c1d76621371888657d2eb1d-Abstract.html)
  show why uncertainty can deteriorate under shift. Report calibration
  again at each source. Use [CLAIM 2024](https://pubmed.ncbi.nlm.nih.gov/38809149/)
  to distinguish development, internal testing and external testing.

## Development protocol

Train each [classifier](../training/view/model.py) from scratch with
150,591 trainable parameters. Each receives the same 128-square field
pooled from Strata's 512-square input. The compact model pools once more.
All use the [v1 encoder and masked loss](view-v1.md#model-and-selection).
Add 2,520 generated non-chest examples to the training set only.

Use deterministic PyTorch MPS in FP32, seed 3097, AdamW with weight decay
0.005, cosine decay from 0.002, batches of 96 and 30 epochs. Within the
final round, keep initial parameters, shuffle order, base transforms and
random draws paired across the [four fits](../training/view2/fitting.py).

| Fit | Side | Presentation during training |
| --- | ---: | --- |
| Standard | 128 | V1 pose, gamma, noise and corner masks |
| Augmented | 128 | Also blur or sharpen, change brightness and contrast, vary illumination and collimate edges independently |
| Compact | 64 | Same changes as augmented |
| Consistent | 128 | Both standard and augmented versions of each case in the same update |

The last fit supervises both versions. Add twice the mean squared
difference of their sigmoid scores at temperature two, restricted to
known targets. This doubles the number of images per optimizer step.
A [later control](#does-the-consistency-penalty-help-across-seeds)
separates the penalty from the extra presentation.

Choose the first epoch minimizing 85% conditional loss plus 15% of the
worse PA-head log loss on NIH APs or Aachen APs. For selection and
calibration, simulate a fixed acquisition change separately from training.
On the unit-scale pooled field apply `clip(1.3 × (x − 0.42) + 0.5, 0, 1)^1.35`.
Black out six rows at the top, eight columns at the right and 21-square
corner patches. This is a reproducible sensitivity test. It cannot
simulate a hospital population.

### What changed during development

An initial round trained the first three configurations on 39,747 images
before adding Shenzhen. The corresponding best epochs were 11, 8 and 21.
The three-network mean had the best weighted loss (0.01782) of the seven
single networks and combinations. Its provisional calibration exposed
two issues.

1. A 0.990 PA cutoff admitted seven NIH APs against a budget of five.
   The next v1 grid value, 0.995, retained only 77.45% of PAs. Searching
   the intervening grid at 0.0001 resolution found 0.9927 without changing
   either constraint.
2. That point retained 4,598/5,476 PAs (83.97%) and admitted 5/2,976 NIH
   and 0/2,509 Aachen APs. Under the simulated change it retained just
   3,898/5,476 PAs (71.18%).

The initial graph reproduced byte for byte and received no test images.
We then added the training-only PA source and the consistency arm, and
prioritized retention on both presentations. Selection, calibration
and regression splits stayed byte-identical. Since these choices used
development results, calibration metrics are descriptive. Changes across
rounds cannot establish the effect of adding one dataset.

### Final selection and calibration

On selection patients, [compare](../training/view2/selection.py) all 14
subsets of one to three networks. Four would exceed the export budget.
Average logits, keeping a single three-score interface. For each subset
find the lowest uncalibrated PA cutoff on the grid from 0.8000 to 0.9999
that admits at most 0.2% of APs in **each** development domain and at most
0.5% in each simulated presentation. V1 went from 0.60% on calibration
APs to 4.53% in Aachen. The tighter margins leave room for a shift of
that scale, without assuming the same multiplier will hold elsewhere.
They give no distribution-free guarantee. A subset with no feasible
cutoff is recorded as `null` and excluded from ranking. A feasible cutoff
that admits no PAs has zero retention. If every subset is infeasible,
selection stops before calibration.

Rank by the lower of the two PA retention rates, then by two-thirds
original and one-third shifted selection loss, then by network count
and summed input area. Break any remaining tie by the ordered tuple
of network names. Fix the members before calibration. A later
[development comparison](#presentation-averaging) also tested averaging
several presentations of a single selected network. Fit a temperature
per combined output on the separate calibration patients, minimizing log
loss over 0.5 to 4 in steps of 0.025. Search the same cutoff grid with
calibrated scores. Refuse an export if no cutoff meets the AP budgets
while keeping at least 80% of unmodified PAs.

Keep the [other five thresholds](view-v1.md#model-and-selection)
unchanged. As an operating-point control, also measure the same fitted
model with v1's pooled calibration rule. If that coarser grid has no
feasible cutoff, record the control as `null`. No test-dependent thresholds,
model selection, site-specific inference or tuning at deployment are used.

## Development results

| Fit | Best epoch | Selection loss | Last selection loss | Fit time |
| --- | ---: | ---: | ---: | ---: |
| Standard | 10 | 0.022564 | 0.061850 | 6.3 min |
| Augmented | 23 | 0.016618 | 0.023370 | 7.6 min |
| Compact | 19 | 0.028894 | 0.076977 | 5.1 min |
| Consistent | 19 | 0.018308 | 0.025763 | 16.8 min |

Among individual networks, adding presentation variation to the 128-square
model reduced the best selection loss by 26.4% relative to standard.
The 64-square and two-presentation alternatives had higher best losses.
These comparisons use the same random seed and include checkpoint choice.
They cannot estimate variability across seeds. Fit times are for the first
run with other work on the same Mac and are useful only for planning.

### Selection on PA retention

These are uncalibrated comparisons on 5,395 selection PAs at the separate
AP limits. The table includes all single networks, the highest-retention
ensemble and the lowest-loss ensemble. Weighting loss alone would have
chosen three networks.

| Members | Weighted loss | Original PA | Shifted PA |
| --- | ---: | ---: | ---: |
| Standard | 0.025183 | 81.93% | 71.62% |
| Augmented | 0.017347 | 84.13% | 87.27% |
| Compact | 0.028558 | 84.62% | 85.43% |
| **Consistent** | 0.020324 | **88.19%** | **92.47%** |
| Compact + consistent | 0.019285 | 87.54% | 90.57% |
| Standard + augmented + consistent | 0.016360 | 85.36% | 86.28% |

The **single 128-square consistency network at epoch 19** had the
best worst-case retention across the two presentations. Its 150,591
parameters cost about 19.17 million convolution and linear
multiply-accumulates per forward pass.

### Presentation averaging

A single-pass export retained only 4,498/5,476 PAs (82.14%) on the
calibration set. Covering its corners changed 390/12,475 decisions and
admitted 244 more PAs. Mirroring dropped 146 of the original PA offers.
These development observations motivated a further experiment before
opening the external test. They also mean the calibration set influenced
the development process.

[Test-time augmentation](https://openaccess.thecvf.com/content/ICCV2021/papers/Shanmugam_Better_Aggregation_in_Test-Time_Augmentation_ICCV_2021_paper.pdf)
can both help and harm individual predictions. On the same selection
patients, compare one pass with three [fixed alternatives](../training/view2/presentation.py).
Pair the input with its horizontal mirror, pair it with the same input
with its four corners zeroed, or average the original, its mirror and
both masked versions. Reuse the same weights. Average logits before
scaling. Apply these operations after pooling and before per-field
standardization, leaving the source and quality input unchanged.

Require higher retention on **both** presentations at the same AP limits
and no increase in weighted loss. Among those that qualify, choose the
highest minimum retention. The extra comparison is limited to one
network to bound computation. The final graph makes four passes, about
76.7 million multiply-accumulates, with one set of parameters.

| Passes | Weighted loss | Original PA / 5,395 | Shifted PA / 5,395 |
| --- | ---: | ---: | ---: |
| Single | 0.020324 | 4,758 (88.19%) | 4,989 (92.47%) |
| Original + mirror | 0.018435 | 4,771 (88.43%) | 5,034 (93.31%) |
| Original + masked | 0.020643 | 4,726 (87.60%) | 4,885 (90.55%) |
| **All four** | 0.018650 | **4,870 (90.27%)** | **5,034 (93.31%)** |

### Calibration and threshold controls

On 12,475 calibration images, use the known references for each head.
Log loss determined the temperatures. Calibration reduced chest and
frontal Brier score and ECE. The PA Brier score barely moved, and ECE
increased.

| Output | Images | Temperature | Brier before | Brier after | ECE before | ECE after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Chest | 12,475 | 0.675 | 0.000431 | 0.000362 | 0.000835 | 0.000525 |
| Frontal | 11,753 | 1.700 | 0.000949 | 0.000928 | 0.001019 | 0.000825 |
| PA | 10,961 | 1.025 | 0.003977 | 0.003977 | 0.001675 | 0.001877 |

For a threshold-only control apply the new search to **v1's existing
calibrated scores** on the same calibration cases. Even the least
restrictive feasible threshold failed the 80% PA floor. For the opposite
control apply the older pooled rule to the four-pass network. Its first
cutoff, 0.80, met the pooled 1% budget. The table counts PA offers.

| Network and rule | PA cutoff | PA / 5,476 | NIH AP / 2,976 | Aachen AP / 2,509 |
| --- | ---: | ---: | ---: | ---: |
| V1 published | 0.8000 | 5,420 (98.98%) | 18 | 130 |
| V1 tighter control | 0.9964 | 3,878 (70.82%) | 0 | 3 |
| V2 single pass | 0.9925 | 4,498 (82.14%) | 5 | 0 |
| V2 pooled control | 0.8000 | 5,445 (99.43%) | 18 | 1 |
| **V2 selected** | **0.9929** | **4,625 (84.46%)** | **4** | **0** |
| V1 published, shifted | 0.8000 | 5,419 (98.96%) | 72 | 235 |
| V1 tighter control, shifted | 0.9964 | 3,378 (61.69%) | 0 | 12 |
| V2 single pass, shifted | 0.9925 | 4,818 (87.98%) | 6 | 0 |
| V2 selected, shifted | 0.9929 | 4,868 (88.90%) | 8 | 0 |

At the original cutoff, the four-pass network removed 129 Aachen AP
offers while retaining 25 more PAs. Tightening the cutoff then removed
15 AP offers at a cost of 820 PA offers. The selected rule admitted no
laterals or wrists, offered confirmation for 328 of 402 frontals with
unknown projection and abstained on 956 images. The AP budget can depend
on a handful of difficult or mislabeled cases. These data cannot establish
how much protection that trade buys at another site.

With the corners already hidden before all four passes, 158/12,475
decisions (1.27%) changed. The model then offered confirmation on
4,706 PAs and five APs. Of the 4,625 originally admitted PAs, zero
passed after a 90° clockwise or a 180° rotation. All 4,625 passed after
mirroring the pooled fields. Averaging is symmetric at that stage.
Mirroring the original pixels can change the order of FP32 additions
during pooling. In ten generated pairs, the largest resulting score
change was below 0.0000002 in both runtimes and all decisions agreed.
The model cannot establish original orientation or laterality.

## Development sensitivity after freezing

These exploratory controls use development partitions only. They did
not change the frozen model, temperatures, cutoffs or evaluation. The
independent run reproduced the source discrimination and framing
counts below.

### Can a model infer the source without a change in projection?

Restrict both hospitals to AP. Fit a [ridge classifier](../training/metrics.py)
to predict Aachen versus NIH on the 10,200 training APs. Compute
[16 × 16 block means](../training/view/controls.py) in gray levels.
Use either all cells, the outer ring alone or the interior alone.
Standardize each feature on training data and use a ridge penalty equal
to the number of training images. Measure ranking on the 5,485 calibration
APs. As a control, refit on 999 random permutations of training source
labels, using NumPy's default generator with seed 2401.

| Input | Cells | Source AUROC | Shuffled median | Central 95% of shuffles |
| --- | ---: | ---: | ---: | ---: |
| Whole field | 256 | 0.8850 | 0.4971 | 0.3330 to 0.6705 |
| Outer ring | 60 | 0.8642 | 0.4977 | 0.2943 to 0.7087 |
| Interior | 196 | 0.8486 | 0.4970 | 0.3236 to 0.6836 |

No shuffle matched the corresponding observed value. Both the border
and interior carry substantial source information. This could also
reflect case mix, devices, positioning or preprocessing. It does not
identify the cues used by a view classifier.

As a second check, rank these same APs by the model's PA score. A random
Aachen AP scored above a random NIH AP in 77.29% of pairs with v1 and
46.89% with v2, counting ties as half. The change is consistent with
less separation of the two AP sources by this single output. It cannot
establish independence from the hospital.

### What happens if framing changes?

At the frozen operating points, keep the central 112 × 112 of each
128-square calibration field. Replace its eight-pixel border with black,
midgray (0.5) or the nearest interior value. Separately, bilinearly
resize the same center to 128 square without aligning corners. Changes
in the last column include every kind of terminal decision on all
12,475 images. The other columns count PA confirmation offers.

| Presentation | PA / 5,476, v1 / v2 | NIH AP / 2,976, v1 / v2 | Aachen AP / 2,509, v1 / v2 | Decisions changed, v1 / v2 |
| --- | ---: | ---: | ---: | ---: |
| Original | 5,420 / 4,625 | 18 / 4 | 130 / 0 | 0 / 0 |
| Black | 5,308 / 4,545 | 37 / 3 | 141 / 0 | 1,157 / 452 |
| Midgray | 5,311 / 4,277 | 14 / 3 | 243 / 0 | 928 / 508 |
| Nearest interior | 5,386 / 4,470 | 19 / 4 | 121 / 0 | 420 / 274 |
| Resized center | 5,386 / 4,103 | 28 / 3 | 183 / 0 | 686 / 783 |

With a midgray border, v1 offered PA confirmation on 243 Aachen APs,
up from 130. V2 kept that count at zero but retained only 78.10% of PAs.
After resizing the center, v2 lost 570 original PA offers and recovered
48 others, retaining 74.93%. Within NIH the PA score AUROC still exceeded
0.9986. This is a second example of good ranking coexisting with poor
retention at a fixed cutoff. Changing framing can remove anatomy or
introduce an artificial edge. These are sensitivity checks, with no
claim that a particular transformation explains the external results.

### Does the consistency penalty help across seeds?

The effect depended on the seed. Adding the penalty improved original PA
retention in three of five matched runs. Its largest gain was 5.68
percentage points and its largest loss was 6.98. On the resized center,
the median change was just 0.05 points.

We fixed the supplemental design before these 15 fits, after the
external comparison. Train each 128-square model from scratch for 30
epochs on MPS in FP32. Within a seed, match initialization, cases,
order, transform draws and number of updates. Compare three recipes.

- **Augmented** uses one simulated presentation per case.
- **Paired** stacks the standard and simulated versions of each case
  and applies the [supervised loss](../training/view/model.py) to both.
  This doubles the number of images per update.
- **Consistent** adds the [agreement penalty](../training/view2/fitting.py)
  to that same paired batch.

Keep the first minimum of the original selection loss. Use four passes
for **every** fit, including the two controls. Refit temperatures on the
same calibration cases and apply the [same cutoff rule](../training/view2/selection.py)
to each fit. Check the grid result independently by sorting AP scores
that pass the first two decisions. Keep the resized center out of
calibration. At seed 3097 the augmented and consistent histories and
checkpoint hashes reproduced the original fits. The consistent model
also reproduced the frozen temperatures, thresholds and offer counts.

PA columns give retention among 5,476 images. AP columns count false
offers at NIH / Aachen among 2,976 / 2,509 images respectively. Loss is
the selection loss at the reported epoch.

| Seed | Recipe | Epoch | Loss | PA cutoff | Original PA | Shifted PA | Crop PA | Original AP | Shifted AP |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3097 | Augmented | 23 | 0.016618 | 0.9826 | 91.67% | 89.54% | 84.95% | 5 / 0 | 6 / 1 |
| 3097 | Paired | 23 | 0.017684 | 0.9841 | 91.44% | 92.88% | 87.87% | 5 / 0 | 5 / 0 |
| 3097 | Consistent | 19 | 0.018308 | 0.9929 | 84.46% | 88.90% | 74.93% | 4 / 0 | 8 / 0 |
| 3098 | Augmented | 16 | 0.018645 | 0.9831 | 89.43% | 83.36% | 79.33% | 5 / 0 | 2 / 0 |
| 3098 | Paired | 9 | 0.020634 | 0.9939 | 86.03% | 80.13% | 75.46% | 5 / 0 | 3 / 0 |
| 3098 | Consistent | 13 | 0.020273 | 0.9825 | 89.77% | 92.97% | 85.63% | 5 / 0 | 7 / 0 |
| 3099 | Augmented | 20 | 0.017859 | 0.9914 | 86.12% | 81.37% | 72.94% | 5 / 0 | 3 / 0 |
| 3099 | Paired | 15 | 0.023560 | 0.9866 | 86.85% | 77.21% | 75.97% | 5 / 0 | 2 / 0 |
| 3099 | Consistent | 19 | 0.022476 | 0.9898 | 92.53% | 93.50% | 82.72% | 5 / 0 | 5 / 0 |
| 3100 | Augmented | 20 | 0.021932 | 0.9925 | 86.14% | 78.91% | 72.59% | 4 / 0 | 1 / 0 |
| 3100 | Paired | 20 | 0.016065 | 0.9858 | 91.56% | 93.32% | 83.42% | 5 / 0 | 9 / 0 |
| 3100 | Consistent | 20 | 0.019657 | 0.9846 | 92.44% | 93.94% | 83.47% | 5 / 0 | 9 / 0 |
| 3101 | Augmented | 23 | 0.017397 | 0.9882 | 90.23% | 87.27% | 83.24% | 4 / 0 | 5 / 0 |
| 3101 | Paired | 25 | 0.018015 | 0.9858 | 89.06% | 87.82% | 86.36% | 5 / 0 | 5 / 0 |
| 3101 | Consistent | 14 | 0.023524 | 0.9937 | 88.20% | 91.29% | 84.17% | 5 / 0 | 8 / 0 |

All 15 fits met both AP budgets at each site and retained at least 80%
of unmodified PAs. With the simulated shift, two fell below 80%. With
the resized center, six fell below it, including three augmented, two
paired and one consistent fit. None offered PA confirmation for any of
the 390 laterals or 722 other images on any of the three presentations.

| Change in training | Original PA | Shifted PA | Crop PA |
| --- | ---: | ---: | ---: |
| Add the standard presentation | −0.24 | +0.55 | +3.03 |
| Add the penalty to the pair | +0.88 | +3.47 | +0.05 |

Each entry is the median **within-seed change** in percentage points
after fitting and calibration. The penalty's effect ranged from −3.98
to +16.29 on shifted images and −12.95 to +10.17 on the resized center.
The same five seeds produced median original PA retention of 89.43%,
89.06% and 89.77% for augmented, paired and consistent training.

Copying the frozen 0.9929 cutoff while keeping each fit's temperatures
left only 10 of 15 within the calibration rule. Three missed the PA
floor and two exceeded the NIH AP budget. A cutoff needs validation
with its specific weights and preprocessing. These fits share patients
and vary training randomness. They cannot establish a gain at a new
hospital. No follow-up fit was selected, exported or tested externally.

### How sensitive is the cutoff to the calibration sample?

We removed one linked group at a time and repeated the cutoff search
with frozen weights and temperatures. Only **6 of 3,248** deletions
changed the cutoff. Resampling can leave several influential groups
out or include them more than once.

We recovered the same 4,229 groups by repeating the split audit. We
matched all 12,475 calibration fields and labels in order. Restrict this
check to the 10,961 images with a PA or AP reference. For each of 10,000
draws, resample 2,719 NIH and 529 Aachen groups separately with
replacement, in that order, using NumPy’s default generator with seed
2401. Include all images from each sampled group and keep both NIH
projections together. Hold weights, temperatures and the five other
thresholds fixed.

In each draw, measure the original rule at 0.9929. Separately, recompute
the lowest cutoff on the same grid meeting both AP constraints at each
site. Measure retention on the same draw. The table gives medians and
the middle 95% of draws. The 80% floor applies only to the original PA
images. A draw that misses the floor still contributes to the table.

| Rule | PA cutoff | Original PA retention | Draws meeting all calibration limits |
| --- | ---: | ---: | ---: |
| Keep the frozen cutoff | 0.9929 | 84.46% (83.22% to 85.68%) | 8,323 |
| Reapply the cutoff search | 0.9910 (0.9698 to 0.9936) | 86.94% (82.34% to 97.92%) | 9,893 |

At 0.9929 all draws retained at least 80% of PAs. The NIH AP rate
exceeded 0.2% on unmodified images in 1,661 draws and 0.5% after the
simulated shift in 148 draws, with overlap. Aachen had no false offers
in the original calibration set on either presentation, so resampling
cannot generate any at that cutoff. The repeated search always found
a cutoff within the AP budgets, but 107 draws then missed the PA floor.

The independent archive reproduced the group assignments and all summary
values. We also rebuilt each draw by repeating the selected image indices
and finding the first AP score beyond the limit by rank. This reproduced
the results from weighting by group multiplicity, including ties.

These are descriptive checks on the same groups that informed development
and the threshold search. A zero count can persist through every draw
even when a model fails on new cases. The PA loss at new hospitals far
exceeded the variation within the calibration sample at 0.9929. This
comparison cannot identify the cause of that loss.
