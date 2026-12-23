# Model development

Strata has no dataset, trained weights or inference runtime yet. These are the
requirements for evaluating future quality and abnormality models.
See [Choosing chest X-ray data](datasets.md) for candidate collections,
access requirements, label provenance and known cohort overlap.

## Data handling

- Use generated, non-patient fixtures for tests, issues, prompts and screenshots.
  Keep real studies, derivatives, split manifests and weights outside the checkout.
  Metadata removal alone can leave identifiers in pixels or overlays.
  See [DICOM PS3.15, Annex E](https://dicom.nema.org/medical/dicom/current/output/chtml/part15/sect_E.3.html).
- Before using a dataset, record the permitted uses, redistribution terms,
  cohort, sites, acquisition process, label source and exclusions. Keep any
  linkage keys in the approved data environment.
- Split by patient before augmentation. Keep repeated studies, derived images
  and duplicates together. Verify partition isolation and report counts by
  patient and study. Reserve the test set for the frozen evaluation.

## Reproduce a result

Keep a private run record with the code revision, environment lock, dataset
and split versions, seed, training configuration and reference standard.
Record missing or uncertain labels explicitly. Define the task, intended
population, decision thresholds and handling of unusable inputs before testing.

Report quality assessment and abnormality detection separately. For each
label, give support, sensitivity and specificity at the chosen threshold,
uncertainty and failure or abstention counts. Include calibration for probability
outputs. Identify subgroup gaps and distinguish internal testing from independent
external testing. The [CLAIM reporting checklist](https://pmc.ncbi.nlm.nih.gov/articles/PMC11304031/)
provides guidance on reporting imaging studies.

## Bring a model to the desktop

1. Version the artifact and its digest with the input layout, pixel transforms,
   normalization, label order, output interpretation and thresholds. Reject
   missing, incompatible or damaged artifacts locally.
2. Compare the training pipeline and Rust pipeline on the same synthetic
   fixtures. Check intermediate tensors, scores and threshold decisions with
   tolerances chosen before the comparison.
3. Compare the original and optimized models on the same held-out data.
   Record changes in accuracy, calibration and failures alongside cold start,
   warm median and p95 latency, peak memory and artifact size. Use batch size
   one and identify the device, OS, backend, precision and sample count.

Synthetic tests establish software behavior. Any claim about clinical
performance needs separate evidence for the intended use and population.
