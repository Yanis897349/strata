# Choosing chest X-ray data

We used two public collections for the [quality v1 experiment](quality-v1.md).
The remaining entries are candidates reviewed in December 2026. The desktop
has no dataset client. Use generated images for development and keep research
data in its own environment under the [model development rules](models.md#data-handling).

## Data used for quality v1

Paritt Wongtrakool and Khaisang Chousangsuntorn released both datasets in
2026 under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Both
come from Golden Jubilee Medical Center, Mahidol University, Thailand.

- [DeepInspire](https://doi.org/10.5281/zenodo.24286276) provides 223 original
  adult PA images, inspiration labels and manual lung and ninth posterior rib
  masks. The release does not fully describe adjudication of the binary labels.
  The nine technologists' test readings are a separate reference.
- [STRAIGHT](https://doi.org/10.5281/zenodo.24873182) provides 648 upright
  PA images from 538 adult volunteers. We used the medial clavicle and spinal
  landmark coordinates. We merged the two rotation directions. The visual
  readings from 20 radiographers are separate from the geometric definition.
  The authors describe the method in *STRAIGHT: A landmark-based deep
  learning framework for automated assessment of sagittal rotation in
  posteroanterior chest radiographs*, listed as submitted to *Radiography*
  in the data release.

The [loader](../training/data.py) pins each data archive by size and SHA-256.
We downloaded only the data archives. We resized and standardized images,
combined left and right masks, derived geometric scores and revised the
development partitions to prevent leakage. No provider weights enter the
model. Keep attribution, license and change notices with permitted derivatives.
The providers do not endorse this work. The repository distributes no
radiographs, private records or trained weights.

The collections share highly similar images despite different resolutions
and identifiers. See the [joint split audit](quality-v1.md#cohort-audit).
Never use one as an external test of the other.

## Decide what the data must test

- **File compatibility.** Generate known pixel codes, padding, aspect ratios,
  windows and invalid encodings. For a later private compatibility audit,
  start with a small multi-site CR/DX sample such as RICORD-1C if the terms
  permit it. Count accepted and rejected inputs before expanding codec support.
- **Finding labels.** Distinguish image annotations from labels extracted
  from reports. One report may describe several views, prior exams or
  uncertain findings. For localization, investigate the VinDr boxes. For
  study-level experiments, consider MIMIC-CXR with its report-derived labels.
- **Image quality.** Define the defect and who judged it. A clean finding
  label says nothing about positioning, exposure or technical adequacy.
  Collections that filtered out poor images cannot establish rejection rates.

## Candidate collections

| Collection and access | Contents | What to watch for |
| --- | --- | --- |
| [MIDRC-RICORD-1C](https://www.cancerimagingarchive.net/collection/midrc-ricord-1c/) · TCIA, CC BY-NC 4.0 | Four sites, 998 studies from 361 adults, CR/DX DICOM. | The cohort is COVID-positive. Useful for variation in files, unsuitable for estimating prevalence in a general population. Check [TCIA policies](https://www.cancerimagingarchive.net/data-usage-policies-and-restrictions/). |
| [MIMIC-CXR 2.1](https://physionet.org/content/mimic-cxr/2.1.0/) · PhysioNet | 377,110 DICOM images, 227,835 studies and reports from one Boston center. | Keep repeated studies and views together. The [JPG release](https://physionet.org/content/mimic-cxr-jpg/2.1.0/) supplies automated study labels, with normalized, polarity-adjusted, histogram-equalized and compressed pixels. It shares the cohort and cannot validate native precision. |
| [VinDr-CXR 1.0](https://physionet.org/content/vindr-cxr/1.0.0/) · PhysioNet | 18,000 DICOM images from two Vietnamese hospitals, 22 localized and six global labels. The 3,000-image test set uses five-reader consensus. | Filtering targeted lateral, pediatric and low-quality images. The authors' [processing code](https://github.com/vinbigdata-medical/vindr-cxr/blob/main/outlier-detection/transforms.py) handles JPEG 2000 and bit-depth discrepancies. Strata rejects that compression. |
| [BRAX 1.1](https://physionet.org/content/brax/1.1.0/) · PhysioNet | 40,967 images in DICOM and PNG, 24,959 studies from one Brazilian hospital, 14 labels extracted from Portuguese reports. | A potential separate site. Check label definitions and uncertainty handling across languages. Keep both encodings of a study in one partition. |
| [CheXpert Plus](https://aimi.stanford.edu/datasets/chexpert-plus) · Stanford AIMI via Redivis | 223,462 DICOM image/report pairs, 187,711 studies, 14 study labels. | Review the actual release and display fields. [AIMI](https://aimi.stanford.edu/data) distinguishes noncommercial research access from commercial licensing. |
| [NIH Chest X-ray](https://docs.cloud.google.com/healthcare-api/docs/resources/public-datasets/nih-chest) · public with attribution requirements | Source PNGs and DICOM copies provided through Google. [RSNA 2018](https://www.rsna.org/artificial-intelligence/ai-image-challenge/rsna-pneumonia-detection-challenge-2018) adds annotations on an NIH subset. | Wrapping a PNG in DICOM cannot recover acquisition precision. The RSNA subset overlaps NIH. Check its separate terms and use the published mapping. |

The PhysioNet entries require credentialing and a project data use agreement.
Check each version's training requirements, including CITI, and
[access eligibility](https://physionet.org/news/post/data-security-program-1/)
before planning a study. Review the actual agreement for the intended use.
For example, the [MIMIC agreement](https://physionet.org/content/mimic-cxr/view-license/2.1.0/)
restricts use to scientific research and prohibits reidentification and
sharing of restricted data. The project also specifies code availability
for publications. Access to a collection alone does not establish permission
to redistribute examples, derivatives or model weights.

## Quality-specific evidence

[CXReasonBench and CheXStruct](https://physionet.org/content/chexstruct-cxreasonbench/1.0.1/)
derive inclusion, inspiration, rotation and projection measures from
MIMIC-CXR-JPG. Their automated landmark and segmentation checks exclude some
failures. Keep this lineage with MIMIC and treat these measures as proxies.

[XQA-Chest](https://reshare.ukdataservice.ac.uk/858610/) includes expert
ratings of reference images and synthetic degradations, plus a separate
comparison of image and report labels. UK Data Service registration,
owner permission and the End User Licence apply. Keep degraded copies with
their reference image. Assess naturally occurring acquisition failures on
a separate sample with explicit expert ratings before claiming real-world
quality performance.

## From data review to viewer tests

The [VinDr paper, Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC9300612/#Tab1)
reports a median training image size of 2,788 × 2,446. A generated image of
that size needs about 13 MiB of 16-bit samples and 26 MiB per BGRA8 frame.
Exercise this size, odd dimensions and the [viewer limits](viewer.md#supported-files)
without copying any source image or metadata.

For an authorized audit, record aggregate counts by SOP class, transfer
syntax, frame count, dimensions, bit depth, polarity, spacing and display
transform. Report rejected and unreadable files in the denominator. Compare
supported transforms against an independent decoder in the approved
environment. Keep the clinical test split sealed. Use the resulting
compatibility gaps to prioritize codecs, leaving model preprocessing and
runtime selection to separate measured experiments.
