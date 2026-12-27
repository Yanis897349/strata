# Choosing chest X-ray data

The [view v1](view-v1.md), [view v2](view-v2.md) and
[quality](quality-v1.md) experiments use different mixes of reference
labels. The desktop has no dataset client.
Use generated images for development and keep research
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

## Data used for view v1

The [source reader](../training/view/sources.py) pins the releases, reads
images and the minimum required fields, and ignores provider code and
weights. We group, reduce and normalize images, convert some research inputs
and augment development data. Keep the images, derivatives, checkpoints and
export private. This is a noncommercial research run. Review terms again for
any change in use or distribution.

- The **NIH Clinical Center** provided [ChestX-ray14](https://nihcc.app.box.com/v/ChestXray-NIHCC).
  We used the [version 3 mirror](https://www.kaggle.com/datasets/nih-chest-xrays/data/versions/3),
  its PA/AP metadata and its official test split. See the
  [attribution requirements](https://docs.cloud.google.com/healthcare-api/docs/resources/public-datasets/nih-chest#license_and_attribution).
  Xiaosong Wang, Yifan Peng, Le Lu, Zhiyong Lu, Mohammadhadi Bagheri and
  Ronald Summers, [ChestX-ray8](https://openaccess.thecvf.com/content_cvpr_2017/html/Wang_ChestX-ray8_Hospital-Scale_Chest_CVPR_2017_paper.html),
  IEEE CVPR 2017, pp. 3462–3471.
- **Indiana University hospital network** via [Open-i](https://openi.nlm.nih.gov/faq),
  National Library of Medicine, National Institutes of Health, Bethesda,
  MD, USA. [Demner-Fushman et al.](https://doi.org/10.1093/jamia/ocv080)
  describe the collection. [Xue et al.](https://lhncbc.nlm.nih.gov/CHRB/CHRB-resources.html)
  supplied visually assigned frontal/lateral labels. A frontal label alone
  cannot supervise PA versus AP. [Open-i terms](https://openi.nlm.nih.gov/contactus)
  specify [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/).
  Keep processing local and [do not distribute adaptations](https://creativecommons.org/licenses/by-nc-nd/4.0/legalcode.en#s2a1).

The following sources use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Keep the source, creator, license and change notices together.

- **Other anatomy during development.** [FracAtlas v7](https://doi.org/10.6084/m9.figshare.22363012.v7)
  by [Abedeen et al.](https://doi.org/10.1038/s41597-023-02432-4) provides
  musculoskeletal images for training only. [GRAZPEDWRI-DX v2](https://doi.org/10.6084/m9.figshare.14825193.v2)
  by [Nagy et al.](https://doi.org/10.1038/s41597-022-01328-z) provides wrist
  images from the first image archive for selection and calibration only.
- **PA and lateral transfer.** Vladimir Udodov and Maria Zamyshevskaya,
  Siberian State Medical University, released the Tomsk frontal and lateral
  series in January 2026. We used the projection suffixes in both normal
  parts [one](https://doi.org/10.5281/zenodo.18241127) and
  [two](https://doi.org/10.5281/zenodo.18241472) and both pneumonia parts
  [one](https://doi.org/10.5281/zenodo.18241541) and
  [two](https://doi.org/10.5281/zenodo.18241637). The two Thai collections
  above contribute only eligible development images surviving joint grouping.
- **AP transfer.** [TAIX-Ray](https://doi.org/10.57967/hf/7823) by
  [Truhn et al.](https://doi.org/10.1038/s41597-026-07271-7) uses bedside AP
  acquisition at University Hospital RWTH Aachen. We read the first test
  shard of the 512 release, only the image and grouping columns. AP is a
  protocol-level reference.
- **Anatomy transfer.** Abir Mahmud, [A Multi-Class X-ray Image Dataset for
  Human Anatomy Classification, v1](https://doi.org/10.17632/dpzwsncw97.1).
  The chest directory has no projection labels. Six other directories
  provide non-chest radiographs. Patient grouping and upstream collection
  history are unavailable, so independence from other data is uncertain.

## Data used for view v2

The [experiment](view-v2.md) retains the original development and regression
sources above. The following additions are for local, noncommercial research.
Preserve the applicable terms, acknowledgements and change notices. The
repository contains no data, grouping keys or model weights. Do not redistribute
these releases or their derivatives. No source endorses Strata.

### Additional development sources

- **Bedside AP.** The [TAIX-Ray dataset card](https://huggingface.co/datasets/TLAIM/TAIX-Ray/blob/main/README.md)
  and [Truhn et al.](https://doi.org/10.1038/s41597-026-07271-7) describe the
  Aachen release, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  Use six 512-pixel training shards at the [pinned revision](../training/view2/bedside.py).
  Only the split, patient grouping key and image are needed. The first
  test shard remains a regression set. Aachen is now a development site.
- **Outpatient PA.** The [NLM collection](https://lhncbc.nlm.nih.gov/LHC-publications/pubs/TuberculosisChestXrayDatasets.html)
  comes from the National Library of Medicine, National Institutes of
  Health, Bethesda, MD, USA and Shenzhen No. 3 People's Hospital, Guangdong
  Medical College, Shenzhen, China. See [Jaeger et al. on the data](https://pubmed.ncbi.nlm.nih.gov/25525580/),
  [Jaeger et al. on screening](https://pubmed.ncbi.nlm.nih.gov/24108713/) and
  [Candemir et al. on segmentation](https://pubmed.ncbi.nlm.nih.gov/24239990/).
  Follow the [provider readme](https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Shenzhen-Hospital-CXR-Set/NLM-ChinaCXRSet-ReadMe.docx).
  Keep the data within the research group and direct new requests to NLM.
  The [paper](https://qims.amegroups.org/article/view/5132/html) describes
  pediatric AP exceptions. The [reader](../training/view2/outpatient.py)
  takes only explicit ages 18–99 in years, discards the free text, applies
  the declared grayscale palette and resizes the images. Use the adult
  PA protocol as weak supervision in training only.

We also screened the dimensions of the 138 [Montgomery County
images](https://lhncbc.nlm.nih.gov/LHC-publications/pubs/TuberculosisChestXrayDatasets.html)
from NLM and the Montgomery County Department of Health and Human
Services TB Control Program, Maryland, USA. All exceeded Strata's hard
pixel limit. We discarded these downloads and used none for development
or evaluation.

### Independent evaluation sources

**Shanghai.** Mingqian Liu and Xueqian Xie (2021),
[Chest Radiograph at Diverse Institutes (CRADI) dataset](https://doi.org/10.5281/zenodo.5493595),
Zenodo, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Use the published ZIP and spreadsheet. Join by release key and interpret
the two retained folder codes using the source table for the second
academic hospital. The actual file counts differ from the
[publication](https://doi.org/10.1038/s43856-021-00043-x).
Treat PA as a protocol reference and the release as one source. Do not
infer additional hospitals or use the disorder labels.

**US and multi-site DICOM.** We used the National Cancer Institute
[Imaging Data Commons](https://registry.opendata.aws/nci-imaging-data-commons/)
(IDC), described by [Fedorov et al. (2023)](https://doi.org/10.1148/rg.230180).
Follow the [IDC licensing guidance](https://github.com/ImagingDataCommons/IDC-Docs/blob/prod/data/licensing.md)
and [TCIA usage policy](https://www.cancerimagingarchive.net/data-usage-policies-and-restrictions/).
The [source manifest](../training/view2/releases.py) pins the IDC v26 data
index and the ordered CR/DX instances. It checks the per-series license.
We selected series, grouped patients, derived partial references from
metadata, applied display transforms and resized to grayscale research
inputs. We used no provider reports, clinical outcomes or COVID labels.

- Tsai E, Simpson S, Lungren MP, Hershman M, Roshkovan L, Colak E,
  Erickson BJ, Shih G, Stein A, Kalpathy-Cramer J, Shen J, Hafez MAF,
  John S, Rajiah P, Pogatchnik BP, Mongan JT, Altinmakas E, Ranschaert E,
  Kitamura FC, Topff L, Moy L, Kanne JP and Wu C (2021).
  [Medical Imaging Data Resource Center (MIDRC) – RSNA International COVID
  Radiology Database (RICORD) Release 1c – Chest x-ray, Covid+ (MIDRC-RICORD-1C)](https://www.cancerimagingarchive.net/collection/midrc-ricord-1c/).
  The Cancer Imaging Archive. [10.7937/91ah-v663](https://doi.org/10.7937/91ah-v663).
  [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
  The provider reports 998 exams from 361 adults at four sites. Many
  exams have several images. This COVID-positive cohort cannot estimate
  prevalence in a general population.
- Desai S, Baghal A, Wongsurawat T, Al-Shukri S, Gates K, Farmer P,
  Rutherford M, Blake GD, Nolan T, Powell T, Sexton K, Bennett W and
  Prior F (2020). [Chest Imaging with Clinical and Genomic Correlates
  Representing a Rural COVID-19 Positive Population](https://www.cancerimagingarchive.net/collection/covid-19-ar/).
  The Cancer Imaging Archive. [10.7937/tcia.2020.py71-5978](https://doi.org/10.7937/tcia.2020.py71-5978).
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The collection
  acknowledges NCATS UL1 TR003107 and NCI contract 75N91019D00024,
  subcontract 20X023F.
- Saltz J, Saltz M, Prasanna P, Moffitt R, Hajagos J, Bremer E,
  Balsamo J and Kurc T (2021). [Stony Brook University COVID-19 Positive
  Cases](https://www.cancerimagingarchive.net/collection/covid-19-ny-sbu/).
  The Cancer Imaging Archive. [10.7937/TCIA.BBAG-2923](https://doi.org/10.7937/TCIA.BBAG-2923).
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Decide what the data must test

- **File compatibility.** Generate known pixel codes, padding, aspect ratios,
  windows and invalid encodings. The v2 comparison used offline conversions
  of RICORD-1C. A native compatibility audit must check the original files
  and count accepted and rejected inputs before expanding codec support.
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

### Fresh sources for projection studies

A useful follow-up needs **both PA and AP within each hospital**. Review
the view references, patient linkage and hospital codes before choosing
splits. Treat derived collections as part of the same source. The
following collections were reviewed for access and were not acquired.

- [PadChest](https://bimcv.cipf.es/bimcv-projects/padchest/) includes
  projection and acquisition fields. The provider requires a research
  use agreement. [PadChest-GR](https://bimcv.cipf.es/bimcv-projects/padchest-gr/)
  selects adult frontals and excludes suboptimal studies. It cannot
  provide independent evidence after development on PadChest.
- [BIMCV-COVID19](https://bimcv.cipf.es/bimcv-projects/bimcv-covid19/)
  includes radiographs from multiple centers, with
  [projection and acquisition information](https://github.com/BIMCV-CSUSP/BIMCV-COVID-19).
  The provider requires a formal request. Check which hospitals and
  patient groups overlap other BIMCV releases.
- [FORA](https://huggingface.co/datasets/Forithmus/FORA) includes PA,
  AP and lateral radiographs from Istanbul Medipol University hospitals.
  It infers some views from descriptions and removes institution fields.
  It requires an account and acceptance of its research terms. Treat it
  as a single network unless valid grouping information becomes available.
- [CASIA-CXR](https://www.casia-cxr.net/MRG.html) lists about 7,700 PA
  and 3,300 AP images. The full release requires an institutional email,
  a [formal request and signed agreement](https://www.casia-cxr.net/downloads.html).
  Its JPEGs could test projection after research conversion. They cannot
  establish transfer on native PNG files.
- The broader [MIDRC Data Commons](https://www.midrc.org/understanding-midrc-data)
  requires [registration](https://www.midrc.org/user-registration) and
  a [data use agreement](https://data.midrc.org/dashboard/Public/documentation/DUA.html).
  Verify that each proposed hospital and patient group is independent of
  the RICORD release already evaluated, even if collection names differ.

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
