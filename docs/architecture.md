# Architecture

[The desktop binary](../src/main.rs) starts GPUI and opens one
[viewer](../src/viewer.rs). Closing the last window quits the app. On Linux,
connect to the desktop session before opening a window. If the display server
is missing or unreachable, exit with guidance and omit its path.

The desktop package owns GPUI. [`strata-core`](../core/Cargo.toml) owns
imaging and quality checks. A [workspace test](../xtask/tests/architecture.rs)
rejects GPUI anywhere in the core dependency graph, including dependencies
specific to a feature, target or example. The parity example and the separate
[verification tool](../xtask/src/main.rs) are for development only.

Use the desktop's title bar where available. When a compositor leaves
[decorations](../src/viewer/decorations.rs) to the app, follow its button
layout and supported controls. GPUI reports changes to this arrangement
independently of resize events. Untiled edges handle resizing before the
image can receive a drag.

## Offline boundary

The installed app must start and work without a connection, including on
the first run. Use bundled assets and keep GPUI's default no-op HTTP client.
Check new dependencies for background requests, crash reporting, automatic
updates and first-use downloads.

Opening a file requires a local picker selection or drop. The app neither
scans the surrounding directory nor follows references in the file. Treat
filenames, metadata, pixels, thumbnails, derived outputs and raw errors as
sensitive. Keep them out of logs, window titles, recent-file lists, disk
caches and crash reports. The UI receives a short error category and offers
recovery guidance. The app cannot enforce operating system storage policies
or guarantee erasure of process or GPU memory.

## Ingestion

[Imaging](../core/src/imaging/mod.rs) and model loading share a
[bounded reader](../core/src/file.rs). It checks a regular file before and
after opening, supports cancellation between blocks and rejects changed
lengths. A selected image can follow a file link. An installed model must
be a regular file at the specified path. On Unix the open itself is
nonblocking and refuses a final symlink for a model.
Imaging dispatches by content and checks the file and dimension limits
before allocating sample buffers. The desktop embeds the [image rules](../core/image-rules.json)
at build time. Python reads the same file when preprocessing images. A
[Part 10 prefix](https://dicom.nema.org/medical/dicom/current/output/chtml/part10/chapter_7.html)
at byte 128 takes priority because the preamble can resemble another file.
The [raster path](../core/src/imaging/raster.rs) checks dimensions and channels
before decoding. PNG readers can discard or overwrite duplicate metadata.
Check [chunk order and uniqueness](https://www.w3.org/TR/png-3/#5ChunkOrdering)
before either reader can make that choice. Reject repeated pixel density
or EXIF chunks and any that follow image data. Verify checksums through
the end marker.

Check the [primary TIFF directory](https://www.itu.int/itudoc/itu-t/com16/tiff-fx/docs/tiff6.pdf#page=14)
for at most one orientation tag, a single SHORT with value 1. An invalid
tag can look absent to a decoder. Skip thumbnails and unrelated fields.
Pillow can also take orientation from a PNG text profile. Reject the
listed profile keywords in both readers without decompressing or parsing
the profile. Ignore other text and ICC profiles.

The JPEG decoder can retain only the last EXIF block. Walk the
[JPEG markers](https://www.w3.org/Graphics/JPEG/itu-t81.pdf#page=35)
through the end of the file, skipping length-delimited payloads and
stuffed scan bytes. Accept JFIF density only in the first segment and
at most one EXIF block before the first scan. Use strict decoding because
recovery can fill a truncated scan even if the file has an end marker.
Reject animations, transparency, required rotations or flips, and trailing
bytes after either format.

The [DICOM reader](../core/src/imaging/dicom/reader.rs) uses
[VynaDCM core](https://docs.rs/vyna-dcm-core/0.6.1/vyna_dcm_core/) for the
dictionary, value representations, transfer syntaxes and UIDs. A small
borrowed reader limits parsing to the supported subset. We evaluated
[dicom-parser 0.10.1](https://docs.rs/dicom-parser/0.10.1/dicom_parser/).
Its dependency graph failed the repository's unmaintained-crate check for
[encoding](https://rustsec.org/advisories/RUSTSEC-2021-0153.html) and
[chrono](https://rustsec.org/advisories/RUSTSEC-2026-0543.html). Reassess a
maintained general reader before extending the transfer syntax list.

1. Read group 0002 as Explicit VR Little Endian, validate the declared group
   length, and select the data set encoding from its Transfer Syntax UID.
   Require matching file and data set SOP Class and Instance UIDs. Only
   [CR and presentation DX storage](https://dicom.nema.org/medical/dicom/current/output/chtml/part04/sect_B.5.html)
   enter the display path.
2. Require ordered, unique top-level elements and check lengths against
   remaining bytes. Skip defined-length values by length. Walk undefined
   [sequences and items](https://dicom.nema.org/medical/dicom/current/output/chtml/part05/sect_7.5.html)
   by delimiter so an embedded icon cannot supply the main pixels. Limit
   traversal to 65,536 headers and 32 nested undefined-length containers.
   Keep a temporary sorted index of borrowed top-level slices. Interpret
   only display-related fields and the UIDs used for consistency checks.
   Limit text reads to 1,024 bytes per field and decimal magnitudes to 10⁹.
   The reader does not validate the entire information object.
3. [Decode](../core/src/imaging/dicom.rs) the exact expected pixel length, allowing
   the final even-length pad byte. Mask unused high bits, preserve the
   [stored values](https://dicom.nema.org/medical/dicom/current/output/chtml/part05/chapter_8.html)
   as immutable 16-bit codes and interpret signed samples at their stored
   precision. Discard the file bytes and identifiers after decoding.

## Display pipeline

Exclude [pixel padding](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.7.5.html)
in the stored domain, then apply slope and intercept. Reject all-padding
images and rescaling that loses the precision of a stored step. Without a
VOI transform, [CR](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_A.2.3.html)
uses an identity window over the [possible modality range](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.11.html),
including for negative slopes. The histogram and **Full range** use the
observed non-padding values. A constant image maps to mid-gray in this mode.

Build a lookup table over the stored codes for the selected
[VOI function](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.11.2.html).
The [window implementation](../core/src/imaging/window.rs) shares one interval
between the grayscale mapping and histogram markers. LINEAR is the
default when the function is absent or
[empty](https://dicom.nema.org/medical/dicom/current/output/chtml/part05/sect_7.4.5.html).
It uses the half-sample center offset and a width-one threshold. Scale to
the output range before dividing so exact half-gray steps round consistently.
LINEAR_EXACT and SIGMOID have separate mappings.

Use the first paired center and width even if a table is also offered.
Reject table-only VOI and unsupported transformations.
[Presentation DX](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.8.11.3.html)
requires a VOI transform, so a usable pair is mandatory here. Invert
MONOCHROME1 once. A supplied presentation LUT shape must agree with the
photometric interpretation. Pixel Intensity Relationship Sign describes
acquisition and does not control display. User inversion is independent.
Padding remains black.

[The camera](../src/viewer/camera.rs) applies the row-to-column pitch ratio
from [Pixel Spacing](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_10.7.html),
then Imager Pixel Spacing, Nominal Scanned Pixel Spacing or the integer
[Pixel Aspect Ratio](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.7.6.3.3.html).
Skip empty fields and zero spacing on a one-pixel axis. For
[PNG pHYs](https://www.w3.org/TR/png-3/#11pHYs) and
[JPEG JFIF](https://www.w3.org/Graphics/JPEG/jfif.pdf), divide horizontal
by vertical density to get the same pitch ratio. Accept ratios from 0.01
through 100 and default to square pixels when no ratio is available.
The UI preserves the encoded orientation and makes no laterality inference.
Zoom accounts for screen density. Snap the painted origin to a device pixel
so centering in an odd-sized viewport cannot resample a 100% view.

## Responsiveness and memory

The [background executor](https://gpui.rs/docs/concepts/async/) runs file I/O,
decode, histogram generation and grayscale remapping. One display worker
derives its next job from the current selection or the gap between requested
and displayed settings. The foreground owns the screen and last completed
frame. A drag can show intermediate frames. A discrete change such as reset
or inversion invalidates superseded work. A new selection or cancellation
also releases the prior image. Late results, including errors, cannot
change their replacement or dismiss a newer picker. Opening a picker ends
the current drag. Dismissing it leaves an existing load alone, whichever
finishes first. Block checks permit cooperative cancellation. A blocking
read or codec call can finish later.

[The viewport](../src/viewer/ui/viewport.rs) paints an opaque BGRA8
[RenderImage](https://github.com/zed-industries/gpui/blob/531fd5df2f7fb9c6f8406f885c5254dfa5755ba9/crates/gpui/src/assets.rs#L42-L80)
on a clipped canvas. It passes the entire destination to
[paint_image](https://github.com/zed-industries/gpui/blob/531fd5df2f7fb9c6f8406f885c5254dfa5755ba9/crates/gpui/src/window.rs#L5917-L6029)
to avoid rounding a cropped source rectangle to whole texels. Pan, zoom and
resize reuse the texture. Grayscale changes replace it and request eviction
of the old atlas entry. GPUI handles upload during paint. Upload errors are
reported only if the failing frame is still current.

GPUI 0.3 uses linear texture filtering for scaling in
[Metal](https://github.com/zed-industries/gpui/blob/531fd5df2f7fb9c6f8406f885c5254dfa5755ba9/crates/gpui_platform_apple/src/shaders.metal#L744-L753),
[wgpu](https://github.com/zed-industries/gpui/blob/531fd5df2f7fb9c6f8406f885c5254dfa5755ba9/crates/gpui_renderer_wgpu/src/wgpu_renderer.rs#L1201-L1206)
and [Direct3D 11](https://github.com/zed-industries/gpui/blob/531fd5df2f7fb9c6f8406f885c5254dfa5755ba9/crates/gpui_renderer_d3d11/src/directx_renderer.rs#L1110-L1118).
This means interpolation happens **after** windowing to 8 bits. Fit can
hide fine detail. For a rendering regression check, use a square-pixel
generated target at 100% and compare the visible region of a GPUI headless
capture with the same region of the display buffer. Exercise odd and even
viewport sizes, inversion and different screen densities. This checks the
framebuffer, without making assumptions about a physical monitor.

At the pixel cap, stored samples use 32 MiB and each display buffer uses
64 MiB. Peak usage also includes file bytes, decoder scratch space, overlapping
frames and GPU textures. Measure on target adapters before raising limits
or introducing tiling. The [dataset guide](datasets.md) explains how to pick
representative generated sizes.

## Interaction choices

- The [opening screen](../src/viewer/ui/landing.rs) has one primary action
  and one hint covering file types and drag and drop. Add supporting text
  when it helps someone take the next step, such as using a gesture or
  recovering from an error. See the guidance on
  [empty states](https://www.carbondesignsystem.com/building-blocks/core/patterns/empty-states)
  and [hint text](https://design-system.service.gov.uk/patterns/question-pages/#hint-text).
- The [film illustration](../src/viewer/film.rs) appears only on the empty
  screen. The initial light sweep reveals bundled vector artwork. GPUI then
  moves the cached layers together without running layout on every breath.
  Opening an image removes the illustration and its animations.
- The [loading skeleton](../src/viewer/skeleton.rs) reserves the viewer's
  layout while a selection is queued or decoding. It shares the viewport
  and [inspector](../src/viewer/inspector.rs) layout with the loaded image.
  Placeholders use no image data and expose no actions. The opening status
  and Cancel button remain accessible.
  The [synchronized shimmer](https://fluent2.microsoft.design/components/web/react/core/skeleton/usage)
  ends as soon as a frame, failure or cancellation arrives. Grayscale
  adjustments keep the last completed image visible.
- In [Wiedenbeck’s study](https://doi.org/10.1080/014492999119129), novices
  completed tasks faster on first use when buttons had text labels. As space
  shrinks, the toolbar prioritizes labels for window/level and pan. Compact
  controls keep accessible names, tooltips and a [shortcut guide](viewer.md#controls).
- Keep [keyboard focus visible](https://www.w3.org/WAI/WCAG22/Understanding/focus-not-obscured-minimum.html).
  The inspector accepts input only when fully open. Scrolling its controls
  away releases their focus. Tabbing back reveals them. The
  [Escape bindings](../src/viewer/interaction.rs) distinguish closing the
  guide or quality panel, cancelling a load and closing an image. Check
  which panel is active before handling a delayed close or stepper action.
- [Short transitions](https://learn.microsoft.com/en-us/windows/apps/design/motion/timing-and-easing)
  give feedback on controls. The inspector can reverse direction mid-slide.
  While closing, the dock remembers which panel to draw without holding on
  to the study. Its width changes the viewport without blending image frames
  or queuing new grayscale work. [Reduced motion](https://www.w3.org/WAI/WCAG22/Understanding/animation-from-interactions.html)
  skips the transitions and keeps the loading placeholders still. This setting
  lasts for the current session.
- [OHIF](https://docs.ohif.org/user-guide/viewer/toolbar/) separates active
  tools and provides a full reset. Strata exposes window/level and pan,
  keeps scroll zoom available in either mode and follows
  [RadiAnt's drag directions](https://www.radiantviewer.com/dicom-viewer-manual/change_brightness_contrast.html).
- [Weasis](https://weasis.org/en/tutorials/lut/) prioritizes file presets.
  The viewer keeps the opening window recoverable and distinguishes
  [fit, pixel zoom and calibrated size](https://weasis.org/en/tutorials/zoom/).
  Only the first two are implemented.
- [3D Slicer](https://slicer.readthedocs.io/en/v5.12.0/user_guide/modules/dicom.html)
  indexes studies for multi-file navigation. A one-image workflow lets
  Strata avoid a persistent database of file locations and study metadata.

## Local quality checks

The desktop and [parity probe](../core/examples/check_quality.rs) share the same
[imaging](../core/src/imaging/mod.rs) and [quality](../core/src/quality.rs) library.
They build the [versioned input](models.md#bring-a-model-to-the-desktop)
from immutable stored samples. The PNG decoder preserves the original bit
depth and checks pixel aspect before casting to display precision. A packed
image expanded for display cannot enter as native 8-bit. Eligibility belongs
to the study. Display settings, textures, metadata text and file paths never
enter the graph.

The [quality panel](../src/viewer/assessment.rs) starts a
[view screen](../core/src/quality/view.rs) on first opening with an eligible image.
Only a likely PA can offer confirmation. Only confirmation or a retry of
that confirmed check can load the quality graph. Missing, rejected, failed
and uncertain screens block measurements. Closing a completed screen and
reopening it reuses the decision for that image. Confirmation, retry and
cancellation carry a revision that changes on every panel opening and
analysis transition. Display edits leave it unchanged. The viewer checks
the revision, visible panel and action allowed by the current stage
together. Even a second opening of the same file requires fresh confirmation.

Rust embeds the [quality contract](../training/quality-v1.json) for input
geometry, plausibility limits and the rotation cutoff. The inspiration
cutoff comes from the graph. The [view contract](../training/view-v1.json)
sets separate positive and negative thresholds for chest, frontal and PA.
An uncertain parent blocks all finer decisions. Both contracts identify
one specific export. The [runtime](../core/src/quality/runtime.rs) reads
a regular file from an absolute local path, bounded to 2 MiB for view or
16 MiB for quality. It checks the compiled SHA-256 pin and passes the same
bytes to [RTen](https://docs.rs/rten/0.28.0/rten/struct.Model.html).
Before inference it requires a single FP32 input and output with the
expected names and fixed shapes. It checks the actual result shape and
values before returning a decision or measurement.
Each ONNX graph is self-contained, with one CPU thread, no Python process,
runtime download or model discovery. Training and the private evaluation
probe are separate tools. The optional `view-comparison` feature adds a
second compiled view contract for the [private probe](../core/examples/check_quality.rs).
The research protocol requires an explicit absolute model path. It never
searches the desktop model directory. Each loaded network supplies its
own thresholds and contract digest. The client checks that digest before
sending any pixels and checks the model version before counting results.
The viewer has no protocol switch or fallback to the research candidate.
Research DICOM conversions run only in the external evaluation pipeline.

Display and analysis use the same [worker lifecycle](../src/viewer.rs)
with independent cancellation tokens. Check for cancellation between rows
and around blocking operations. A running kernel can finish after
cancellation. Hold the slot until its callback returns and accept the
result only for the original source, a live token and the matching stage.
A new study's screen can wait for the worker. Replacing the selection
drops the prior result. Closing the panel cancels pending work and preserves
completed checks for that image.

The panel keeps the view confirmation, current status and research warning
visible. Hovering over a result shows its measurement. The info button
reveals the same values and contextual help by keyboard or pointer. Assistive
technology can read these details even when collapsed. Changing a hint
dismisses its tooltip without moving button focus.

Missing, incompatible, failed, cancelled and unsupported checks have distinct
messages. The panel and command handler share the same action for each state,
so a retry cannot confirm a new image. Reject invalid graph outputs. Each
anatomical estimate can be inconclusive independently. The UI exposes neither
disease findings nor an overall pass. Test replacement, cancellation and
failures with generated inputs.
