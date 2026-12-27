# Viewing a radiograph

[Run Strata](../README.md#run-locally) and select **Test pattern**. This
generates a 12-bit grayscale target in memory. Try narrowing the window until
the steps at either end of the ramp merge. Press `R` to recover the original
display. The target is for trying the controls. It does not calibrate a monitor.

Choose **Open image** or drop one local file into the window. The file extension
doesn't matter. Cancelling the file picker preserves the current view and
lets any earlier load continue. Selecting a replacement clears the old image
immediately, even if the new one fails.

While an image opens, gray placeholders reserve space for the image and
controls. Choose **Cancel** or press `Esc` in the viewer to dismiss the load.
A read or codec already running may take time to return.

**Research only.** Strata makes no diagnostic findings.
The viewer keeps no study library, creates no thumbnails on disk and leaves
the file unchanged. Use approved local storage. Operating system file dialogs,
recent items, cloud sync, mounted volumes and screenshots are outside Strata's
control. An image may contain identifying text in the pixels.

## Controls

| Action | Pointer or keyboard |
| --- | --- |
| Open a file | `Ctrl+O` or `⌘O` |
| Adjust window and level | `W`, then drag right to widen or up to raise the level. Arrow keys adjust the same axes in steps of 1% of the current width. The inspector’s **−** and **+** buttons make the same adjustments in either tool. |
| Pan | `P`, then drag or use the arrow keys. |
| Zoom | Scroll or pinch over the image. `+`, `=` and `-` zoom around the center. |
| Fit | `F` centers the image and keeps it fitted as the window resizes. Grayscale settings stay in place. |
| 100% | `1` centers at one device pixel per source column. Vertical scale respects pixel aspect. |
| Invert | `I` toggles the displayed polarity. Padding stays black. |
| Original | `0` restores the opening window and curve while keeping the inversion setting. |
| Full range | `A` stretches the lowest and highest non-padding values in this image to the ends of the grayscale ramp. A single intensity maps to mid-gray. |
| Reset | `R` restores fit, the opening grayscale settings and the window/level tool. |
| Show or hide the inspector | `D` |
| Open or close image quality | `Q` or **Quality** in the footer |
| Show keyboard shortcuts | `?` opens the guide. Press `?` or `Esc` to return to the same view. |
| Reduce motion | Press `M` or use the switch in **Shortcuts** to keep the opening illustration and loading placeholders still and skip transitions for this session. |
| Close image | `Esc` closes an open guide or quality panel first, then the image. |
| Close window | `Ctrl+W` or `⌘W` quits the app. |

Use `Tab` and `Shift+Tab` to move between buttons. Press `Enter` or `Space`
to activate one. Hover over a toolbar control for its gesture or shortcut.
The footer shows the zoom and, when the adjustment controls are hidden,
the window width (**W**) and level (**L**).

The inspector opens automatically when there is room. Once you show or hide
it yourself, Strata keeps that choice until you quit. In a short window,
scroll inside the inspector or use `Page Up` and `Page Down` for image details.
Pressing `Tab` or `Shift+Tab` into the inspector brings the controls back
into view. The inspector and compact footer round width and level for display.
Very large or small values use scientific notation.

The histogram and grayscale ramp show the input range before windowing
and inversion. The highlighted bars mark the selected window. Bar heights
use a square-root scale so small peaks remain visible. **Updating display**
means the previous rendering is still visible.

## Image quality

After [local installation](models.md#install-locally), press `Q` to open
**Image quality**. On an eligible image, Strata first estimates whether
it is a chest X-ray and identifies the view locally. Opening a file alone
does not run a model.

- **Likely PA** means the model favors a posteroanterior chest view.
  Verify that this is an **upright adult PA chest X-ray in its original
  orientation** before choosing **Confirm PA & check**. If unsure, close the panel.
- A likely anteroposterior (AP) or lateral view, an unlikely chest X-ray,
  or an uncertain result stops here. No inspiration or rotation check runs.

The [view estimate](view-v1.md) can be wrong. It cannot establish age,
posture, orientation or suitability. A portable AP, pediatric image or even
a non-radiograph could still reach the confirmation step. The
[external comparison](view-v2.md#external-results) found large differences
in false PA offers across AP sources. Mirroring left
and right preserved the PA result on nearly all admitted PAs in the
[calibration experiment](view-v1.md#development-results).

Both models accept native 8-bit grayscale PNGs with square pixels, at least
512 pixels on both axes and a width-to-height ratio from 3:4 to 4:3.
Absent pixel spacing defaults to square. The viewer accepts more formats
than the model. DICOM, JPEG, packed PNG, 16-bit PNG and **Test pattern**
are display-only. Converting an unsupported file does not establish suitability.

The two checks use the original samples. Windowing, inversion, pan and zoom
leave the results unchanged. **Low inspiration** estimates how much of the
ninth posterior ribs lies outside the lungs. **Rotation** estimates asymmetry
between the medial clavicles and the spine. Each can return

- **Flagged** when the measurement reaches the research cutoff.
- **Below cutoff** when the measurement falls below it. Problems can still be missed.
- **Inconclusive** when contrast or estimated anatomy fails a plausibility check.

Hover over a result for its geometric index and cutoff. The **Quality details**
info button explains the current check or how to resolve a problem. Click it
or focus it and press `Enter` or `Space` to keep the explanation and both
readings visible. Closing the panel collapses the details.

The numbers describe anatomy and carry no probability interpretation.
Decisions use full precision. If the two values round to the same three
decimals, the panel says the index is near the cutoff. No flag establishes
a diagnosis, a need for another exposure or overall image quality.
See the [evidence and limitations](quality-v1.md).

Missing or damaged models and failed checks produce no measurement.
After installing or repairing the relevant model, select **Retry view**
to repeat screening or **Retry check** to repeat a previously confirmed check.
An unsupported or low-contrast image cannot be retried by changing the
display. Open another eligible image to run a new check.

Use **Cancel view** during screening or **Cancel check** during assessment.
Closing the panel or switching to the inspector with `D` also discards a
pending result. Reopen the panel to see a completed check. Opening a file
again clears the result and requires fresh confirmation. Strata keeps
results in memory only.

## Supported files

- **DICOM Part 10** with a single computed radiography (CR) or digital X-ray
  for presentation (DX) image. Strata accepts uncompressed Explicit or
  Implicit VR Little Endian, one MONOCHROME1 or MONOCHROME2 sample per pixel
  and 8 or 16 allocated bits. CR supports signed and unsigned samples. DX
  requires unsigned samples, 6–16 stored bits, identity rescaling and a
  usable window center and width.
- **Grayscale PNG and 8-bit JPEG** without transparency, animation or a
  required EXIF rotation or flip. Supply one complete image without trailing
  data. EXIF orientation, if present, must be a single valid tag with
  value 1. In a PNG, pixel density and EXIF must each appear at most once,
  before the image data. Use PNG exports without XMP or text-encoded EXIF
  profiles, which can specify a second orientation.
  In a JPEG, JFIF must be the first segment if present. Supply at most
  one EXIF block, before the first scan. PNG keeps 16-bit samples and expands
  packed grayscale to 8 bits. Strata respects PNG and JFIF pixel aspect ratios.
  It does not apply color profiles or gamma correction.
- **Limits** are 64 MiB per file, 8,192 pixels per side and 16,777,216
  pixels total. Memory, graphics limits and [DICOM structure checks](architecture.md#ingestion)
  can further restrict input.

DICOM opens with the first paired center and width. Strata supports LINEAR,
LINEAR_EXACT and SIGMOID. A CR image without a display transform opens over
the full possible range after rescaling. A raster export opens over the full
range of its decoded bit depth. If only a narrow band of values is present,
try **Full range** to reveal the contrast. **Original** restores the opening
window.

The viewer preserves stored orientation and maps the window to 8-bit
grayscale before scaling. Fit can hide fine detail. For square pixels, use
**100%** to view one image pixel per screen pixel. There is no true-size
calibration, measurement tool or overlay renderer.

Compressed DICOM, raw data sets without a Part 10 header, processing DX,
multi-frame data, color images, modality or presentation lookup tables,
VOI lookup tables without an alternative window, and display shutters are
unsupported. If an image fails, choose a compatible export or another viewer.
Changing the extension cannot convert the image.
