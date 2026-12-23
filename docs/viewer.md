# Viewing a radiograph

[Run Strata](../README.md#run-locally) and select **Test pattern**. This
generates a 12-bit grayscale target in memory. Try narrowing the window until
the steps at either end of the ramp merge. Press `R` to recover the original
display. The target is for trying the controls. It does not calibrate a monitor.

Choose **Open image** or drop one local file into the window. The file extension
doesn't matter. Cancelling the picker leaves the current view intact. Selecting
a replacement clears the old image immediately, even if the new one fails.
During opening, **Cancel** or `Esc` dismisses the request. A read or codec
already running may take time to return.

**Research only.** Strata makes no quality assessment or diagnostic findings.
The viewer keeps no study library, creates no thumbnails on disk and leaves
the file unchanged. Use approved local storage. Operating system file dialogs,
recent items, cloud sync, mounted volumes and screenshots are outside Strata's
control. An image may contain identifying text in the pixels.

## Controls

| Action | Pointer or keyboard |
| --- | --- |
| Open a file | `Ctrl+O` or `⌘O` |
| Adjust window and level | `W`, then drag right to widen or up to raise the level. Arrow keys adjust the same axes in steps of 1% of the current width. |
| Pan | `P`, then drag or use the arrow keys. |
| Zoom | Scroll or pinch over the image. `+`, `=` and `-` zoom around the center. |
| Fit | `F` centers the image and keeps it fitted as the window resizes. Grayscale settings stay in place. |
| 100% | `1` centers at one device pixel per source column. Vertical scale respects pixel aspect. |
| Invert | `I` toggles the displayed polarity. Padding stays black. |
| Original | `0` restores the opening window and curve while keeping the inversion setting. |
| Full range | `A` stretches the lowest and highest non-padding values in this image to the ends of the grayscale ramp. A single intensity maps to mid-gray. |
| Reset | `R` restores fit, the opening grayscale settings and the window/level tool. |
| Close image | `Esc` returns to the opening screen. |
| Close window | `Ctrl+W` or `⌘W` quits the app. |

Use `Tab` and `Shift+Tab` to move between buttons. Press `Enter` or `Space`
to activate one. Enlarge the window to see the inspector. Its histogram
shows the distribution before windowing, with square-root-scaled bar heights
so small peaks remain visible. The highlight shows the selected window.
**Updating display** means the previous rendering is still visible.

## Supported files

- **DICOM Part 10** with a single computed radiography (CR) or digital X-ray
  for presentation (DX) image. Strata accepts uncompressed Explicit or
  Implicit VR Little Endian, one MONOCHROME1 or MONOCHROME2 sample per pixel
  and 8 or 16 allocated bits. CR supports signed and unsigned samples. DX
  requires unsigned samples, 6–16 stored bits, identity rescaling and a
  usable window center and width.
- **Grayscale PNG and 8-bit JPEG** without transparency, animation or a
  required EXIF rotation or flip. Supply one complete image without trailing
  data. PNG keeps 16-bit samples and expands packed grayscale to 8 bits.
  Strata respects PNG and JFIF pixel aspect ratios. It does not apply color
  profiles or gamma correction.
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
