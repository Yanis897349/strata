# Architecture

[The desktop binary](../src/main.rs) creates the GPUI application, opens one
window and owns its keyboard actions. Closing the last window quits the app.
On Linux, connect to the desktop session before opening a window. If the
display server is missing or unreachable, exit with guidance and omit its path.
The [verification tool](../xtask/src/main.rs) is a separate Cargo package.
It does not ship with the app.

## Offline boundary

The installed app must start and work without a connection, including on
the first run. Use bundled assets and explicitly installed local models.
Keep GPUI's default no-op HTTP client. Check new dependencies for background
requests, crash reporting, automatic updates and first-use downloads.

Opening a study must be an explicit local action. Treat filenames, metadata,
pixels, thumbnails, derived outputs and raw errors as sensitive. Keep them
out of logs, window titles, recent-file lists, caches and crash reports.
Use a short error category and recovery guidance when reporting a failure.

## When analysis is added

Keep image decoding, preprocessing and inference independent of GPUI. Start
with Rust modules and extract a crate when an actual consumer needs the boundary.
Keep training tools and their dependencies outside the desktop process.

1. Validate format, dimensions, frame counts and allocation sizes before
   decoding untrusted input. Preserve the source pixels. A display adjustment
   must never silently change model input.
2. Run decoding and inference on bounded background workers. Invalidate
   outstanding work when the study changes and discard stale completions.
3. Report image quality separately from possible findings. Represent unavailable,
   unsupported, failed and completed evaluation as distinct states. Clear prior
   results before starting a new study. A missing model cannot yield an all-clear.

Test these boundaries with synthetic inputs. For example, start study A,
switch to B, then finish A. B must never show A's output, even momentarily.
