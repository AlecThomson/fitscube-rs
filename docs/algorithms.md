# Algorithm background

What fitscube-rs does when it combines single-plane FITS images into a cube,
extracts planes back out, and compresses a cube. It follows the conventions of
[`fitscube`](https://github.com/AlecThomson/fitscube), so cubes from either
tool are interchangeable.

## Combining images into a cube

The input is a list of FITS images, each holding one frequency channel (the
default) or one time step (`--time-domain`). The planes are sorted by
frequency or time and stacked along that axis. A 2D input gains a third axis;
an input that already has a FREQ (or TIME) axis is stacked along it.
`--ignore-spec` keeps the input order instead.

Every input header is checked against the first before anything is written:
the same pixel grid (`NAXIS1`/`NAXIS2`), the same axes in the same order (the
`CTYPE` of every axis) and the same Stokes parameter. The cube header is copied
from the first image, so a differing input is an error rather than a
mislabelled plane. An input may hold several planes of its own (a Stokes axis,
say) as long as they sit below the combine axis: each channel is written at a
fixed offset, so the frequency or time axis must vary slowest.

The cube is written to a hidden file next to the output and renamed into
place at the end, so a failed combine leaves no partial cube. With `--overwrite`
an existing output is removed before writing starts, as in fitscube.

## Frequency and time

- **Frequency** (default): a 2D image gives its frequency in `REFFREQ`. An
  image with a `FREQ` axis gives the frequency of its first pixel along that
  axis, from `CRVAL`, `CRPIX` and `CDELT` (or `CDi_i`, or `CDELTi * PCi_i`),
  with the FITS defaults for missing cards. `CUNIT` may be Hz, kHz, MHz or GHz;
  other units are an error. The cube gets a `FREQ` axis in Hz.
- **Time** (`--time-domain`): each image's `DATE-OBS`, as MJD seconds. The cube
  gets a `TIME` axis in seconds, with `MJDREF = 0` and `TIMESYS = 'UTC'`
  whatever time reference the inputs used.

`--spec-file` (one value per line) or `--specs` supply the values instead of
the headers. NaN or infinite values are an error.

## Even and uneven spacing

- **Evenly spaced** values (standard deviation of the steps below 1e-4, or for
  time a running drift under 2% of the mean step) become a linear axis:
  `CRVAL` is the first value and `CDELT` the median step.
- **Uneven** values cannot be described by one `CDELT`. The axis is written as
  `CTYPE = CHAN`, `CRVAL = 1`, `CDELT = 1` with a warning, so the header no
  longer records the frequencies or times. `combine_fits` returns them, and the
  CLI writes them to `OUT_CUBE.specs_Hz.txt` (or `.specs_s.txt`).

With `--create-blanks`, fitscube-rs builds a regular grid through the sorted
values instead, and fills the grid points that have no input with NaN planes.
For frequencies, the step divides the smallest gap, so it tries that gap over
1, 2, 3... and keeps the first step that puts every input within about 1 Hz at
1 GHz of a grid point. Images of uneven width, or either side of a gap between
bands, still make one cube.

For times, the step is always the cadence. Time-step images come from a regular
cadence, and a finer step would let almost any set of times fit within the
0.5 s tolerance. The step starts from the mean of the one-step gaps, since
wsclean writes `DATE-OBS` to 0.1 s and the smallest gap can come out short.
Times that do not sit on that grid are refused.

For both, each input's plane comes from adding up its gaps to the one before,
each rounded to a whole number of steps, so an error in the step does not build
up along a long run. A line fitted through every input then refines the step,
and the inputs are renumbered with it until their planes stop changing.

An input that is on the grid only within that tolerance is kept with a warning,
and `CSYERi` (the FITS systematic error of the axis) records the largest offset,
with a `HISTORY` card. The combine is refused if two inputs share a grid point,
or if no grid of at most 1000 channels per input holds every input.

## Per-channel beams (`BEAMS` table)

Radio images often carry a restoring beam (`BMAJ`, `BMIN`, `BPA`) that changes
from plane to plane.

- If every input has the same beam, it stays in the primary header.
- Otherwise fitscube-rs appends a CASA `BEAMS` binary table with one row per
  channel: `BMAJ` and `BMIN` in arcsec, `BPA` in degrees, and `CHAN`/`POL`,
  0-based indices into the cube's frequency and Stokes axes. It sets
  `CASAMBM = T` and removes the single-beam cards. Only single-Stokes cubes are
  supported; a multi-Stokes cube with varying beams is refused before any data
  are written.
- Beams follow the planes when they are sorted, and blank channels get a NaN
  beam. The beam of any input counts, not only the first.
- CASA cannot read NaN, so a NaN beam is stored as `numpy.finfo(float32).tiny`,
  as is a beam with a zero axis.

### Zero beams

wsclean writes `BMAJ = BMIN = 0` for a plane with no fitted PSF. With
`-fit-spectral-pol`, channels that were not imaged hold the model image, which
looks like data but is not comparable to the rest of the cube. By default these
planes are blanked with NaN, with a warning naming the channels;
`--no-blank-zero-beams` (`blank_zero_beams=False`) keeps them.

## Bounding-box trimming

`--bounding-box` finds the smallest rectangle holding every finite pixel of
every input, crops all planes to it, and shifts `CRPIX1/2` to match.
`--invalidate-zeros` treats exact zeros as blank, so zero-padded borders are
trimmed too.

From Python, compute the box once with `get_common_bounding_box` and pass it as
`combine_fits(..., bounding_box=box)` to put several cubes (an image cube and
its weights, say) on the same pixel grid.

## Precision

`--floating {32,64}` sets the output to float32 (BITPIX -32) or float64
(BITPIX -64), the only float widths FITS defines. By default the cube keeps
the input BITPIX.

An integer cube copies the stored integers, so every input must share BITPIX,
`BSCALE`, `BZERO` and `BLANK`, which the cube keeps. Blank channels and
`--invalidate-zeros` produce NaN, which an integer cube cannot hold, so they
need `--floating`. A float cube made from integer inputs decodes them, with
`BLANK` pixels as NaN.

## Plane extraction

`extract` reads one plane of a cube (`--channel-index` or `--time-index`) and
writes it as an image with the same axes, the extracted axis now of length 1.
That axis gets `CRPIX = 1` and the plane's own `CRVAL`. Stored values are
copied as they are, so integer cubes extract exactly. If the cube has a
`BEAMS` table, the plane's beam goes into `BMAJ`/`BMIN`/`BPA` and `CASAMBM` is
removed. `--hdu-index` picks the HDU, which may be an image extension.

`extract_planes_from_cube` (Python and Rust) writes every plane to its own
file, reading the beam table once. It splits along FREQ or TIME, whichever has
more than one plane.

## Compression

`compress` writes the cube one of four ways, the same as fitscube 2.10:

- `gzip` and `pgzip` gzip the whole file to `.fits.gz`. `pgzip` gzips 8 MB
  chunks across threads, as separate gzip members that any gzip reader joins.
- `tile-gzip` and `tile-rice` write `.fits.fz`, the tile-compressed format
  `fpack` writes, with the image in HDU 1 and the other HDUs (the beam table)
  after it. Tiles are bands of 64 full-width rows.
  - `tile-gzip` (GZIP_2) is lossless.
  - `tile-rice` (RICE_1) first quantises each tile to `--quantize-level` steps
    per noise sigma, with CFITSIO's quantisation and subtractive dithering.
    Blank pixels stay blank. A tile with no noise, such as a constant one, is
    stored exactly instead.

The tiles are compressed across threads but written in order, so the output
does not depend on the thread count. Threads share out tiles, not planes, so a
2D image or a cube of a few planes still uses every thread. Planes are read
ahead in batches of up to about 1 GB, and never less than one plane, so a cube
of very large planes holds only one or two at a time. The dither seed (`ZDITHER0`) comes from
the middle plane, as in fitscube, so the same cube gives the same file, and a
cube that changed (for instance by being quantised once already) is dithered
afresh.

`tile-rice` values differ slightly from fitscube's. astropy fills blank pixels
before it estimates the noise of a tile, while `fitscubers` skips them, so the two
pick slightly different quantisation steps. The error is the same size, about
`sigma / quantize_level / sqrt(12)`.

`decompress` writes plain FITS back, decompressing planes across threads. A
cube that was quantised is marked `FCLOSSY = T`, with `FCQLEVEL` and a
`HISTORY` card, and `tile-rice` refuses such a cube unless given
`--allow-requantize`, since every round of quantising adds a new error. How to
read compressed cubes without decompressing them, and their pitfalls, is in
[fitscube's README](https://github.com/AlecThomson/fitscube#compressed-cubes).
