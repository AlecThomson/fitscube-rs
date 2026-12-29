//! FITS tile compression (`.fits.fz`), in the layout fitscube and fpack write.
//!
//! Planes are read as raw bytes, their tiles compressed across threads, and the
//! table and heap written in plane order, so the output does not depend on the
//! thread count.
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::mpsc::sync_channel;

use fitsio_pure::compat::FitsFile;
use fitsio_pure::compress::NoisePixel;
use fitsio_pure::hdu::HduInfo;
use fitsio_pure::header::Header;
use fitsio_pure::value::Value;
use flate2::{Compression, GzBuilder};
use rayon::prelude::*;

use crate::error::{FitsCubeError, Result};
use crate::header::{keep_card, key_bool};
use crate::input::{open_input, plain_image};
use crate::quantize::{NULL_VALUE, quantise, rice};

/// How the tiles are compressed.
#[derive(Clone, Copy, Debug)]
pub(crate) enum TileCodec {
    /// Lossless: shuffled bytes, gzipped.
    Gzip2 { level: u32 },
    /// Lossy: quantised to `level` steps per noise sigma, then Rice coded.
    Rice1 { level: f32 },
}

/// The settings of one tile compression run.
pub(crate) struct TileSettings {
    pub codec: TileCodec,
    /// (rows, columns) of a tile. Defaults to bands of 64 full-width rows.
    pub tile_shape: Option<(usize, usize)>,
    pub dither_seed: Option<u32>,
}

/// The float types a tile may hold.
trait TileFloat: NoisePixel + Into<f64> {
    fn from_be(bytes: &[u8]) -> Self;
}

impl TileFloat for f32 {
    fn from_be(bytes: &[u8]) -> Self {
        Self::from_be_bytes(bytes.try_into().unwrap())
    }
}

impl TileFloat for f64 {
    fn from_be(bytes: &[u8]) -> Self {
        Self::from_be_bytes(bytes.try_into().unwrap())
    }
}

/// One compressed tile: a row of the table.
#[derive(Default)]
struct Tile {
    data: Vec<u8>,
    /// Gzipped raw values, for a tile that could not be quantised.
    gzip_data: Vec<u8>,
    scale: f64,
    zero: f64,
}

/// The cube being compressed.
struct Source {
    file: File,
    /// Byte offset of the data unit.
    data_start: u64,
    /// `dims[0]` = NAXIS1.
    dims: Vec<usize>,
    bitpix: i64,
    /// Header cards worth keeping.
    cards: Header,
    extend: bool,
}

impl Source {
    fn plane_bytes(&self) -> usize {
        self.dims[0] * self.dims[1] * self.bitpix.unsigned_abs() as usize / 8
    }

    fn n_planes(&self) -> usize {
        self.dims[2..].iter().product()
    }

    fn read_plane(&self, index: usize, buf: &mut Vec<u8>) -> Result<()> {
        buf.resize(self.plane_bytes(), 0);
        let offset = self.data_start + (index * self.plane_bytes()) as u64;
        read_at(&self.file, buf, offset)?;
        Ok(())
    }
}

/// The tiles of one plane in table order, and their (rows, columns).
struct Layout {
    ny: usize,
    nx: usize,
    tile: (usize, usize),
}

impl Layout {
    fn tiles(&self) -> impl Iterator<Item = (usize, usize, usize, usize)> + '_ {
        (0..self.ny).step_by(self.tile.0).flat_map(move |y| {
            (0..self.nx).step_by(self.tile.1).map(move |x| {
                (
                    y,
                    (y + self.tile.0).min(self.ny),
                    x,
                    (x + self.tile.1).min(self.nx),
                )
            })
        })
    }

    fn tiles_per_plane(&self) -> usize {
        self.ny.div_ceil(self.tile.0) * self.nx.div_ceil(self.tile.1)
    }
}

/// Header facts for the compression guards: BITPIX and FCLOSSY of the image.
pub(crate) fn image_kind(cube: &Path) -> Result<(i64, bool)> {
    let fptr = FitsFile::open(cube)?;
    let (bitpix, _) = plain_image(fptr.parsed()?.primary())?;
    let lossy = key_bool(&fptr, &fptr.primary_hdu()?, "FCLOSSY")?;
    Ok((bitpix, lossy.unwrap_or(false)))
}

/// Whether any HDU of `cube` is a tile-compressed image.
pub(crate) fn has_compressed_hdu(cube: &Path) -> Result<bool> {
    Ok(FitsFile::open(cube)?
        .parsed()?
        .iter()
        .any(|hdu| matches!(hdu.info, HduInfo::CompressedImage { .. })))
}

/// Tile-compress the float image in the primary HDU of `cube` into `output`,
/// then copy the other HDUs after it.
pub(crate) fn tile_compress(
    cube: &Path,
    output: &Path,
    settings: &TileSettings,
    threads: usize,
) -> Result<()> {
    let source = open_source(cube)?;
    if source.dims.len() < 2 {
        return Err(FitsCubeError::UnsupportedNaxis(source.dims.len() as i64));
    }
    let (ny, nx) = (source.dims[1], source.dims[0]);
    let layout = Layout {
        ny,
        nx,
        tile: settings.tile_shape.unwrap_or((64.min(ny), nx)),
    };
    let n_planes = source.n_planes();
    let n_rows = n_planes * layout.tiles_per_plane();
    let seed = match settings.dither_seed {
        Some(seed) => seed,
        None => {
            // Seeded from the data, so output is reproducible, yet recompressing
            // changed (e.g. already quantised) data dithers afresh. A fixed seed
            // would line up the errors of repeated quantisation.
            let mut middle = Vec::new();
            source.read_plane(n_planes / 2, &mut middle)?;
            let mut crc = flate2::Crc::new();
            crc.update(&middle);
            crc.sum() % 10000 + 1
        }
    };
    let table = TableHeader {
        source: &source,
        layout: &layout,
        codec: settings.codec,
        n_rows,
        seed,
    };

    let mut out = BufWriter::with_capacity(8 << 20, File::create(output)?);
    // Empty, as the compressed image goes in an extension
    out.write_all(&Header::primary(8, &[])?.to_bytes()?)?;
    let table_start = out.stream_position()?;
    let mut descriptors = vec![0u8; n_rows * table.row_width()];
    let mut max_lengths = [0usize; 2];
    let placeholder = table.header(0, max_lengths)?;
    out.write_all(&placeholder)?;
    out.write_all(&descriptors)?;

    // Tiles, not planes, are the unit of work, so a 2D image or a cube of a few
    // planes still uses every thread. A batch holds enough tiles to keep the
    // threads busy, within a memory budget: at least one plane is read at a
    // time, and only as many as fit the budget beyond that.
    let threads = threads.max(1);
    let per_plane = layout.tiles_per_plane();
    let want = (4 * threads).div_ceil(per_plane).clamp(1, 2 * threads);
    let batch = want.min((READ_BUDGET / source.plane_bytes().max(1)).max(1));
    let mut heap_size = 0usize;
    std::thread::scope(|scope| -> Result<()> {
        let (tx, rx) = sync_channel::<Vec<Tile>>(1);
        let width = table.row_width();
        let rice = table.is_rice();
        let (out, descriptors) = (&mut out, &mut descriptors);
        let (heap_size, max_lengths) = (&mut heap_size, &mut max_lengths);
        let writer = scope.spawn(move || -> Result<()> {
            let mut row = 0;
            for tiles in rx {
                for tile in tiles {
                    let cells = &mut descriptors[row * width..(row + 1) * width];
                    let columns = if rice { 2 } else { 1 };
                    for (col, data) in [&tile.data, &tile.gzip_data]
                        .into_iter()
                        .enumerate()
                        .take(columns)
                    {
                        let offset = if data.is_empty() { 0 } else { *heap_size };
                        cells[col * 16..col * 16 + 8]
                            .copy_from_slice(&(data.len() as i64).to_be_bytes());
                        cells[col * 16 + 8..col * 16 + 16]
                            .copy_from_slice(&(offset as i64).to_be_bytes());
                        max_lengths[col] = max_lengths[col].max(data.len());
                        out.write_all(data)?;
                        *heap_size += data.len();
                    }
                    if rice {
                        cells[32..40].copy_from_slice(&tile.scale.to_be_bytes());
                        cells[40..48].copy_from_slice(&tile.zero.to_be_bytes());
                    }
                    row += 1;
                }
            }
            Ok(())
        });

        // Compressed here rather than in the spawned thread, which would leave
        // the caller's thread pool
        let produced = (|| -> Result<()> {
            let tiles: Vec<_> = layout.tiles().collect();
            let mut planes: Vec<Vec<u8>> = Vec::new();
            for start in (0..n_planes).step_by(batch) {
                let indices: Vec<usize> = (start..(start + batch).min(n_planes)).collect();
                planes.resize_with(indices.len(), Vec::new);
                planes
                    .par_iter_mut()
                    .zip(&indices)
                    .try_for_each(|(buf, &plane)| source.read_plane(plane, buf))?;
                let compressed = (0..indices.len() * per_plane)
                    .into_par_iter()
                    .map(|k| {
                        let (p, t) = (k / per_plane, k % per_plane);
                        let row = indices[p] * per_plane + t;
                        compress_tile(
                            &planes[p],
                            layout.nx,
                            tiles[t],
                            settings.codec,
                            row,
                            seed,
                            source.bitpix,
                        )
                    })
                    .collect::<Result<Vec<_>>>()?;
                // A failed writer drops the channel; its error is the one returned
                if tx.send(compressed).is_err() {
                    return Err(FitsCubeError::Cancelled);
                }
            }
            Ok(())
        })();
        drop(tx);
        writer.join().map_err(|_| FitsCubeError::WorkerPanic)??;
        produced
    })?;

    let end = out.stream_position()?;
    out.write_all(&vec![0u8; (2880 - end as usize % 2880) % 2880])?;
    // Only fixed-width values change, but a header that grew would overwrite the table
    let header = table.header(heap_size, max_lengths)?;
    if header.len() != placeholder.len() {
        return Err(FitsCubeError::Other(
            "the table header grew past its placeholder".into(),
        ));
    }
    out.seek(SeekFrom::Start(table_start))?;
    out.write_all(&header)?;
    out.write_all(&descriptors)?;
    out.into_inner().map_err(|e| e.into_error())?.sync_all()?;

    copy_other_hdus(cube, output, &[0])
}

fn open_source(cube: &Path) -> Result<Source> {
    let fptr = FitsFile::open(cube)?;
    let hdu = fptr.parsed()?.primary();
    let (bitpix, dims) = plain_image(hdu)?;
    let primary = fptr.primary_hdu()?;
    let mut cards = primary.read_header(&fptr)?;
    cards.retain(|name| keep_card(name, bitpix));
    Ok(Source {
        cards,
        file: File::open(cube)?,
        data_start: hdu.data_start as u64,
        dims: dims.to_vec(),
        bitpix,
        extend: key_bool(&fptr, &primary, "EXTEND")?.unwrap_or(false),
    })
}

/// The binary-table header of the compressed image.
struct TableHeader<'a> {
    source: &'a Source,
    layout: &'a Layout,
    codec: TileCodec,
    n_rows: usize,
    seed: u32,
}

impl TableHeader<'_> {
    fn is_rice(&self) -> bool {
        matches!(self.codec, TileCodec::Rice1 { .. })
    }

    /// Two 64-bit descriptors per heap column, then ZSCALE and ZZERO.
    fn row_width(&self) -> usize {
        if self.is_rice() { 48 } else { 16 }
    }

    fn header(&self, heap_size: usize, max_lengths: [usize; 2]) -> Result<Vec<u8>> {
        use Value::{Float, Integer as Int, Logical};
        let text = |s: &str| Value::String(s.into());
        let mut columns = vec![("COMPRESSED_DATA", format!("1QB({})", max_lengths[0]))];
        if self.is_rice() {
            columns.push(("GZIP_COMPRESSED_DATA", format!("1QB({})", max_lengths[1])));
            columns.push(("ZSCALE", "1D".into()));
            columns.push(("ZZERO", "1D".into()));
        }
        let mut h = Header::default();
        h.set("XTENSION", text("BINTABLE"))?;
        h.set("BITPIX", Int(8))?;
        h.set("NAXIS", Int(2))?;
        h.set("NAXIS1", Int(self.row_width() as i64))?;
        h.set("NAXIS2", Int(self.n_rows as i64))?;
        h.set("PCOUNT", Int(heap_size as i64))?;
        h.set("GCOUNT", Int(1))?;
        h.set("TFIELDS", Int(columns.len() as i64))?;
        for (i, (name, form)) in columns.iter().enumerate() {
            h.set(&format!("TTYPE{}", i + 1), text(name))?;
            h.set(&format!("TFORM{}", i + 1), text(form))?;
        }
        h.set("ZIMAGE", Logical(true))?;
        h.set("ZSIMPLE", Logical(true))?;
        h.set("ZBITPIX", Int(self.source.bitpix))?;
        h.set("ZNAXIS", Int(self.source.dims.len() as i64))?;
        for (i, &n) in self.source.dims.iter().enumerate() {
            h.set(&format!("ZNAXIS{}", i + 1), Int(n as i64))?;
        }
        let (ty, tx) = self.layout.tile;
        for i in 0..self.source.dims.len() {
            let n = match i {
                0 => tx,
                1 => ty,
                _ => 1,
            };
            h.set(&format!("ZTILE{}", i + 1), Int(n as i64))?;
        }
        if self.source.extend {
            h.set("ZEXTEND", Logical(true))?;
        }
        match self.codec {
            TileCodec::Gzip2 { .. } => h.set("ZCMPTYPE", text("GZIP_2"))?,
            TileCodec::Rice1 { level } => {
                h.set("ZCMPTYPE", text("RICE_1"))?;
                h.set("ZNAME1", text("BLOCKSIZE"))?;
                h.set("ZVAL1", Int(32))?;
                h.set("ZNAME2", text("BYTEPIX"))?;
                h.set("ZVAL2", Int(4))?;
                h.set("ZNAME3", text("NOISEBIT"))?;
                h.set("ZVAL3", Float(f64::from(level)))?;
                h.set("ZQUANTIZ", text("SUBTRACTIVE_DITHER_2"))?;
                h.set("ZDITHER0", Int(i64::from(self.seed)))?;
                h.set("ZBLANK", Int(NULL_VALUE.into()))?;
            }
        }
        h.set("EXTNAME", text("COMPRESSED_IMAGE"))?;
        h.append(&self.source.cards);
        Ok(h.to_bytes()?)
    }
}

/// Plane bytes read per batch beyond the first plane. A batch is always at
/// least one plane, so a huge plane is never split.
const READ_BUDGET: usize = 1 << 30;

/// Compress tile `(y0, y1, x0, x1)` of a big-endian plane `nx` pixels wide,
/// table row `row`.
fn compress_tile(
    plane: &[u8],
    nx: usize,
    (y0, y1, x0, x1): (usize, usize, usize, usize),
    codec: TileCodec,
    row: usize,
    seed: u32,
    bitpix: i64,
) -> Result<Tile> {
    let bytepix = bitpix.unsigned_abs() as usize / 8;
    let width = (x1 - x0) * bytepix;
    let rows = (y0..y1).map(|y| {
        let start = (y * nx + x0) * bytepix;
        &plane[start..start + width]
    });
    match codec {
        TileCodec::Gzip2 { level } => Ok(Tile {
            data: gzip(&shuffle(rows, (y1 - y0) * width, bytepix), level)?,
            ..Tile::default()
        }),
        TileCodec::Rice1 { level } => {
            let mut raw = Vec::with_capacity((y1 - y0) * width);
            rows.for_each(|r| raw.extend_from_slice(r));
            // CFITSIO's own convention for the dither of table row `row`
            let row = row + seed as usize;
            let (nx, ny) = (x1 - x0, y1 - y0);
            if bitpix == -32 {
                rice_tile::<f32>(&raw, row, nx, ny, level)
            } else {
                rice_tile::<f64>(&raw, row, nx, ny, level)
            }
        }
    }
}

/// GZIP_2 keeps the first byte of every value together, then the second, and
/// so on. Shuffles straight from the plane's rows of a tile, `len` bytes in all.
fn shuffle<'a>(rows: impl Iterator<Item = &'a [u8]>, len: usize, bytepix: usize) -> Vec<u8> {
    let n = len / bytepix;
    let mut out = vec![0; len];
    let mut i = 0;
    for row in rows {
        for value in row.chunks_exact(bytepix) {
            for (b, &byte) in value.iter().enumerate() {
                out[b * n + i] = byte;
            }
            i += 1;
        }
    }
    out
}

fn gzip(data: &[u8], level: u32) -> Result<Vec<u8>> {
    let mut gz = GzBuilder::new()
        .mtime(0)
        .write(Vec::with_capacity(data.len() / 2), Compression::new(level));
    gz.write_all(data)?;
    Ok(gz.finish()?)
}

fn rice_tile<T: TileFloat>(
    raw: &[u8],
    row: usize,
    nx: usize,
    ny: usize,
    level: f32,
) -> Result<Tile> {
    let values: Vec<T> = raw.chunks_exact(size_of::<T>()).map(T::from_be).collect();
    match quantise(&values, nx, ny, level, row) {
        Some(tile) => Ok(Tile {
            data: rice(&tile.values)?,
            gzip_data: Vec::new(),
            scale: tile.scale,
            zero: tile.zero,
        }),
        // No noise to quantise against (e.g. a constant tile), so store it exactly
        None => Ok(Tile {
            gzip_data: gzip(raw, 6)?,
            ..Tile::default()
        }),
    }
}

/// Append every HDU of `src` except `skip`, which has the primary one, to `dst`.
pub(crate) fn copy_other_hdus(src: &Path, dst: &Path, skip: &[usize]) -> Result<()> {
    let fptr = FitsFile::open(src)?;
    let mut input = open_input(src)?;
    let mut output = File::options().append(true).open(dst)?;
    for (i, hdu) in fptr.parsed()?.iter().enumerate() {
        if skip.contains(&i) {
            continue;
        }
        let len = hdu.data_start - hdu.header_start + hdu.data_len;
        input.seek(SeekFrom::Start(hdu.header_start as u64))?;
        let copied = std::io::copy(&mut (&mut input).take(len as u64), &mut output)?;
        if copied < len as u64 {
            return Err(std::io::Error::from(std::io::ErrorKind::UnexpectedEof).into());
        }
        output.write_all(&vec![0u8; (2880 - len % 2880) % 2880])?;
    }
    Ok(())
}

#[cfg(unix)]
fn read_at(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.read_exact_at(buf, offset)
}

#[cfg(windows)]
fn read_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        match file.seek_read(buf, offset)? {
            0 => return Err(std::io::ErrorKind::UnexpectedEof.into()),
            n => {
                buf = &mut buf[n..];
                offset += n as u64;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shuffle_groups_bytes() {
        let rows: [&[u8]; 2] = [&[1, 2, 3, 4], &[5, 6]];
        assert_eq!(shuffle(rows.into_iter(), 6, 2), vec![1, 3, 5, 2, 4, 6]);
    }

    #[test]
    fn bands_cover_the_plane() {
        let layout = Layout {
            ny: 100,
            nx: 30,
            tile: (64, 30),
        };
        let tiles: Vec<_> = layout.tiles().collect();
        assert_eq!(tiles, vec![(0, 64, 0, 30), (64, 100, 0, 30)]);
        assert_eq!(layout.tiles_per_plane(), 2);
    }
}
