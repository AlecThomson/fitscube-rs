//! Reading the images in a FITS file, as decoded values or as stored bytes.
use std::fs::File;
use std::io::{Cursor, Read, Seek, SeekFrom};
use std::ops::Range;
use std::path::Path;

use fitsio_pure::gzip;
use fitsio_pure::hdu::{Hdu, HduInfo};
use fitsio_pure::stream::FitsReader;

use crate::error::{FitsCubeError, Result};

/// The bytes of a FITS file, on disk or in memory.
pub(crate) trait Input: Read + Seek + Send {}

impl<T: Read + Seek + Send> Input for T {}

/// Open the FITS file at `path`, decompressing it into memory if it is gzipped.
pub(crate) fn open_input(path: &Path) -> Result<Box<dyn Input>> {
    let mut file = File::open(path)?;
    let mut magic = [0; 2];
    file.read_exact(&mut magic)?;
    file.rewind()?;
    if !gzip::is_gzip(&magic) {
        return Ok(Box::new(file));
    }
    let mut packed = Vec::new();
    file.read_to_end(&mut packed)?;
    Ok(Box::new(Cursor::new(gzip::decompress(&packed)?)))
}

/// Open the file at `path`, ready to read the pixels of HDU `index`.
pub(crate) fn open_hdu(path: &Path, index: usize) -> Result<FitsReader<Box<dyn Input>>> {
    let mut reader = FitsReader::seekable(open_input(path)?)?;
    for _ in 0..=index {
        reader.next_hdu()?;
    }
    Ok(reader)
}

/// BITPIX and the NAXISn of an image that is not tile-compressed.
pub(crate) fn plain_image(hdu: &Hdu) -> Result<(i64, &[usize])> {
    match &hdu.info {
        HduInfo::Primary { bitpix, naxes } | HduInfo::Image { bitpix, naxes } => {
            Ok((*bitpix, naxes))
        }
        _ => Err(FitsCubeError::Other("the HDU is not a plain image".into())),
    }
}

/// Read the box `ranges` (one range per axis, NAXIS1 first) of a plain image
/// into `buf` as the bytes stored, without BSCALE and BZERO applied.
pub(crate) fn read_stored(
    input: &mut dyn Input,
    hdu: &Hdu,
    ranges: &[Range<usize>],
    buf: &mut Vec<u8>,
) -> Result<()> {
    let (bitpix, dims) = plain_image(hdu)?;
    // Axes read whole, and the next one, make up runs of adjacent pixels
    let whole = dims
        .iter()
        .zip(ranges)
        .take_while(|&(&n, range)| *range == (0..n))
        .count();
    let mut run = bitpix.unsigned_abs() as usize / 8;
    let mut starts = vec![hdu.data_start];
    let mut stride = run;
    for (axis, (&n, range)) in dims.iter().zip(ranges).enumerate() {
        if axis <= whole {
            run *= range.len();
            starts[0] += range.start * stride;
        } else {
            starts = range
                .clone()
                .flat_map(|i| starts.iter().map(move |s| s + i * stride))
                .collect();
        }
        stride *= n;
    }
    buf.resize(run * starts.len(), 0);
    for (part, start) in buf.chunks_exact_mut(run.max(1)).zip(starts) {
        input.seek(SeekFrom::Start(start as u64))?;
        input.read_exact(part)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 3x2x2 image whose bytes count up from 0, after 5 other bytes.
    fn read(ranges: [Range<usize>; 3]) -> Vec<u8> {
        let hdu = Hdu {
            info: HduInfo::Primary {
                bitpix: 8,
                naxes: vec![3, 2, 2],
            },
            header_start: 0,
            data_start: 5,
            data_len: 12,
            cards: Vec::new(),
        };
        let bytes: Vec<u8> = [99; 5].into_iter().chain(0..12).collect();
        let mut buf = vec![7; 40];
        read_stored(&mut Cursor::new(bytes), &hdu, &ranges, &mut buf).unwrap();
        buf
    }

    #[test]
    fn stored_boxes() {
        assert_eq!(read([0..3, 0..2, 0..2]), (0..12).collect::<Vec<u8>>());
        assert_eq!(read([0..3, 0..2, 1..2]), [6, 7, 8, 9, 10, 11]);
        assert_eq!(read([0..3, 1..2, 0..2]), [3, 4, 5, 9, 10, 11]);
        assert_eq!(read([1..3, 0..2, 0..2]), [1, 2, 4, 5, 7, 8, 10, 11]);
        assert_eq!(read([2..3, 1..2, 1..2]), [11]);
        assert!(read([1..1, 0..2, 0..2]).is_empty());
    }
}
