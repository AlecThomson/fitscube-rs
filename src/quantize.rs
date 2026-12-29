//! Quantising float tiles as cfitsio's `fits_quantize_float` does, with
//! SUBTRACTIVE_DITHER_2, and Rice coding the result.
//!
//! `fitsio-pure` compresses whole images, and dithers only with
//! SUBTRACTIVE_DITHER_1, so the quantisation is done here from its noise
//! estimate, and each tile Rice coded as an image of its own.
use std::sync::LazyLock;

use fitsio_pure::compress::{NoisePixel, TileCompression, compress_image_hdu, noise_stats};
use fitsio_pure::header::header_byte_len;

use crate::error::{FitsCubeError, Result};

/// Quantised value of a blank pixel.
pub(crate) const NULL_VALUE: i32 = -2147483647;
/// Quantised value of a pixel that is exactly zero.
const ZERO_VALUE: i32 = -2147483646;
/// Integers kept free below the quantised range.
const RESERVED_VALUES: f64 = 10.0;

/// The random sequence the FITS standard defines for dithering.
static RANDOM: LazyLock<Vec<f32>> = LazyLock::new(|| {
    let (a, m) = (16807.0f64, 2147483647.0f64);
    let mut seed = 1.0;
    (0..10_000)
        .map(|_| {
            seed = (a * seed) % m;
            (seed / m) as f32
        })
        .collect()
});

/// A quantised tile: the integers, their scale and their zero point.
pub(crate) struct Quantised {
    pub values: Vec<i32>,
    pub scale: f64,
    pub zero: f64,
}

/// Quantise a tile of `nx` by `ny` pixels to `level` steps per noise sigma.
/// `row` is the 1-based table row plus the dither seed less one.
///
/// `None` if there is no noise to quantise against, or the range is too wide.
pub(crate) fn quantise<T: NoisePixel + Into<f64>>(
    data: &[T],
    nx: usize,
    ny: usize,
    level: f32,
    row: usize,
) -> Option<Quantised> {
    if data.len() <= 1 {
        return None;
    }
    let stats = noise_stats(data, nx, ny);
    let (noise, min, max) = match stats.ngood {
        0 => (1.0, 0.0, 1.0),
        _ => (stats.estimate.best(), stats.min, stats.max),
    };
    let scale = noise / f64::from(level);
    if scale == 0.0 || (max - min) / scale > 2.0 * 2147483647.0 - RESERVED_VALUES {
        return None;
    }
    let zero = min - scale * (f64::from(NULL_VALUE) + RESERVED_VALUES);

    let table = &*RANDOM;
    let mut seed = (row - 1) % table.len();
    let mut next = (table[seed] * 500.0) as usize;
    let values = data
        .iter()
        .map(|&v| {
            let v: f64 = v.into();
            let dither = f64::from(table[next]);
            next += 1;
            if next == table.len() {
                seed = (seed + 1) % table.len();
                next = (table[seed] * 500.0) as usize;
            }
            if v.is_nan() {
                NULL_VALUE
            } else if v == 0.0 {
                ZERO_VALUE
            } else {
                // Rounds half away from zero, as cfitsio does
                let q = (v - zero) / scale + dither - 0.5;
                (if q >= 0.0 { q + 0.5 } else { q - 0.5 }) as i32
            }
        })
        .collect();
    Some(Quantised {
        values,
        scale,
        zero,
    })
}

/// Rice code `values` in blocks of 32.
pub(crate) fn rice(values: &[i32]) -> Result<Vec<u8>> {
    let error = |e| FitsCubeError::Other(format!("could not Rice-code a tile: {e}"));
    let mut hdu = compress_image_hdu(&[values.len()], values, &TileCompression::rice(), &[])
        .map_err(error)?;
    // One table row, a 32-bit length and offset, then the coded tile
    let row = header_byte_len(&hdu).map_err(error)?;
    let len = u32::from_be_bytes(hdu[row..row + 4].try_into().unwrap()) as usize;
    hdu.truncate(row + 8 + len);
    Ok(hdu.split_off(row + 8))
}
