//! WCS lookups on an HDU of an open file.
use fitsio_pure::compat::FitsFile;
use fitsio_pure::compat::hdu::FitsHdu;

use crate::error::{FitsCubeError, Result};
use crate::header::key;

/// A WCS axis of an image.
#[derive(Debug, Clone)]
pub struct TargetAxis {
    /// 1-based FITS axis number, e.g. 3 for NAXIS3.
    pub fits_idx: usize,
    /// CRPIXi, default 0.
    pub crpix: f64,
    /// CRVALi, default 0.
    pub crval: f64,
    /// Pixel step: CDi_i if present, else CDELTi * PCi_i (defaults 1).
    pub cdelt: f64,
    pub cunit: Option<String>,
}

/// The first of the `naxis` axes whose CTYPE contains `name`, or `None`.
pub(crate) fn find_axis(
    fptr: &FitsFile,
    hdu: &FitsHdu,
    naxis: usize,
    name: &str,
) -> Result<Option<TargetAxis>> {
    let number = |name: String| key::<f64>(fptr, hdu, &name);
    for i in 1..=naxis {
        let ctype: Option<String> = key(fptr, hdu, &format!("CTYPE{i}"))?;
        if !ctype.is_some_and(|c| c.contains(name)) {
            continue;
        }
        let cdelt = match number(format!("CD{i}_{i}"))? {
            Some(cd) => cd,
            None => {
                number(format!("CDELT{i}"))?.unwrap_or(1.0)
                    * number(format!("PC{i}_{i}"))?.unwrap_or(1.0)
            }
        };
        return Ok(Some(TargetAxis {
            fits_idx: i,
            crpix: number(format!("CRPIX{i}"))?.unwrap_or(0.0),
            crval: number(format!("CRVAL{i}"))?.unwrap_or(0.0),
            cdelt,
            cunit: key(fptr, hdu, &format!("CUNIT{i}"))?,
        }));
    }
    Ok(None)
}

/// World value of the 0-based pixel `index` along `axis`.
pub(crate) fn world(axis: &TargetAxis, index: usize) -> f64 {
    axis.crval + (index as f64 + 1.0 - axis.crpix) * axis.cdelt
}

/// Factor converting the frequency unit of `axis` to Hz. No unit means Hz, and
/// case is ignored, so "MHZ" is megahertz.
pub(crate) fn hz_per_unit(axis: &TargetAxis) -> Result<f64> {
    let unit = axis.cunit.as_deref().unwrap_or("");
    match unit.trim().to_ascii_lowercase().as_str() {
        "" | "hz" => Ok(1.0),
        "khz" => Ok(1e3),
        "mhz" => Ok(1e6),
        "ghz" => Ok(1e9),
        "thz" => Ok(1e12),
        _ => Err(FitsCubeError::InvalidSpec(format!(
            "unknown frequency unit CUNIT{}={unit:?}; expected Hz, kHz, MHz, GHz or THz",
            axis.fits_idx,
        ))),
    }
}
