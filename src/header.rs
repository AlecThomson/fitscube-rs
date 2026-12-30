//! FITS headers: reading keywords, and starting the header of an output image
//! from that of an input.
use fitsio_pure::compat::errors::Error;
use fitsio_pure::compat::hdu::FitsHdu;
use fitsio_pure::compat::headers::ReadsKey;
use fitsio_pure::compat::{FitsFile, sys};
use fitsio_pure::header::{Header, KeywordClass};

use crate::error::{FitsCubeError, Result};

/// Read a keyword of `hdu`, or `None` if it is absent.
pub(crate) fn key<T: ReadsKey>(fptr: &FitsFile, hdu: &FitsHdu, name: &str) -> Result<Option<T>> {
    match hdu.read_key(fptr, name) {
        Err(Error::Fits(e)) if e.status == sys::KEY_NO_EXIST as i32 => Ok(None),
        r => Ok(Some(r?)),
    }
}

/// A keyword as a flag, or `None` if it is absent. Some writers give a string
/// such as "T" or "TRUE" instead of a logical.
pub(crate) fn key_bool(fptr: &FitsFile, hdu: &FitsHdu, name: &str) -> Result<Option<bool>> {
    let Some(text) = key::<String>(fptr, hdu, name)? else {
        return Ok(None);
    };
    match text.trim().to_ascii_uppercase().as_str() {
        "T" | "TRUE" => Ok(Some(true)),
        "F" | "FALSE" => Ok(Some(false)),
        _ => Err(FitsCubeError::Other(format!(
            "{name} = {text} is not a logical"
        ))),
    }
}

/// The header of a new primary image of shape `dims` (`dims[0]` = NAXIS1), with
/// the cards of `hdu` whose keyword `keep` accepts, as they are written there.
pub(crate) fn image_header(
    bitpix: i64,
    dims: &[usize],
    fptr: &FitsFile,
    hdu: &FitsHdu,
    keep: impl FnMut(&str) -> bool,
) -> Result<Header> {
    let mut header = Header::primary(bitpix, dims)?;
    let mut cards = hdu.read_header(fptr)?;
    cards.retain(keep);
    header.append(&cards);
    Ok(header)
}

/// Whether a card describes the image rather than how it is stored. BSCALE,
/// BZERO and BLANK do in an integer image.
pub(crate) fn keep_card(name: &str, bitpix: i64) -> bool {
    match KeywordClass::of(name) {
        KeywordClass::Other => name != "EXTNAME",
        KeywordClass::Scaling => bitpix > 0 && name.starts_with('B'),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_user_cards_only() {
        assert!(keep_card("BUNIT", -32));
        assert!(keep_card("HISTORY", -32));
        assert!(keep_card("ZOOM", -32));
        assert!(!keep_card("NAXIS3", -32));
        assert!(!keep_card("ZNAXIS2", -32));
        assert!(!keep_card("BSCALE", -32));
        assert!(!keep_card("CHECKSUM", -32));
        assert!(keep_card("BSCALE", 16));
        assert!(!keep_card("TSCAL1", 16));
        assert!(!keep_card("EXTNAME", 16));
    }
}
