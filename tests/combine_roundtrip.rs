//! End-to-end Rust tests: write synthetic single-plane images, combine them
//! into a cube, and read the cube back to check data and WCS. Also exercises
//! plane extraction. These are self-contained (no Python / no test data) and run
//! under plain `cargo test`.
use std::path::{Path, PathBuf};

use fitscube_rs::combine::{CombineOptions, combine_fits};
use fitscube_rs::error::FitsCubeError;
use fitscube_rs::extract::{
    ExtractOptions, ExtractPlanesOptions, extract_plane_from_cube, extract_planes_from_cube,
};
use fitsio_pure::compat::FitsFile;
use fitsio_pure::compat::headers::WritesKey;
use fitsio_pure::compat::images::{ImageDescription, ImageType};

/// Write a 2D image (ny × nx) filled with `fill`, tagged with REFFREQ and a
/// minimal celestial WCS.
fn write_image(path: &Path, ny: usize, nx: usize, reffreq: f64, fill: f32, beam: Option<f64>) {
    let desc = ImageDescription {
        data_type: ImageType::Float,
        dimensions: &[ny, nx],
    };
    let mut f = FitsFile::create(path)
        .with_custom_primary(&desc)
        .overwrite()
        .open()
        .unwrap();
    let hdu = f.primary_hdu().unwrap();
    let data = vec![fill; ny * nx];
    hdu.write_image(&mut f, &data).unwrap();
    hdu.write_key(&mut f, "REFFREQ", reffreq).unwrap();
    hdu.write_key(&mut f, "CTYPE1", "RA---SIN").unwrap();
    hdu.write_key(&mut f, "CTYPE2", "DEC--SIN").unwrap();
    hdu.write_key(&mut f, "CRPIX1", 1.0_f64).unwrap();
    hdu.write_key(&mut f, "CRPIX2", 1.0_f64).unwrap();
    hdu.write_key(&mut f, "CRVAL1", 0.0_f64).unwrap();
    hdu.write_key(&mut f, "CRVAL2", 0.0_f64).unwrap();
    hdu.write_key(&mut f, "CDELT1", -1.0_f64).unwrap();
    hdu.write_key(&mut f, "CDELT2", 1.0_f64).unwrap();
    if let Some(b) = beam {
        hdu.write_key(&mut f, "BMAJ", b).unwrap();
        hdu.write_key(&mut f, "BMIN", b).unwrap();
        hdu.write_key(&mut f, "BPA", 0.0_f64).unwrap();
    }
}

fn read_string_key(path: &Path, key: &str) -> String {
    let f = FitsFile::open(path.to_string_lossy().as_ref()).unwrap();
    let hdu = f.primary_hdu().unwrap();
    hdu.read_key::<String>(&f, key).unwrap()
}

fn read_f64_key(path: &Path, key: &str) -> f64 {
    let f = FitsFile::open(path.to_string_lossy().as_ref()).unwrap();
    let hdu = f.primary_hdu().unwrap();
    hdu.read_key::<f64>(&f, key).unwrap()
}

fn read_i64_key(path: &Path, key: &str) -> i64 {
    let f = FitsFile::open(path.to_string_lossy().as_ref()).unwrap();
    let hdu = f.primary_hdu().unwrap();
    hdu.read_key::<i64>(&f, key).unwrap()
}

fn has_key(path: &Path, key: &str) -> bool {
    let f = FitsFile::open(path).unwrap();
    let hdu = f.primary_hdu().unwrap();
    hdu.read_key::<String>(&f, key).is_ok()
}

/// Update a card, or add it.
fn set_key<T: WritesKey>(path: &Path, key: &str, value: T) {
    let mut f = FitsFile::edit(path).unwrap();
    let hdu = f.primary_hdu().unwrap();
    hdu.write_key(&mut f, key, value).unwrap();
}

#[test]
fn combine_three_frequency_images() {
    let dir = tempfile::tempdir().unwrap();
    let (ny, nx) = (4usize, 5usize);
    let files: Vec<PathBuf> = (0..3)
        .map(|i| {
            let p = dir.path().join(format!("img{i}.fits"));
            let freq = 1.0e9 * (i as f64 + 1.0);
            write_image(&p, ny, nx, freq, 10.0 * (i as f32 + 1.0), None);
            p
        })
        .collect();

    let out = dir.path().join("cube.fits");
    let specs = combine_fits(&files, &out, &CombineOptions::default()).unwrap();

    assert_eq!(specs, vec![1.0e9, 2.0e9, 3.0e9]);

    // Header: a 3-axis cube with a regular FREQ axis.
    assert_eq!(read_i64_key(&out, "NAXIS"), 3);
    assert_eq!(read_i64_key(&out, "NAXIS3"), 3);
    assert_eq!(read_string_key(&out, "CTYPE3"), "FREQ");
    assert_eq!(read_string_key(&out, "CUNIT3"), "Hz");
    assert!((read_f64_key(&out, "CRVAL3") - 1.0e9).abs() < 1.0);
    assert!((read_f64_key(&out, "CDELT3") - 1.0e9).abs() < 1.0);

    // Data: each plane holds its fill value.
    let f = FitsFile::open(out.to_string_lossy().as_ref()).unwrap();
    let hdu = f.primary_hdu().unwrap();
    let plane = ny * nx;
    for (chan, expect) in [(0usize, 10.0f32), (1, 20.0), (2, 30.0)] {
        let start = chan * plane;
        let data: Vec<f32> = hdu.read_section(&f, start, start + plane).unwrap();
        assert!(
            data.iter().all(|&v| (v - expect).abs() < 1e-6),
            "channel {chan} expected {expect}"
        );
    }
}

#[test]
fn combine_then_extract_roundtrips_plane() {
    let dir = tempfile::tempdir().unwrap();
    let (ny, nx) = (3usize, 3usize);
    let files: Vec<PathBuf> = (0..4)
        .map(|i| {
            let p = dir.path().join(format!("f{i}.fits"));
            write_image(&p, ny, nx, 1.0e9 + 1.0e8 * i as f64, i as f32, None);
            p
        })
        .collect();

    let cube = dir.path().join("c.fits");
    combine_fits(&files, &cube, &CombineOptions::default()).unwrap();

    let opts = ExtractOptions {
        channel_index: Some(2),
        ..Default::default()
    };
    let plane = extract_plane_from_cube(&cube, &opts).unwrap();
    assert_eq!(plane, dir.path().join("c.channel-2.fits"));

    // Extracted plane holds channel 2's data and the right reference value.
    let f = FitsFile::open(plane.to_string_lossy().as_ref()).unwrap();
    let hdu = f.primary_hdu().unwrap();
    let data: Vec<f32> = hdu.read_image(&f).unwrap();
    assert!(data.iter().all(|&v| (v - 2.0).abs() < 1e-6));
    assert!((read_f64_key(&plane, "CRVAL3") - (1.0e9 + 2.0e8)).abs() < 1.0);
}

#[test]
fn varying_beams_emit_beam_table() {
    let dir = tempfile::tempdir().unwrap();
    let files: Vec<PathBuf> = (0..3)
        .map(|i| {
            let p = dir.path().join(format!("b{i}.fits"));
            // Beams differ per channel ⇒ a BEAMS table must be written.
            write_image(
                &p,
                2,
                2,
                1.0e9 * (i as f64 + 1.0),
                1.0,
                Some(0.01 * (i as f64 + 1.0)),
            );
            p
        })
        .collect();

    let cube = dir.path().join("beamcube.fits");
    combine_fits(&files, &cube, &CombineOptions::default()).unwrap();

    // CASAMBM set, primary beam keywords gone, BEAMS extension present.
    assert!(read_string_key(&cube, "CASAMBM").contains('T') || read_i64_key(&cube, "CASAMBM") == 1);
    let f = FitsFile::open(cube.to_string_lossy().as_ref()).unwrap();
    let beams = f.hdu("BEAMS").expect("BEAMS extension present");
    let bmaj: Vec<f32> = beams.read_col(&f, "BMAJ").unwrap();
    assert_eq!(bmaj.len(), 3);
    // First channel BMAJ ≈ 0.01 deg = 36 arcsec.
    assert!((bmaj[0] - 36.0).abs() < 1e-3);
    for (key, unit) in [
        ("TUNIT1", "arcsec"),
        ("TUNIT2", "arcsec"),
        ("TUNIT3", "deg"),
    ] {
        assert_eq!(beams.read_key::<String>(&f, key).unwrap(), unit);
    }
}

/// Four 3x3 planes 100 MHz apart from 1 GHz, combined into `c.fits`.
fn small_cube(dir: &Path, beams: bool) -> PathBuf {
    let files: Vec<PathBuf> = (0..4)
        .map(|i| {
            let p = dir.join(format!("f{i}.fits"));
            let beam = beams.then_some(0.01 * (i as f64 + 1.0));
            write_image(&p, 3, 3, 1.0e9 + 1.0e8 * i as f64, i as f32, beam);
            p
        })
        .collect();
    let cube = dir.join("c.fits");
    combine_fits(&files, &cube, &CombineOptions::default()).unwrap();
    cube
}

fn extract_chan(cube: &Path, chan: usize) -> fitscube_rs::Result<PathBuf> {
    let opts = ExtractOptions {
        channel_index: Some(chan),
        ..Default::default()
    };
    extract_plane_from_cube(cube, &opts)
}

#[test]
fn extract_refuses_to_overwrite_its_input() {
    let dir = tempfile::tempdir().unwrap();
    let cube = small_cube(dir.path(), false);
    let opts = ExtractOptions {
        channel_index: Some(1),
        overwrite: true,
        output_path: Some(dir.path().join(".").join("c.fits")),
        ..Default::default()
    };
    let err = extract_plane_from_cube(&cube, &opts).unwrap_err();
    assert!(matches!(err, FitsCubeError::OutputIsInput(_)), "{err:?}");
    assert_eq!(read_i64_key(&cube, "NAXIS3"), 4);
}

#[test]
fn extract_uses_crpix() {
    let dir = tempfile::tempdir().unwrap();
    let cube = small_cube(dir.path(), false);
    // The same axis, referenced to the third plane
    set_key(&cube, "CRPIX3", 3.0);
    set_key(&cube, "CRVAL3", 1.2e9);
    let plane = extract_chan(&cube, 1).unwrap();
    assert_eq!(read_f64_key(&plane, "CRVAL3"), 1.1e9);
    assert_eq!(read_f64_key(&plane, "CRPIX3"), 1.0);

    // PCi_i scales CDELTi
    set_key(&cube, "CDELT3", 5e7);
    set_key(&cube, "PC3_3", 2.0);
    let opts = ExtractOptions {
        channel_index: Some(1),
        overwrite: true,
        ..Default::default()
    };
    let plane = extract_plane_from_cube(&cube, &opts).unwrap();
    assert_eq!(read_f64_key(&plane, "CRVAL3"), 1.1e9);
}

#[test]
fn extract_without_beam_table_continues() {
    let dir = tempfile::tempdir().unwrap();
    let cube = small_cube(dir.path(), false);
    set_key(&cube, "CASAMBM", true);
    let plane = extract_chan(&cube, 1).unwrap();
    assert!(!has_key(&plane, "BMAJ"));
    assert!(!has_key(&plane, "CASAMBM"));
}

#[test]
fn extract_reports_short_beam_table() {
    let dir = tempfile::tempdir().unwrap();
    let cube = small_cube(dir.path(), true);
    let plane = extract_chan(&cube, 3).unwrap();
    assert!((read_f64_key(&plane, "BMAJ") - 0.04).abs() < 1e-6);

    // Drop the last two rows of the table: its data unit is one block either way
    let mut f = FitsFile::edit(&cube).unwrap();
    let beams = f.hdu("BEAMS").unwrap();
    beams.write_key(&mut f, "NAXIS2", 2i64).unwrap();
    drop(f);
    let err = extract_chan(&cube, 3).unwrap_err();
    assert!(matches!(err, FitsCubeError::ChannelMissing(_)), "{err:?}");
}

/// The index is checked against the FREQ axis, not NAXIS1.
#[test]
fn extract_checks_index_against_target_axis() {
    let dir = tempfile::tempdir().unwrap();
    let files: Vec<PathBuf> = (0..4)
        .map(|i| {
            let p = dir.path().join(format!("f{i}.fits"));
            write_image(&p, 3, 2, 1.0e9 + 1.0e8 * i as f64, i as f32, None);
            p
        })
        .collect();
    let cube = dir.path().join("c.fits");
    combine_fits(&files, &cube, &CombineOptions::default()).unwrap();
    extract_chan(&cube, 3).unwrap();
    let err = extract_chan(&cube, 4).unwrap_err();
    assert!(matches!(err, FitsCubeError::ChannelMissing(_)), "{err:?}");
}

fn read_plane_data(path: &Path) -> Vec<f32> {
    let f = FitsFile::open(path).unwrap();
    let hdu = f.primary_hdu().unwrap();
    hdu.read_image(&f).unwrap()
}

/// A cube stored in an image extension, behind an empty primary HDU.
#[test]
fn extract_from_image_extension() {
    let dir = tempfile::tempdir().unwrap();
    let cube = small_cube(dir.path(), false);
    let ext_cube = dir.path().join("ext.fits");
    let mut dst = FitsFile::create(&ext_cube).open().unwrap();
    let desc = ImageDescription {
        data_type: ImageType::Float,
        dimensions: &[4, 3, 3],
    };
    let hdu = dst.create_image("CUBE", &desc).unwrap();
    hdu.write_image(&mut dst, &read_plane_data(&cube)).unwrap();
    for key in ["CTYPE1", "CTYPE2", "CTYPE3", "CUNIT3"] {
        hdu.write_key(&mut dst, key, read_string_key(&cube, key))
            .unwrap();
    }
    for key in ["CRPIX3", "CRVAL3", "CDELT3"] {
        hdu.write_key(&mut dst, key, read_f64_key(&cube, key))
            .unwrap();
    }
    drop(dst);

    let opts = ExtractOptions {
        hdu_index: 1,
        channel_index: Some(2),
        ..Default::default()
    };
    let plane = extract_plane_from_cube(&ext_cube, &opts).unwrap();
    assert!(read_plane_data(&plane).iter().all(|&v| v == 2.0));
    assert_eq!(read_i64_key(&plane, "NAXIS3"), 1);
    assert_eq!(read_f64_key(&plane, "CRVAL3"), 1.2e9);
}

#[test]
fn extract_every_plane() {
    let dir = tempfile::tempdir().unwrap();
    let cube = small_cube(dir.path(), true);
    let planes = extract_planes_from_cube(&cube, &ExtractPlanesOptions::default()).unwrap();
    assert_eq!(planes.len(), 4);
    for (i, plane) in planes.iter().enumerate() {
        assert_eq!(plane, &dir.path().join(format!("c.channel-{i}.fits")));
        assert!(read_plane_data(plane).iter().all(|&v| v == i as f32));
        assert!((read_f64_key(plane, "BMAJ") - 0.01 * (i as f64 + 1.0)).abs() < 1e-6);
        assert!(!has_key(plane, "CASAMBM"));
    }
    let opts = ExtractPlanesOptions {
        output_paths: Some(vec![dir.path().join("a.fits")]),
        ..Default::default()
    };
    let err = extract_planes_from_cube(&cube, &opts).unwrap_err();
    assert!(matches!(err, FitsCubeError::ShapeMismatch(_)), "{err:?}");
}
