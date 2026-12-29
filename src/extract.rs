//! Pull planes back out of a cube.
//!
//! Only the requested plane is read. The output keeps the cube's axes, with the
//! FREQ/TIME axis of length 1, and takes its beam from the `BEAMS` table.
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};

use fitsio_pure::compat::FitsFile;
use fitsio_pure::hdu::Hdu;
use fitsio_pure::header::Header;
use fitsio_pure::value::Value;
use rayon::prelude::*;

use crate::beams::{Beam, read_beam_table};
use crate::combine::{check_exists, in_pool};
use crate::error::{FitsCubeError, Result};
use crate::header::{image_header, keep_card, key_bool};
use crate::input::{Input, open_input, plain_image, read_stored};
use crate::partial::{partial_file, same_file};
use crate::pixels::bbox_ranges;
use crate::wcs::{TargetAxis, find_axis, world};

/// Which plane of which HDU to extract, and where to.
#[derive(Debug, Clone, Default)]
pub struct ExtractOptions {
    pub hdu_index: usize,
    /// Frequency channel. Exactly one of this and `time_index` must be set.
    pub channel_index: Option<usize>,
    pub time_index: Option<usize>,
    pub overwrite: bool,
    /// Defaults to `cube.channel-N.fits` (or `timestep-N`) beside the cube.
    pub output_path: Option<PathBuf>,
}

/// Options for [`extract_planes_from_cube`].
#[derive(Debug, Clone)]
pub struct ExtractPlanesOptions {
    pub hdu_index: usize,
    pub overwrite: bool,
    /// One path per channel. Defaults to `cube.channel-N.fits` beside the cube.
    pub output_paths: Option<Vec<PathBuf>>,
    /// Planes written at once. `None` uses every core.
    pub max_workers: Option<usize>,
}

impl Default for ExtractPlanesOptions {
    fn default() -> Self {
        Self {
            hdu_index: 0,
            overwrite: false,
            output_paths: None,
            max_workers: Some(4),
        }
    }
}

/// The axis to extract along, and the index along it.
struct TargetIndex {
    axis_name: &'static str,
    axis_index: usize,
    output_name: &'static str,
}

fn create_target_index(opts: &ExtractOptions) -> Result<TargetIndex> {
    match (opts.channel_index, opts.time_index) {
        (Some(_), Some(_)) => Err(FitsCubeError::InvalidSpec(
            "Both time and channel index are set. Only one may be set.".to_string(),
        )),
        (None, None) => Err(FitsCubeError::InvalidSpec(
            "Both channel index and time index are None. One needs to be set.".to_string(),
        )),
        (Some(c), None) => Ok(TargetIndex {
            axis_name: "FREQ",
            axis_index: c,
            output_name: "channel",
        }),
        (None, Some(t)) => Ok(TargetIndex {
            axis_name: "TIME",
            axis_index: t,
            output_name: "timestep",
        }),
    }
}

/// `cube.fits` (or `cube.fits.gz`, `cube.fits.fz`) to `cube.channel-5.fits`.
fn default_output_path(input: &Path, output_name: &str, index: usize) -> PathBuf {
    let parent = input.parent().unwrap_or_else(|| Path::new("."));
    // Planes are written uncompressed, so name them as plain FITS
    let input = match input.extension().and_then(|e| e.to_str()) {
        Some("gz" | "fz") => Path::new(input.file_stem().unwrap_or_default()),
        _ => input,
    };
    let stem = input.file_stem().unwrap_or_default().to_string_lossy();
    let ext = input.extension().unwrap_or_default().to_string_lossy();
    parent.join(format!("{stem}.{output_name}-{index}.{ext}"))
}

/// Extract one plane of `cube` into a new image and return its path.
pub fn extract_plane_from_cube(cube: &Path, opts: &ExtractOptions) -> Result<PathBuf> {
    let target = create_target_index(opts)?;
    let out_path = opts
        .output_path
        .clone()
        .unwrap_or_else(|| default_output_path(cube, target.output_name, target.axis_index));
    let source = Cube::open(cube, opts.hdu_index, target.axis_name)?;
    let mut input = open_input(cube)?;
    source.write_plane(&mut *input, target.axis_index, &out_path, opts.overwrite)?;
    Ok(out_path)
}

/// Extract every plane of `cube` into its own image and return their paths.
///
/// Planes are taken along the FREQ or TIME axis, whichever has more than one
/// plane. The cube and its beam table are read once, rather than once per plane.
pub fn extract_planes_from_cube(cube: &Path, opts: &ExtractPlanesOptions) -> Result<Vec<PathBuf>> {
    let (axis_name, output_name) = find_plane_axis(cube, opts.hdu_index)?;
    let source = Cube::open(cube, opts.hdu_index, axis_name)?;
    let n = source.n_planes();
    let out_paths = match &opts.output_paths {
        None => (0..n)
            .map(|i| default_output_path(cube, output_name, i))
            .collect(),
        Some(paths) if paths.len() == n => paths.clone(),
        Some(paths) => {
            return Err(FitsCubeError::ShapeMismatch(format!(
                "Have {} output paths for a cube of {n} channels",
                paths.len()
            )));
        }
    };
    let pool = opts
        .max_workers
        .map(|n| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(n.max(1))
                .build()
        })
        .transpose()?;
    in_pool(pool.as_ref(), || {
        out_paths.par_iter().enumerate().try_for_each_init(
            || None,
            |input: &mut Option<Box<dyn Input>>, (i, out)| {
                let input = match input {
                    Some(input) => input,
                    None => input.insert(open_input(cube)?),
                };
                source.write_plane(&mut **input, i, out, opts.overwrite)
            },
        )
    })?;
    Ok(out_paths)
}

/// The axis to split a cube along: FREQ or TIME, whichever has more than one
/// plane (a time cube made from images keeps their one-plane FREQ axis).
fn find_plane_axis(cube: &Path, hdu_index: usize) -> Result<(&'static str, &'static str)> {
    check_exists(cube)?;
    let fptr = FitsFile::open(cube)?;
    let hdu = fptr.hdu(hdu_index)?;
    let (_, dims) = plain_image(&fptr.parsed()?.hdus[hdu_index])?;
    let mut found = Vec::new();
    for (axis_name, output_name) in [("FREQ", "channel"), ("TIME", "timestep")] {
        if let Some(axis) = find_axis(&fptr, &hdu, dims.len(), axis_name)? {
            found.push((axis_name, output_name, dims[axis.fits_idx - 1]));
        }
    }
    let long: Vec<_> = found.iter().filter(|(_, _, n)| *n > 1).collect();
    match (long.as_slice(), found.first()) {
        ([(axis_name, output_name, _)], _) => Ok((axis_name, output_name)),
        ([], Some((axis_name, output_name, _))) => Ok((axis_name, output_name)),
        ([], None) => Err(FitsCubeError::TargetAxisMissing(
            "Did not find a FREQ or TIME axis".to_string(),
        )),
        _ => Err(FitsCubeError::InvalidSpec(
            "Both the FREQ and TIME axes have more than one plane, so cannot pick one".to_string(),
        )),
    }
}

/// The parts of a cube that every extracted plane needs.
struct Cube {
    path: PathBuf,
    hdu: Hdu,
    /// The header of one plane, but for its place along the axis and its beam.
    plane_header: Header,
    dims: Vec<usize>,
    axis: TargetAxis,
    beams: Option<Vec<Beam>>,
}

impl Cube {
    fn open(path: &Path, hdu_index: usize, axis_name: &str) -> Result<Self> {
        check_exists(path)?;
        let fptr = FitsFile::open(path)?;
        let image = fptr.hdu(hdu_index)?;
        let hdu = fptr.parsed()?.hdus[hdu_index].clone();
        let (bitpix, dims) = plain_image(&hdu)?;
        let axis = find_axis(&fptr, &image, dims.len(), axis_name)?.ok_or_else(|| {
            FitsCubeError::TargetAxisMissing(format!("Did not find the {axis_name} axis"))
        })?;
        let casambm = key_bool(&fptr, &image, "CASAMBM")?.unwrap_or(false);
        let beams = if casambm {
            let beams = read_beam_table(&fptr)?;
            if beams.is_none() {
                tracing::warn!("{} sets CASAMBM but has no BEAMS table", path.display());
            }
            beams
        } else {
            None
        };
        let mut plane_dims = dims.to_vec();
        plane_dims[axis.fits_idx - 1] = 1;
        let keep = |name: &str| keep_card(name, bitpix) && !(casambm && name == "CASAMBM");
        Ok(Self {
            path: path.to_path_buf(),
            plane_header: image_header(bitpix, &plane_dims, &fptr, &image, keep)?,
            dims: dims.to_vec(),
            hdu,
            axis,
            beams,
        })
    }

    fn n_planes(&self) -> usize {
        self.dims[self.axis.fits_idx - 1]
    }

    /// Write plane `index` to `out`, read through `input`.
    fn write_plane(
        &self,
        input: &mut dyn Input,
        index: usize,
        out: &Path,
        overwrite: bool,
    ) -> Result<()> {
        let n = self.n_planes();
        if index >= n {
            return Err(FitsCubeError::ChannelMissing(format!(
                "index {index} outside cube axis of length {n}"
            )));
        }
        let beam = match &self.beams {
            Some(beams) => Some(*beams.get(index).ok_or_else(|| {
                FitsCubeError::ChannelMissing(format!(
                    "beam table has {} rows, requested index {index}",
                    beams.len()
                ))
            })?),
            None => None,
        };
        if out.exists() {
            if same_file(&self.path, out) {
                return Err(FitsCubeError::OutputIsInput(out.to_path_buf()));
            }
            if !overwrite {
                return Err(FitsCubeError::OutputExists(out.to_path_buf()));
            }
        }
        let partial = partial_file(out)?;
        copy_plane(self, input, index, beam, &partial)?;
        partial.persist(out).map_err(|e| e.error)?;
        Ok(())
    }
}

/// Copy plane `index` of the cube open at `src`, with the cube's header
/// adjusted for one plane, into a new file at `path`.
fn copy_plane(
    cube: &Cube,
    src: &mut dyn Input,
    index: usize,
    beam: Option<Beam>,
    path: &Path,
) -> Result<()> {
    let fi = cube.axis.fits_idx;
    let mut ranges = bbox_ranges(&cube.dims, None);
    ranges[fi - 1] = index..index + 1;
    // Stored values are copied as they are, under the cube's BSCALE and BZERO
    let mut plane = Vec::new();
    read_stored(src, &cube.hdu, &ranges, &mut plane)?;

    let mut header = cube.plane_header.clone();
    header.set(&format!("CRPIX{fi}"), Value::Integer(1))?;
    header.set(
        &format!("CRVAL{fi}"),
        Value::Float(world(&cube.axis, index)),
    )?;
    if let Some(b) = beam {
        header.set("BMAJ", Value::Float(b.major_deg))?;
        header.set("BMIN", Value::Float(b.minor_deg))?;
        header.set("BPA", Value::Float(b.pa_deg))?;
    }

    let mut out = File::create(path)?;
    out.write_all(&header.to_bytes()?)?;
    out.write_all(&plane)?;
    out.write_all(&vec![0u8; (2880 - plane.len() % 2880) % 2880])?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_path_default() {
        let p = default_output_path(Path::new("/data/cube.fits"), "channel", 5);
        assert_eq!(p, PathBuf::from("/data/cube.channel-5.fits"));
        for compressed in ["/data/cube.fits.gz", "/data/cube.fits.fz"] {
            let p = default_output_path(Path::new(compressed), "channel", 5);
            assert_eq!(p, PathBuf::from("/data/cube.channel-5.fits"));
        }
    }

    #[test]
    fn both_indices_errors() {
        let opts = ExtractOptions {
            channel_index: Some(1),
            time_index: Some(2),
            ..Default::default()
        };
        assert!(create_target_index(&opts).is_err());
    }

    #[test]
    fn neither_index_errors() {
        let opts = ExtractOptions::default();
        assert!(create_target_index(&opts).is_err());
    }
}
