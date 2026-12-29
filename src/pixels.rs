//! Pixel helpers.
use std::ops::Range;

use bytemuck::Pod;

use crate::bounding_box::BoundingBox;

/// Per-axis ranges selecting `bbox`, or everything, from every plane of an
/// image of `dims`.
pub(crate) fn bbox_ranges(dims: &[usize], bbox: Option<&BoundingBox>) -> Vec<Range<usize>> {
    let mut ranges: Vec<_> = dims.iter().map(|&n| 0..n).collect();
    if let Some(bbox) = bbox {
        ranges[0] = bbox.ymin..bbox.ymax;
        ranges[1] = bbox.xmin..bbox.xmax;
    }
    ranges
}

/// Swap floats to big-endian byte order in place, ready to write as bytes.
pub(crate) fn swap_to_be<T: Pod>(data: &mut [T]) {
    if cfg!(target_endian = "little") {
        bytemuck::cast_slice_mut::<T, u8>(data)
            .chunks_exact_mut(size_of::<T>())
            .for_each(<[u8]>::reverse);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swaps_each_value() {
        let mut data = [1.5f32, -2.0];
        swap_to_be(&mut data);
        let want = [1.5f32.to_be_bytes(), (-2.0f32).to_be_bytes()].concat();
        assert_eq!(bytemuck::cast_slice::<_, u8>(&data), want);
    }
}
