//! Borrowed reader for the fork's plain QWTB v1 format (32-byte header,
//! 128-byte level entries, and aligned little-endian payloads).

use super::{QWaveletTree, WTIndexable};
use crate::qvector::rs_qvector::{SliceRSQVector, SuperblockPlain};
use crate::qvector::DataLine;
use crate::utils::msb;
use crate::{RankQuad, WTSupport};
use num_traits::AsPrimitive;
use std::mem::{align_of, size_of};

/// Plain wavelet tree borrowing every level payload from QWTB bytes.
pub type QwtView<'a, T, const B: usize = 256> = QWaveletTree<T, SliceRSQVector<'a, B>>;

/// Why a QWTB or HQWB view could not borrow its input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QwtbError {
    /// The input is not a supported QWTB or HQWB v1 file for the requested type.
    Unsupported,
    /// A header, directory, or payload region extends past the input.
    Truncated,
    /// A region's file offset or actual address is not sufficiently aligned.
    Misaligned,
    /// The header, directory, or counters disagree with the encoded data.
    Invalid,
}

impl std::fmt::Display for QwtbError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "QWTB/HQWB: {self:?}")
    }
}
impl std::error::Error for QwtbError {}

pub(super) const HEADER: usize = 32;
pub(super) const LEVEL: usize = 128;
const _: () = assert!(size_of::<DataLine>() == 64 && align_of::<DataLine>() == 64);
const _: () = assert!(size_of::<SuperblockPlain>() == 64 && align_of::<SuperblockPlain>() == 64);

impl<'a, T, const B: usize> QwtView<'a, T, B> {
    /// Borrows the validated level at zero-based index `index` (root first).
    /// Returns `None` for an empty tree or an out-of-range index.
    pub fn level(&self, index: usize) -> Option<&SliceRSQVector<'a, B>> {
        self.qvs.get(index)
    }
}

impl<'a, T: WTIndexable, const B: usize> QwtView<'a, T, B>
where
    usize: AsPrimitive<T>,
{
    /// Validate and borrow plain QWTB v1 bytes without copying any level payload.
    ///
    /// Only little-endian hosts and plain 256- or 512-symbol blocks are supported.
    /// Nonempty files need a 64-byte-aligned input address, as provided by a
    /// whole-file mapping. Mapped bytes must not be modified or truncated while
    /// borrowed. Opening scans the packed data and directories, so it can fault
    /// in the entire file before the first query. Only the per-level descriptors
    /// and scalar metadata are stored separately.
    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self, QwtbError> {
        use QwtbError::*;
        let header = bytes.get(..HEADER).ok_or(Truncated)?;
        if !cfg!(target_endian = "little")
            || !matches!(B, 256 | 512)
            || &header[..6] != b"QWTB\x01\x00"
            || header[6] != u8::from(B == 512)
            || usize::from(header[7]) != size_of::<T>()
        {
            return Err(Unsupported);
        }
        let n = word(header, 8)?;
        let sigma_raw = word(header, 16)?;
        let sigma: T = sigma_raw.as_();
        let n_levels = usize::from(u16::from_le_bytes(header[24..26].try_into().unwrap()));
        let expected_levels = if n == 0 {
            0
        } else {
            (msb(sigma) + 1).div_ceil(2) as usize
        };
        if sigma.as_() != sigma_raw || (n == 0 && sigma_raw != 0) || n_levels != expected_levels {
            return Err(Invalid);
        }
        let dir_end = HEADER + LEVEL * n_levels;
        let directory = bytes.get(HEADER..dir_end).ok_or(Truncated)?;
        let mut qvs = Vec::with_capacity(n_levels);
        for dir in directory.chunks_exact(LEVEL) {
            qvs.push(read_level(bytes, dir_end, dir, n)?);
        }

        // Follow the maximum-symbol path only after every level's counts are validated.
        let (mut start, mut end, mut actual_sigma) = (0, n, 0usize);
        for level in &qvs {
            for digit in (0..4).rev() {
                let lo = level.rank(digit, start).ok_or(Invalid)?;
                let hi = level.rank(digit, end).ok_or(Invalid)?;
                if hi > lo {
                    actual_sigma = (actual_sigma << 2) | usize::from(digit);
                    let offset = level.occs_smaller(digit).ok_or(Invalid)?;
                    (start, end) = (offset + lo, offset + hi);
                    break;
                }
            }
        }
        if actual_sigma != sigma_raw {
            return Err(Invalid);
        }
        Ok(Self {
            n,
            n_levels,
            sigma,
            qvs,
            prefetch_support: None,
        })
    }
}

pub(super) fn read_level<'a, const B: usize>(
    bytes: &'a [u8],
    dir_end: usize,
    dir: &[u8],
    n: usize,
) -> Result<SliceRSQVector<'a, B>, QwtbError> {
    use QwtbError::Invalid;
    if n.checked_mul(2) != Some(word(dir, 16)?) {
        return Err(Invalid);
    }
    let mut offsets = [0; 5];
    for (i, offset) in offsets.iter_mut().enumerate() {
        *offset = word(dir, 88 + 8 * i)?;
    }
    // Safety: these repr(C) types consist entirely of integer arrays;
    // every bit pattern is valid. region checks bounds and alignment.
    let (data, superblocks, mut samples) = unsafe {
        (
            region::<DataLine>(bytes, dir_end, word(dir, 0)?, count(dir, 8)?)?,
            region::<SuperblockPlain>(bytes, dir_end, word(dir, 24)?, count(dir, 32)?)?,
            [&[][..]; 4],
        )
    };
    for (i, sample) in samples.iter_mut().enumerate() {
        // Safety: every u32 bit pattern is valid.
        *sample = unsafe {
            region::<u32>(
                bytes,
                dir_end,
                word(dir, 40 + 8 * i)?,
                count(dir, 72 + 4 * i)?,
            )?
        };
    }
    SliceRSQVector::from_slices(n, data, superblocks, samples, offsets).ok_or(Invalid)
}

pub(super) fn word(entry: &[u8], i: usize) -> Result<usize, QwtbError> {
    usize::try_from(u64::from_le_bytes(entry[i..i + 8].try_into().unwrap()))
        .map_err(|_| QwtbError::Invalid)
}

pub(super) fn count(entry: &[u8], i: usize) -> Result<usize, QwtbError> {
    usize::try_from(u32::from_le_bytes(entry[i..i + 4].try_into().unwrap()))
        .map_err(|_| QwtbError::Invalid)
}

// Safety: T must be nonzero-sized and admit every initialized bit pattern.
unsafe fn region<T>(
    bytes: &[u8],
    dir_end: usize,
    offset: usize,
    count: usize,
) -> Result<&[T], QwtbError> {
    use QwtbError::*;
    if offset < dir_end {
        return Err(Invalid);
    }
    let end = count
        .checked_mul(size_of::<T>())
        .and_then(|len| offset.checked_add(len))
        .ok_or(Truncated)?;
    let region = bytes.get(offset..end).ok_or(Truncated)?;
    if !offset.is_multiple_of(align_of::<T>()) || !region.as_ptr().cast::<T>().is_aligned() {
        return Err(Misaligned);
    }
    // Safety: the input slice covers the complete aligned region, and T is POD.
    Ok(unsafe { std::slice::from_raw_parts(region.as_ptr().cast(), count) })
}

#[cfg(all(test, target_endian = "little"))]
mod tests;
