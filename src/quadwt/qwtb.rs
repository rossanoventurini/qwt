//! Plain QWTB v1 (32-byte header, 128-byte level entries, and aligned
//! little-endian payloads).

use super::{QWaveletTree, WTIndexable};
use crate::qvector::rs_qvector::{OwnedRSQVector, SliceRSQVector, SuperblockPlain, MAX_LEVEL_LEN};
use crate::qvector::DataLine;
use crate::utils::msb;
use crate::{RankQuad, WTSupport};
use num_traits::AsPrimitive;
use std::mem::{align_of, size_of};

/// Plain wavelet tree borrowing every level payload from QWTB bytes.
pub type QwtView<'a, T, const B: usize = 256> = QWaveletTree<T, SliceRSQVector<'a, B>>;

/// Why a QWTB or HQWB file could not be read or encoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QwtbError {
    /// The file or requested tree type is not supported by QWTB or HQWB v1.
    Unsupported,
    /// A header, directory, or payload region extends past the input.
    Truncated,
    /// A region's file offset or actual address is not sufficiently aligned.
    Misaligned,
    /// The metadata is inconsistent or does not fit the format.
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
        let sigma_raw = u64::from_le_bytes(header[16..24].try_into().unwrap());
        let sigma: T = num_traits::cast(sigma_raw).ok_or(Invalid)?;
        let n_levels = usize::from(u16::from_le_bytes(header[24..26].try_into().unwrap()));
        let expected_levels = if n == 0 {
            0
        } else {
            (msb(sigma) + 1).div_ceil(2) as usize
        };
        if (n == 0 && sigma_raw != 0) || n_levels != expected_levels {
            return Err(Invalid);
        }
        let dir_end = HEADER + LEVEL * n_levels;
        let directory = bytes.get(HEADER..dir_end).ok_or(Truncated)?;
        let mut qvs = Vec::with_capacity(n_levels);
        for dir in directory.chunks_exact(LEVEL) {
            qvs.push(read_level(bytes, dir_end, dir, n)?);
        }

        // Follow the maximum-symbol path only after every level's counts are validated.
        let (mut start, mut end, mut actual_sigma) = (0, n, 0u64);
        for level in &qvs {
            for digit in (0..4).rev() {
                let lo = level.rank(digit, start).ok_or(Invalid)?;
                let hi = level.rank(digit, end).ok_or(Invalid)?;
                if hi > lo {
                    actual_sigma = (actual_sigma << 2) | u64::from(digit);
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

impl<T: WTIndexable, const B: usize, const PFS: bool> QWaveletTree<T, OwnedRSQVector<B>, PFS>
where
    usize: AsPrimitive<T>,
{
    /// Encode an owned tree as little-endian QWTB v1 bytes, omitting optional prefetch tables.
    ///
    /// The returned vector is not guaranteed to be 64-byte aligned. To use
    /// [`QwtView::from_bytes`], map the whole file or copy into aligned storage.
    ///
    /// # Errors
    /// Returns an error if the tree's dimensions or maximum symbol do not fit the format.
    /// This is not a validator for trees obtained by deserializing untrusted input.
    pub fn to_qwtb_bytes(&self) -> Result<Vec<u8>, QwtbError> {
        let sigma: u64 = num_traits::cast(self.sigma).ok_or(QwtbError::Invalid)?;
        let expected_levels = if self.n == 0 {
            0
        } else {
            (msb(self.sigma) + 1).div_ceil(2) as usize
        };
        if (self.n == 0 && sigma != 0) || self.n_levels != expected_levels {
            return Err(QwtbError::Invalid);
        }
        let levels = self.qvs.get(..self.n_levels).ok_or(QwtbError::Invalid)?;
        let mut bytes = plain_header::<T, B>(self.n, sigma, levels.len())?;
        let start = bytes.len();
        reserve_payload(&mut bytes, start, levels)?;
        for (i, level) in levels.iter().enumerate() {
            write_level(&mut bytes, HEADER + LEVEL * i, level, self.n)?;
        }
        Ok(bytes)
    }
}

pub(super) fn plain_header<T, const B: usize>(
    n: usize,
    sigma: u64,
    levels: usize,
) -> Result<Vec<u8>, QwtbError> {
    let mut bytes = encode_header::<T, B>(b"QWTB", n, LEVEL * levels)?;
    bytes[16..24].copy_from_slice(&sigma.to_le_bytes());
    write_short(&mut bytes, 24, levels)?;
    Ok(bytes)
}

pub(super) fn encode_header<T, const B: usize>(
    magic: &[u8; 4],
    n: usize,
    directory_bytes: usize,
) -> Result<Vec<u8>, QwtbError> {
    if !matches!(B, 256 | 512) {
        return Err(QwtbError::Unsupported);
    }
    let mut bytes = vec![0; HEADER + directory_bytes];
    bytes[..4].copy_from_slice(magic);
    bytes[4] = 1;
    bytes[6] = u8::from(B == 512);
    bytes[7] = u8::try_from(size_of::<T>()).map_err(|_| QwtbError::Unsupported)?;
    write_word(&mut bytes, 8, n);
    Ok(bytes)
}

pub(super) fn reserve_payload<const B: usize>(
    bytes: &mut Vec<u8>,
    start: usize,
    levels: &[OwnedRSQVector<B>],
) -> Result<(), QwtbError> {
    let end = levels
        .iter()
        .try_fold(start, |end, level| {
            let (superblocks, samples) = level.rank_select_data();
            let end = end
                .checked_next_multiple_of(align_of::<DataLine>())?
                .checked_add(std::mem::size_of_val(level.packed_data()))?
                .checked_add(std::mem::size_of_val(superblocks))?;
            samples.into_iter().try_fold(end, |end, slice| {
                end.checked_add(std::mem::size_of_val(slice))
            })
        })
        .ok_or(QwtbError::Invalid)?;
    bytes
        .try_reserve_exact(end - bytes.len())
        .map_err(|_| QwtbError::Invalid)
}

pub(super) fn write_level<const B: usize>(
    bytes: &mut Vec<u8>,
    dir: usize,
    level: &OwnedRSQVector<B>,
    n: usize,
) -> Result<(), QwtbError> {
    let data = level.packed_data();
    if level.len() != n || data.len() != n.div_ceil(256) {
        return Err(QwtbError::Invalid);
    }
    let (superblocks, samples) = level.rank_select_data();
    let counts = [
        data.len(),
        superblocks.len(),
        samples[0].len(),
        samples[1].len(),
        samples[2].len(),
        samples[3].len(),
    ];
    let start = bytes.len();
    let (regions, end) = level_layout(
        &mut bytes[dir..dir + LEVEL],
        start,
        n,
        level.symbol_offsets(),
        counts,
    )?;
    bytes.resize(regions[0], 0);
    #[cfg(target_endian = "little")]
    {
        const {
            assert!(size_of::<DataLine>() == size_of::<[u128; 4]>());
        }
        // Safety: DataLine contains only four initialized u128 words and no padding.
        bytes.extend_from_slice(unsafe { packed_bytes(data) });
    }
    #[cfg(not(target_endian = "little"))]
    for word in data.iter().flat_map(DataLine::words) {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    #[cfg(target_endian = "little")]
    {
        const {
            assert!(size_of::<SuperblockPlain>() == size_of::<[u128; 4]>());
        }
        // Safety: SuperblockPlain contains only four initialized u128 words and no padding.
        bytes.extend_from_slice(unsafe { packed_bytes(superblocks) });
    }
    #[cfg(not(target_endian = "little"))]
    for word in superblocks.iter().flat_map(SuperblockPlain::words) {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    for sample in samples {
        #[cfg(target_endian = "little")]
        // Safety: u32 has no padding.
        bytes.extend_from_slice(unsafe { packed_bytes(sample) });
        #[cfg(not(target_endian = "little"))]
        for id in sample {
            bytes.extend_from_slice(&id.to_le_bytes());
        }
    }
    debug_assert_eq!(bytes.len(), end);
    Ok(())
}

#[cfg(target_endian = "little")]
// Safety: T must have no padding or uninitialized bytes.
unsafe fn packed_bytes<T>(values: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
}

pub(super) fn level_layout(
    dir: &mut [u8],
    start: usize,
    n: usize,
    offsets: [usize; 5],
    counts: [usize; 6],
) -> Result<([usize; 6], usize), QwtbError> {
    use QwtbError::Invalid;
    if n >= MAX_LEVEL_LEN {
        return Err(Invalid);
    }
    write_word(dir, 16, 2 * n);
    for (i, offset) in offsets.into_iter().enumerate() {
        write_word(dir, 88 + 8 * i, offset);
    }
    let mut at = start
        .checked_next_multiple_of(align_of::<DataLine>())
        .ok_or(Invalid)?;
    let mut regions = [0; 6];
    for (i, (offset_at, count_at, stride)) in [
        (0, 8, size_of::<DataLine>()),
        (24, 32, size_of::<SuperblockPlain>()),
        (40, 72, 4),
        (48, 76, 4),
        (56, 80, 4),
        (64, 84, 4),
    ]
    .into_iter()
    .enumerate()
    {
        regions[i] = at;
        write_word(dir, offset_at, at);
        dir[count_at..count_at + 4].copy_from_slice(&count_bytes(counts[i])?);
        at = at
            .checked_add(counts[i].checked_mul(stride).ok_or(Invalid)?)
            .ok_or(Invalid)?;
    }
    Ok((regions, at))
}

pub(super) fn write_word(bytes: &mut [u8], at: usize, value: usize) {
    bytes[at..at + 8].copy_from_slice(&(value as u64).to_le_bytes());
}

pub(super) fn write_short(bytes: &mut [u8], at: usize, value: usize) -> Result<(), QwtbError> {
    let value = u16::try_from(value).map_err(|_| QwtbError::Invalid)?;
    bytes[at..at + 2].copy_from_slice(&value.to_le_bytes());
    Ok(())
}

pub(super) fn count_bytes(value: usize) -> Result<[u8; 4], QwtbError> {
    u32::try_from(value)
        .map(u32::to_le_bytes)
        .map_err(|_| QwtbError::Invalid)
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
