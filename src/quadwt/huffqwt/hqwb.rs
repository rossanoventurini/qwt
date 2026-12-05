//! HQWB v1. Level entries extend the QWTB layout with an
//! eight-byte logical length; the Huffman code tables follow the directory.

use std::{marker::PhantomData, mem::size_of};

use num_traits::AsPrimitive;

use super::{HuffQWaveletTree, PrefixCode};
use crate::quadwt::qwtb::{
    count, count_bytes, encode_header, read_level, reserve_payload, word, write_level, write_short,
    write_word, QwtbError, HEADER, LEVEL,
};
use crate::qvector::rs_qvector::{OwnedRSQVector, SliceRSQVector};
use crate::{RankQuad, WTIndexable, WTSupport};

/// Huffman wavelet tree borrowing each level payload from HQWB bytes.
pub type HqwtView<'a, T, const B: usize = 256> = HuffQWaveletTree<T, SliceRSQVector<'a, B>>;

pub(in crate::quadwt) const HUFF_LEVEL: usize = LEVEL + 8;

impl<'a, T: WTIndexable, const B: usize> HqwtView<'a, T, B>
where
    usize: AsPrimitive<T>,
{
    /// Validate and borrow HQWB v1 bytes without copying any level payload.
    ///
    /// This works on little-endian hosts with 256- or 512-symbol blocks and
    /// 64-byte-aligned input, such as a whole-file mapping. The mapping must
    /// stay immutable and must not be truncated while borrowed. Opening scans
    /// every level and may page in the entire file; the Huffman code tables
    /// and per-level metadata are decoded into owned memory.
    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self, QwtbError> {
        use QwtbError::*;
        let header = bytes.get(..HEADER).ok_or(Truncated)?;
        if !cfg!(target_endian = "little")
            || !matches!(B, 256 | 512)
            || &header[..6] != b"HQWB\x01\x00"
            || header[6] != u8::from(B == 512)
            || usize::from(header[7]) != size_of::<T>()
        {
            return Err(Unsupported);
        }
        let n = word(header, 8)?;
        let u16_at = |i| usize::from(u16::from_le_bytes(header[i..i + 2].try_into().unwrap()));
        let (n_levels, encode_len, buckets) = (u16_at(16), u16_at(18), u16_at(20));
        let max_bits = 2 * n_levels;
        if max_bits > u32::BITS as usize
            || (n == 0 && (n_levels != 0 || encode_len != 0 || buckets != 0))
            || (n != 0 && (n_levels == 0 || encode_len == 0 || buckets != max_bits + 1))
        {
            return Err(Invalid);
        }
        let dir_end = HEADER + HUFF_LEVEL * n_levels;
        let directory = bytes.get(HEADER..dir_end).ok_or(Truncated)?;
        let mut tables = bytes.get(dir_end..).ok_or(Truncated)?;
        let mut codes_encode = Vec::with_capacity(encode_len);
        let mut leaves = 0;
        for entry in take(&mut tables, encode_len, 8)?.chunks_exact(8) {
            let content = u32::from_le_bytes(entry[..4].try_into().unwrap());
            let len = u32::from_le_bytes(entry[4..].try_into().unwrap());
            if len as usize > max_bits || len % 2 != 0 || (len < u32::BITS && content >= (1 << len))
            {
                return Err(Invalid);
            }
            leaves += usize::from(len != 0);
            codes_encode.push(PrefixCode { content, len });
        }
        let mut remaining = leaves;
        let mut codes_decode = Vec::with_capacity(buckets);
        for bits in 0..buckets {
            let entries = count(take(&mut tables, 1, 4)?, 0)?;
            if entries != 0 && (bits == 0 || bits % 2 != 0 || entries > remaining) {
                return Err(Invalid);
            }
            remaining -= entries;
            let mut bucket = Vec::with_capacity(entries);
            for entry in take(&mut tables, entries, 12)?.chunks_exact(12) {
                let content = u32::from_le_bytes(entry[..4].try_into().unwrap());
                let index = word(entry, 4)?;
                let symbol: T = index.as_();
                let code = codes_encode.get(index).ok_or(Invalid)?;
                if symbol.as_() != index
                    || (code.content, code.len as usize) != (content, bits)
                    || bucket.last().is_some_and(|&(last, _)| last >= content)
                {
                    return Err(Invalid);
                }
                bucket.push((content, symbol));
            }
            codes_decode.push(bucket);
        }
        if remaining != 0 {
            return Err(Invalid);
        }
        let payload_start = bytes.len() - tables.len();
        let mut qvs = Vec::with_capacity(n_levels);
        let mut lens = Vec::with_capacity(n_levels);
        let mut previous_len = n;
        for dir in directory.chunks_exact(HUFF_LEVEL) {
            let len = word(dir, LEVEL)?;
            if len == 0 || len > previous_len || (lens.is_empty() && len != n) {
                return Err(Invalid);
            }
            qvs.push(read_level(bytes, payload_start, dir, len)?);
            lens.push(len);
            previous_len = len;
        }
        let view = Self {
            n,
            n_levels,
            codes_encode,
            codes_decode,
            qvs,
            lens,
            phantom_data: PhantomData,
            prefetch_support: None,
        };
        if n != 0 {
            view.validate_paths(leaves)?;
        }
        Ok(view)
    }

    // Follow nonempty prefix ranges, not individual symbols. Each range must
    // either end now with a code or fit wholly in the next level, as assumed
    // by shared access, rank, and range iteration.
    fn validate_paths(&self, leaves: usize) -> Result<(), QwtbError> {
        use QwtbError::Invalid;
        let mut seen = 0;
        let mut budget = leaves * self.n_levels;
        let mut covered = vec![0; self.n_levels];
        let mut pending = vec![(0, 0, self.n, 0u32)];
        while let Some((depth, start, end, prefix)) = pending.pop() {
            budget = budget.checked_sub(1).ok_or(Invalid)?;
            covered[depth] = usize::checked_add(covered[depth], end - start).ok_or(Invalid)?;
            let level = &self.qvs[depth];
            let next_len = self.lens.get(depth + 1).copied().unwrap_or(0);
            for digit in 0..4 {
                let lo = level.rank(digit, start).ok_or(Invalid)?;
                let hi = level.rank(digit, end).ok_or(Invalid)?;
                if lo == hi {
                    continue;
                }
                let offset = level.occs_smaller(digit).ok_or(Invalid)?;
                let child = (prefix << 2) | u32::from(digit);
                let terminal = self.codes_decode[2 * (depth + 1)]
                    .binary_search_by_key(&child, |(code, _)| *code)
                    .is_ok();
                if terminal && offset + lo >= next_len {
                    seen += 1;
                } else if !terminal && offset + hi <= next_len {
                    pending.push((depth + 1, offset + lo, offset + hi, child));
                } else {
                    return Err(Invalid);
                }
            }
        }
        if seen != leaves || covered != self.lens {
            return Err(Invalid);
        }
        Ok(())
    }
}

impl<T: WTIndexable, const B: usize, const PFS: bool> HuffQWaveletTree<T, OwnedRSQVector<B>, PFS>
where
    usize: AsPrimitive<T>,
{
    /// Encode an owned tree as little-endian HQWB v1 bytes, omitting optional prefetch tables.
    ///
    /// The returned vector is not guaranteed to be 64-byte aligned. To use
    /// [`HqwtView::from_bytes`], map the whole file or copy into aligned storage.
    ///
    /// # Errors
    /// Returns an error if the tree's dimensions or Huffman tables do not fit the format.
    /// In particular, the dense encode table can have at most 65,535 entries.
    /// This is not a validator for trees obtained by deserializing untrusted input.
    pub fn to_hqwb_bytes(&self) -> Result<Vec<u8>, QwtbError> {
        use QwtbError::Invalid;
        let n_levels = self.n_levels;
        let (encode, decode) = (&self.codes_encode, &self.codes_decode);
        let levels = self.qvs.get(..n_levels).ok_or(Invalid)?;
        let lens = self.lens.get(..n_levels).ok_or(Invalid)?;
        let mut bytes = huff_header::<T, B>(self.n, n_levels, encode, decode, levels)?;
        let mut previous_len = self.n;
        for (i, (level, &len)) in levels.iter().zip(lens).enumerate() {
            if len == 0 || len > previous_len || (i == 0 && len != self.n) {
                return Err(Invalid);
            }
            let dir = HEADER + HUFF_LEVEL * i;
            write_word(&mut bytes, dir + LEVEL, len);
            write_level(&mut bytes, dir, level, len)?;
            previous_len = len;
        }
        Ok(bytes)
    }
}

pub(in crate::quadwt) fn huff_header<T: WTIndexable, const B: usize>(
    n: usize,
    n_levels: usize,
    encode: &[PrefixCode],
    decode: &[Vec<(u32, T)>],
    levels: &[OwnedRSQVector<B>],
) -> Result<Vec<u8>, QwtbError> {
    use QwtbError::Invalid;
    if n_levels > u32::BITS as usize / 2
        || (n == 0 && (n_levels != 0 || !encode.is_empty() || !decode.is_empty()))
        || (n != 0 && (n_levels == 0 || encode.is_empty() || decode.len() != 2 * n_levels + 1))
    {
        return Err(Invalid);
    }
    let mut bytes = encode_header::<T, B>(b"HQWB", n, HUFF_LEVEL * n_levels)?;
    write_short(&mut bytes, 16, n_levels)?;
    write_short(&mut bytes, 18, encode.len())?;
    write_short(&mut bytes, 20, decode.len())?;
    let table_start = bytes.len();
    let encode_len = 8 * encode.len();
    let table_end = decode
        .iter()
        .try_fold(table_start + encode_len, |end, bucket| {
            end.checked_add(4)?
                .checked_add(12usize.checked_mul(bucket.len())?)
        })
        .ok_or(Invalid)?;
    reserve_payload(&mut bytes, table_end, levels)?;
    bytes.resize(table_end, 0);
    let (encode_bytes, mut decode_bytes) = bytes[table_start..].split_at_mut(encode_len);
    for (entry, code) in encode_bytes.chunks_exact_mut(8).zip(encode) {
        entry[..4].copy_from_slice(&code.content.to_le_bytes());
        entry[4..].copy_from_slice(&code.len.to_le_bytes());
    }
    for bucket in decode {
        let (count, tail) = decode_bytes.split_at_mut(4);
        count.copy_from_slice(&count_bytes(bucket.len())?);
        let (entries, tail) = tail.split_at_mut(12 * bucket.len());
        decode_bytes = tail;
        for (entry, &(content, symbol)) in entries.chunks_exact_mut(12).zip(bucket) {
            let index: usize = symbol.as_();
            entry[..4].copy_from_slice(&content.to_le_bytes());
            entry[4..].copy_from_slice(&(index as u64).to_le_bytes());
        }
    }
    Ok(bytes)
}

fn take<'a>(bytes: &mut &'a [u8], count: usize, stride: usize) -> Result<&'a [u8], QwtbError> {
    let len = count.checked_mul(stride).ok_or(QwtbError::Truncated)?;
    let (head, tail) = bytes.split_at_checked(len).ok_or(QwtbError::Truncated)?;
    *bytes = tail;
    Ok(head)
}

#[cfg(all(test, target_endian = "little"))]
mod tests;
