//! A data structure for rank support provides an encoding scheme for counters of
//! symbols of a quad sequence up to the beginning of blocks of a fixed size
//! `B_SIZE`.

use super::{DataLine, RSSupport, RankDirectory};
use crate::utils::prefetch_read_NTA;
use crate::QVector;
use crate::{AccessQuad, RankQuad}; // Traits

use mem_dbg::MemDbg;
use mem_dbg::MemSize;
use serde::{Deserialize, Serialize};

/// The generic const `B_SIZE` specifies the number of symbols in each block.
/// The possible values are 256 (default) and 512.
/// The space overhead for 256 is 12.5% while 512 halves this
/// space overhead (6.25%) at the cost of (slightly) increasing the query time.
#[derive(Debug, Default, Clone, Serialize, Deserialize, MemSize, MemDbg, PartialEq)]
pub struct RSSupportPlain<const B_SIZE: usize = 256, SB = Box<[SuperblockPlain]>, SS = Box<[u32]>> {
    superblocks: SB,
    select_samples: [SS; 4],
}

impl<const B_SIZE: usize> RSSupport for RSSupportPlain<B_SIZE> {
    const BLOCK_SIZE: usize = B_SIZE;

    fn new(qv: &QVector) -> Self {
        Self::build(qv)
    }

    fn rank_block(&self, symbol: u8, i: usize) -> usize {
        self.rank_from_storage(symbol, i)
    }

    fn select_block(&self, symbol: u8, i: usize) -> (usize, usize) {
        self.select_from_storage(symbol, i)
    }

    fn prefetch(&self, pos: usize) {
        self.prefetch_storage(pos)
    }
}

impl<const B_SIZE: usize> RankDirectory for RSSupportPlain<B_SIZE, &[SuperblockPlain], &[u32]> {
    const BLOCK_SIZE: usize = B_SIZE;

    unsafe fn rank_block(&self, symbol: u8, i: usize) -> usize {
        self.rank_from_storage(symbol, i)
    }

    fn select_block(&self, symbol: u8, i: usize) -> (usize, usize) {
        self.select_from_storage(symbol, i)
    }

    fn prefetch(&self, pos: usize) {
        self.prefetch_storage(pos)
    }
}

impl<const B_SIZE: usize, SB: AsRef<[SuperblockPlain]>, SS: AsRef<[u32]>>
    RSSupportPlain<B_SIZE, SB, SS>
{
    pub(super) fn payloads(&self) -> (&[SuperblockPlain], [&[u32]; 4]) {
        (
            self.superblocks.as_ref(),
            self.select_samples.each_ref().map(AsRef::as_ref),
        )
    }

    /// Returns the number of occurrences of `symbol` up to the beginning
    /// of the block that contains position `i`.
    #[inline(always)]
    fn rank_from_storage(&self, symbol: u8, i: usize) -> usize {
        debug_assert!(symbol <= 3, "Symbols are in [0, 3].");

        let superblock_index = Self::superblock_index(i);
        let block_index = Self::block_index(i);

        unsafe {
            self.superblocks
                .as_ref()
                .get_unchecked(superblock_index)
                .get_rank(symbol, block_index & 7)
        }
    }

    /// Returns a pair `(position, rank)` where the position is the beginning of the block
    /// that contains the `i`th occurrence of `symbol`, and `rank` is the number of
    /// occurrences of `symbol` up to the beginning of this block.
    ///
    /// The caller must guarantee that `i` is not zero or greater than the length of the indexed sequence.
    #[inline(always)]
    fn select_from_storage(&self, symbol: u8, i: usize) -> (usize, usize) {
        let superblocks = self.superblocks.as_ref();
        let samples = self.select_samples[symbol as usize].as_ref();
        let sampled_i = (i - 1) / Self::SELECT_NUM_SAMPLES;

        let mut first_sblock_id = samples[sampled_i] as usize;
        let last_sblock_id = 1 + samples[sampled_i + 1] as usize; // dont worry we have a sentinel

        let step = f64::sqrt((last_sblock_id - first_sblock_id) as f64) as usize + 1;

        while first_sblock_id < last_sblock_id {
            if superblocks[first_sblock_id].get_superblock_counter(symbol) >= i {
                break;
            }
            first_sblock_id += step;
        }

        first_sblock_id -= step;

        while first_sblock_id < last_sblock_id {
            if superblocks[first_sblock_id].get_superblock_counter(symbol) >= i {
                break;
            }
            first_sblock_id += 1;
        }

        first_sblock_id -= 1;

        let mut position = first_sblock_id * B_SIZE * Self::BLOCKS_IN_SUPERBLOCK; // i.e., superblocksize
        let mut rank = superblocks[first_sblock_id].get_superblock_counter(symbol);

        // we have a sentinel block at the end. No way we can go too far.
        let (block_id, block_rank) =
            superblocks[first_sblock_id].block_predecessor(symbol, i - rank);

        position += block_id * B_SIZE;
        rank += block_rank;

        (position, rank)
    }

    #[inline(always)]
    fn prefetch_storage(&self, pos: usize) {
        let superblock_index = Self::superblock_index(pos);

        prefetch_read_NTA(self.superblocks.as_ref(), superblock_index);
    }
}

impl<const B_SIZE: usize> RSSupportPlain<B_SIZE> {
    fn build(qv: &QVector) -> Self {
        assert!(qv.len() < MAX_LEVEL_LEN);
        assert!(matches!(B_SIZE, 256 | 512));
        let mut superblocks = Vec::with_capacity(qv.len() / (B_SIZE * BLOCKS_IN_SUPERBLOCK) + 1);
        let mut select_samples: [Vec<u32>; 4] = std::array::from_fn(|_| Vec::new());
        rank_payloads::<B_SIZE, std::convert::Infallible>(
            qv.len(),
            |i| Ok(unsafe { qv.get_unchecked(i) } as usize),
            |item| {
                match item {
                    RankPayload::Superblock(block) => superblocks.push(block),
                    RankPayload::Sample(symbol, id) => select_samples[symbol].push(id),
                }
                Ok(())
            },
        )
        .unwrap();
        Self {
            superblocks: superblocks.into_boxed_slice(),
            select_samples: select_samples.map(Vec::into_boxed_slice),
        }
    }
}

pub(crate) const MAX_LEVEL_LEN: usize = 1
    << if usize::BITS - 4 < 43 {
        usize::BITS - 4
    } else {
        43
    };
pub(crate) const SELECT_NUM_SAMPLES: usize = 1 << 13;
pub(crate) const BLOCKS_IN_SUPERBLOCK: usize = 8;

pub(crate) const fn sample_count(total: usize) -> usize {
    total.saturating_sub(1) / SELECT_NUM_SAMPLES + 2
}

pub(crate) enum RankPayload {
    Superblock(SuperblockPlain),
    Sample(usize, u32),
}

// Consume the digits once, retaining just the current superblock and counters.
pub(crate) fn rank_payloads<const B: usize, E>(
    n: usize,
    mut digit: impl FnMut(usize) -> Result<usize, E>,
    mut emit: impl FnMut(RankPayload) -> Result<(), E>,
) -> Result<(), E> {
    use RankPayload::*;
    let size = B * BLOCKS_IN_SUPERBLOCK;
    let mut totals = [0; 4];
    let mut local = [0; 4];
    let mut current = SuperblockPlain::new(&totals);
    for i in 0..=n {
        if i != 0 && i.is_multiple_of(size) {
            emit(Superblock(current))?;
            current = SuperblockPlain::new(&totals);
            local = [0; 4];
        }
        if i.is_multiple_of(B) {
            let block = (i % size) / B;
            current.set_block_counters(block, &local);
            debug_assert!((0..4).all(|s| current.get_block_counter(s, block) == local[s as usize]));
        }
        if i != n {
            let s = digit(i)?;
            if totals[s] % SELECT_NUM_SAMPLES == 0 {
                emit(Sample(s, (i / size) as u32))?;
            }
            totals[s] += 1;
            local[s] += 1;
        }
    }
    let next_block = (n % size) / B + 1;
    if next_block < BLOCKS_IN_SUPERBLOCK {
        current.set_block_counters(next_block, &local);
    }
    emit(Superblock(current))?;
    for (s, total) in totals.into_iter().enumerate() {
        if total == 0 {
            emit(Sample(s, 0))?;
        }
        emit(Sample(s, (n / size) as u32))?;
    }
    Ok(())
}

impl<'a, const B: usize> RSSupportPlain<B, &'a [SuperblockPlain], &'a [u32]> {
    pub(super) fn validated(
        n: usize,
        data: &[DataLine],
        superblocks: &'a [SuperblockPlain],
        select_samples: [&'a [u32]; 4],
        offsets: [usize; 5],
    ) -> Option<Self> {
        let superblock_size = B * Self::BLOCKS_IN_SUPERBLOCK;
        if superblocks.len() != n / superblock_size + 1 {
            return None;
        }
        // Check exact counters, including the last partial block and the select sentinel.
        let mut totals = [0; 4];
        for (index, stored) in superblocks.iter().enumerate() {
            let base = totals;
            let mut expected = SuperblockPlain::new(&base);
            let start = index * superblock_size;
            for block in 0..Self::BLOCKS_IN_SUPERBLOCK {
                let pos = start + block * B;
                expected.set_block_counters(block, &std::array::from_fn(|s| totals[s] - base[s]));
                if pos > n {
                    break;
                }
                let end = (pos + B).min(n);
                for line_start in (pos..end).step_by(256) {
                    let line = &data[line_start / 256];
                    for symbol in 0..4u8 {
                        totals[symbol as usize] +=
                            line.rank(symbol, (end - line_start).min(256))?;
                    }
                }
            }
            if *stored != expected {
                return None;
            }
        }
        let mut offset = 0;
        for (symbol, samples) in select_samples.iter().enumerate() {
            if offsets[symbol] != offset {
                return None;
            }
            let count = totals[symbol];
            offset += count;
            let last = superblocks.len() - 1;
            if samples.len() != sample_count(count) || samples.last().copied()? as usize != last {
                return None;
            }
            if count == 0 {
                if samples[0] != 0 {
                    return None;
                }
                continue;
            }
            for (k, &sample) in samples[..samples.len() - 1].iter().enumerate() {
                let index = sample as usize;
                let target = k * Self::SELECT_NUM_SAMPLES;
                let before = superblocks.get(index)?.get_superblock_counter(symbol as u8);
                let after = superblocks
                    .get(index + 1)
                    .map_or(count, |sb| sb.get_superblock_counter(symbol as u8));
                if !(before..after).contains(&target) {
                    return None;
                }
            }
        }
        (offsets[4] == offset).then_some(Self {
            superblocks,
            select_samples,
        })
    }
}

impl<const B_SIZE: usize, SB, SS> RSSupportPlain<B_SIZE, SB, SS> {
    const SELECT_NUM_SAMPLES: usize = SELECT_NUM_SAMPLES;
    const BLOCKS_IN_SUPERBLOCK: usize = BLOCKS_IN_SUPERBLOCK;

    #[inline(always)]
    fn superblock_index(i: usize) -> usize {
        i / (B_SIZE * Self::BLOCKS_IN_SUPERBLOCK)
    }

    #[inline(always)]
    fn block_index(i: usize) -> usize {
        i / B_SIZE
    }
}

/// Stores counters for a superblock and its blocks.
/// We use a u128 for each of the 4 symbols.
/// A u128 is subdivided as follows:
/// - First 44 bits to store superblock counters
/// - Next 84 to store counters for 7 (out of 8) blocks (the first one is excluded)
#[derive(Debug, Default, Copy, Clone, Serialize, Deserialize, MemSize, MemDbg, PartialEq)]
#[mem_size(flat)]
#[repr(C, align(64))]
#[doc(hidden)]
pub struct SuperblockPlain {
    counters: [u128; 4],
}

impl SuperblockPlain {
    pub(crate) fn words(&self) -> &[u128; 4] {
        &self.counters
    }

    const BLOCKS_IN_SUPERBLOCK: usize = 8; // Number of blocks in each superblock

    /// Creates a new superblock initialized with the number of occurrences
    /// of the four symbols from the beginning of the text.
    fn new(sbc: &[usize; 4]) -> Self {
        let mut counters = [0u128; 4];
        for symbol in 0..4 {
            counters[symbol] = (sbc[symbol] as u128) << 84;
        }

        Self { counters }
    }

    #[inline(always)]
    fn get_rank(&self, symbol: u8, block_id: usize) -> usize {
        let data = unsafe { *self.counters.get_unchecked(symbol as usize) };
        let sb = (data >> 84) as usize;

        // We avoid a branch here. We want b be 0 if block_id is 0, real counter extracted from data otherwise
        let not_first = (block_id > 0) as usize;
        let b = ((data >> ((block_id - not_first) * 12)) as usize & 0b111111111111) * not_first;

        sb + b
    }

    fn get_superblock_counter(&self, symbol: u8) -> usize {
        (unsafe { *self.counters.get_unchecked(symbol as usize) } >> 84) as usize
    }

    fn set_block_counters(&mut self, block_id: usize, counters: &[usize; 4]) {
        assert!(block_id < 8);
        for &counter in counters.iter() {
            //assert!(counters[i] < SUPERBLOCK_SIZE);
            assert!(counter < (1 << 12));
        }
        if block_id == 0 {
            return;
        }

        for (symbol, &counter) in counters.iter().enumerate() {
            self.counters[symbol] |= (counter as u128) << ((block_id - 1) * 12);
        }
    }

    fn get_block_counter(&self, symbol: u8, block_id: usize) -> usize {
        debug_assert!(block_id < Self::BLOCKS_IN_SUPERBLOCK);

        if block_id == 0 {
            0
        } else {
            (self.counters[symbol as usize] >> ((block_id - 1) * 12) & 0b111111111111) as usize
        }
    }

    /// Returns the largest block id for `symbol` in this superblock
    /// such that its counter is smaller than `target` value.
    ///
    /// # TODO
    /// The loop is not (auto)vectorized but we know we are just searching for the
    /// predecessor x of a 12bit value in the last 84 bits of a u128.
    #[inline(always)]
    pub fn block_predecessor(&self, symbol: u8, target: usize) -> (usize, usize) {
        let mut cnt = self.counters[symbol as usize];
        let mut prev_cnt = 0;

        for block_id in 1..Self::BLOCKS_IN_SUPERBLOCK {
            let curr_cnt = (cnt & 0b111111111111) as usize;
            if curr_cnt >= target {
                return (block_id - 1, prev_cnt);
            }
            cnt >>= 12;
            prev_cnt = curr_cnt;
        }

        (Self::BLOCKS_IN_SUPERBLOCK - 1, prev_cnt)
    }
}
