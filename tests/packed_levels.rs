#![cfg(target_endian = "little")]

use qwt::qvector::rs_qvector::SliceRSQVector;
use qwt::{AccessQuad, HqwtView, QwtView, RankQuad, SelectQuad};

#[repr(align(64))]
struct Aligned<const N: usize>([u8; N]);

// Compose the stored relative counters with at most two fused line ranks.
fn prefix_in_superblock<const B: usize>(
    level: &SliceRSQVector<'_, B>,
    end: usize,
) -> Option<[usize; 4]> {
    if end > level.len() {
        return None;
    }
    let sb = level.superblocks().get(end / (8 * B))?;
    let block = end / B % 8;
    let mut ranks = std::array::from_fn(|d| sb.block_counter(d as u8, block).unwrap());
    let mut start = end / B * B;
    while start < end {
        let counts = level.data_lines()[start / 256].rank_all((end - start).min(256))?;
        for (rank, count) in ranks.iter_mut().zip(counts) {
            *rank += count;
        }
        start += 256;
    }
    Some(ranks)
}

fn check_level<const B: usize>(level: &SliceRSQVector<'_, B>) {
    let mut positions: [Vec<usize>; 4] = Default::default();
    let mut prefix = [0; 4];
    assert_eq!(level.data_lines().len(), level.len().div_ceil(256));
    for (line_idx, line) in level.data_lines().iter().enumerate() {
        let masks: [(u128, u128); 4] =
            std::array::from_fn(|digit| line.select_masks(digit as u8).unwrap());
        assert_eq!(line.select_masks(4), None);
        assert_eq!(line.select_masks(u8::MAX), None);
        let mut ranks = [0; 4];
        for slot in 0..256 {
            assert_eq!(line.rank_all(slot), Some(ranks));
            let digit = line.get(slot).unwrap();
            for (d, &(first, second)) in masks.iter().enumerate() {
                let mask = if slot < 128 { first } else { second };
                assert_eq!((mask >> (slot % 128)) & 1 != 0, d == digit as usize);
            }
            assert_eq!(line.rank(digit, slot), Some(ranks[digit as usize]));
            assert_eq!(line.select(digit, ranks[digit as usize]), Some(slot));
            ranks[digit as usize] += 1;
            let pos = line_idx * 256 + slot;
            if pos < level.len() {
                if pos % (8 * B) == 0 {
                    prefix = [0; 4];
                }
                assert_eq!(prefix_in_superblock(level, pos), Some(prefix));
                assert_eq!(level.get(pos), Some(digit));
                positions[digit as usize].push(pos);
                prefix[digit as usize] += 1;
            }
        }
        assert_eq!(line.rank_all(256), Some(ranks));
        for (d, count) in ranks.into_iter().enumerate() {
            assert_eq!(line.select(d as u8, count), None);
        }
        assert_eq!(line.rank_all(257), None);
        assert_eq!(line.select(4, 0), None);
        assert_eq!(line.select(0, usize::MAX), None);
        assert_eq!(line.get(256), None);
    }
    if level.len() % (8 * B) == 0 {
        prefix = [0; 4];
    }
    assert_eq!(prefix_in_superblock(level, level.len()), Some(prefix));
    assert_eq!(prefix_in_superblock(level, level.len() + 1), None);
    assert_eq!(prefix_in_superblock(level, usize::MAX), None);
    assert_eq!(level.get(level.len()), None);

    let mut total = 0;
    for (d, (positions, samples)) in positions.iter().zip(level.select_samples()).enumerate() {
        let digit = d as u8;
        assert_eq!(level.digit_offsets()[d], total);
        total += positions.len();
        assert_eq!(level.rank(digit, level.len()), Some(positions.len()));
        for (occurrence, &pos) in positions.iter().enumerate() {
            assert_eq!(level.select(digit, occurrence), Some(pos));
        }
        assert_eq!(level.select(digit, positions.len()), None);

        let superblocks = level.superblocks();
        let span = 8 * B;
        for (sb_index, sb) in superblocks.iter().enumerate() {
            let start = sb_index * span;
            let base = positions.partition_point(|&pos| pos < start);
            assert_eq!(sb.superblock_counter(digit), Some(base));
            for block in (0..8).take_while(|&block| start + block * B <= level.len()) {
                let rank = positions.partition_point(|&pos| pos < start + block * B);
                assert_eq!(sb.rank(digit, block), Some(rank));
                assert_eq!(sb.block_counter(digit, block), Some(rank - base));
            }
            assert_eq!(sb.rank(4, 0), None);
            assert_eq!(sb.rank(digit, 8), None);
            assert_eq!(sb.block_counter(digit, usize::MAX), None);
        }
        let (sentinel, samples) = samples.split_last().unwrap();
        assert_eq!(*sentinel as usize, superblocks.len() - 1);
        if positions.is_empty() {
            assert_eq!(samples, [0]);
        } else {
            assert!(samples
                .iter()
                .map(|&id| id as usize)
                .eq(positions.iter().step_by(8192).map(|&pos| pos / span)));
        }
    }
    assert_eq!(level.digit_offsets()[4], total);
    assert_eq!(total, level.len());
}

#[test]
fn empty_views_have_no_levels() {
    let mut header = [0; 32];
    header[..8].copy_from_slice(b"QWTB\x01\x00\x00\x01");
    assert!(QwtView::<u8>::from_bytes(&header)
        .unwrap()
        .level(0)
        .is_none());
    header[..4].copy_from_slice(b"HQWB");
    assert!(HqwtView::<u8>::from_bytes(&header)
        .unwrap()
        .level(0)
        .is_none());
}

#[test]
fn plain_packed_levels() {
    fn check<const B: usize>(bytes: &[u8]) {
        let view = QwtView::<u8, B>::from_bytes(bytes).unwrap();
        for i in 0..view.n_levels() {
            let level = view.level(i).unwrap();
            assert_eq!(level.len(), view.len());
            check_level(level);
        }
        assert!(view.level(view.n_levels()).is_none());
    }
    check::<256>(&Aligned(*include_bytes!("../src/quadwt/qwtb/plain-256-v1.qwtb")).0);
    check::<512>(&Aligned(*include_bytes!("../src/quadwt/qwtb/plain-512-v1.qwtb")).0);
}

#[test]
fn huffman_packed_levels() {
    fn check<const B: usize>(bytes: &[u8]) {
        let view = HqwtView::<u8, B>::from_bytes(bytes).unwrap();
        assert_eq!(view.level(0).unwrap().len(), view.len());
        assert!(view.level(view.n_levels() - 1).unwrap().len() < view.len());
        for i in 0..view.n_levels() {
            check_level(view.level(i).unwrap());
        }
        assert!(view.level(usize::MAX).is_none());
    }
    check::<256>(
        &Aligned(*include_bytes!(
            "../src/quadwt/huffqwt/hqwb/huff-256-v1.hqwb"
        ))
        .0,
    );
    check::<512>(
        &Aligned(*include_bytes!(
            "../src/quadwt/huffqwt/hqwb/huff-512-v1.hqwb"
        ))
        .0,
    );
}
