use super::*;
use crate::{AccessUnsigned, OccsRangeUnsigned, RankUnsigned, SelectUnsigned, HQWT256, HQWT512};

#[repr(align(64))]
struct Aligned<const N: usize>([u8; N]);

// Emitted by hqwt{256,512}_to_bytes at fork commit 7c8584f.
const FIXTURE_256: &[u8] = include_bytes!("huff-256-v1.hqwb");
const FIXTURE_512: &[u8] = include_bytes!("huff-512-v1.hqwb");
static BYTES_256: Aligned<{ FIXTURE_256.len() }> = Aligned(*include_bytes!("huff-256-v1.hqwb"));
static BYTES_512: Aligned<{ FIXTURE_512.len() }> = Aligned(*include_bytes!("huff-512-v1.hqwb"));

fn fixture_input() -> Vec<u8> {
    (0..10001)
        .map(|i| {
            if i % 2 == 0 {
                0
            } else if i % 3 == 0 {
                3
            } else {
                10 + (i * 17 % 29) as u8
            }
        })
        .collect()
}

fn check<const B: usize, RS: WTSupport>(bytes: &[u8], owned: &HuffQWaveletTree<u8, RS>) {
    let view = HqwtView::<u8, B>::from_bytes(bytes).unwrap();
    assert!(view.lens.windows(2).any(|pair| pair[1] < pair[0]));
    for (level, dir) in view
        .qvs
        .iter()
        .zip(bytes[HEADER..].chunks_exact(HUFF_LEVEL))
    {
        for (actual, field) in level
            .payload_addresses()
            .into_iter()
            .zip([0, 24, 40, 48, 56, 64])
        {
            assert_eq!(actual, bytes[word(dir, field).unwrap()..].as_ptr());
        }
    }
    let data = fixture_input();
    assert!(view.iter().eq(data.iter().copied()));
    let mut counts = [0; 256];
    for (i, &symbol) in data.iter().enumerate() {
        let count = &mut counts[symbol as usize];
        assert_eq!(view.rank(symbol, i), Some(*count));
        assert_eq!(
            view.rank_prefetch(symbol, i),
            owned.rank_prefetch(symbol, i)
        );
        assert_eq!(view.select(symbol, *count), Some(i));
        *count += 1;
    }
    for (symbol, count) in counts.into_iter().enumerate() {
        let symbol = symbol as u8;
        assert_eq!(
            view.rank(symbol, view.len()),
            owned.rank(symbol, view.len())
        );
        assert_eq!(view.select(symbol, count), None);
        let (cursor, owned_cursor) = (view.select_cursor(symbol), owned.select_cursor(symbol));
        if count == 0 {
            assert!(cursor.is_none() && owned_cursor.is_none());
            continue;
        }
        let mut detached = HqwtView::<u8, B>::from_bytes(bytes)
            .unwrap()
            .select_state::<16>(symbol)
            .unwrap();
        let mut cursor = cursor.unwrap();
        let mut owned_cursor = owned_cursor.unwrap();
        assert_eq!(cursor.len(), count);
        assert_eq!(owned_cursor.len(), count);
        let positions = data.iter().enumerate().filter(|&(_, &v)| v == symbol);
        for (i, (position, _)) in positions.enumerate() {
            assert_eq!(cursor.next(), Some(position));
            assert_eq!(owned_cursor.next(), Some(position));
            assert_eq!(detached.next_in(&view), Some(position));
            assert_eq!(view.select(symbol, i), Some(position));
            assert_eq!(cursor.len(), count - i - 1);
        }
        assert_eq!(cursor.next(), None);
        assert_eq!(owned_cursor.next(), None);
        assert_eq!(detached.next_in(&view), None);
    }
    for range in [0..0, 255..513, 511..8193, 8192..data.len()] {
        let mut actual: Vec<_> = view.occs_range(range.clone()).unwrap().collect();
        actual.sort_unstable();
        let mut expected: Vec<_> = owned.occs_range(range).unwrap().collect();
        expected.sort_unstable();
        assert_eq!(actual, expected);
    }
    assert_eq!(view.select(0, usize::MAX), None);
    assert!(view.occs_range(..=usize::MAX).is_none());

    let mut detached = view.select_state::<16>(0).unwrap();
    assert_eq!(detached.next_in(&view), Some(0));
    let mut empty_bytes = [0; HEADER];
    empty_bytes[..8].copy_from_slice(b"HQWB\x01\x00\x00\x01");
    empty_bytes[6] = u8::from(B == 512);
    let empty = HqwtView::<u8, B>::from_bytes(&empty_bytes).unwrap();
    assert_eq!(detached.next_in(&empty), None);
    assert_eq!(detached.next_in(&view), None);
}

#[test]
fn writer_fixtures_match_owned_queries_and_alias_payloads() {
    check::<256, _>(&BYTES_256.0, &HQWT256::from(fixture_input()));
    check::<512, _>(&BYTES_512.0, &HQWT512::from(fixture_input()));
}

#[test]
fn detached_select_skips_after_reopening_view() {
    fn check<const B: usize>(bytes: &[u8]) {
        let source = fixture_input();
        let mut positions = source
            .iter()
            .enumerate()
            .filter_map(|(i, &symbol)| (symbol == 3).then_some(i));
        let mut detached = {
            let view = HqwtView::<u8, B>::from_bytes(bytes).unwrap();
            let mut detached = view.select_state::<16>(3).unwrap();
            assert_eq!(detached.next_in(&view), positions.next());
            detached
        };
        let reopened = HqwtView::<u8, B>::from_bytes(bytes).unwrap();
        assert!(detached.skip_to(513));
        let expected = positions.nth(512).unwrap();
        assert_eq!(detached.next_in(&reopened), Some(expected));
        assert_eq!(detached.next_in(&reopened), positions.next());
    }

    check::<256>(&BYTES_256.0);
    check::<512>(&BYTES_512.0);
}

#[test]
fn wide_symbol_does_not_alias_symbol_zero() {
    let mut bytes = Aligned(BYTES_256.0);
    // The symbol width lives in the header; decode entries use fixed-width indices.
    bytes.0[7] = 16;
    let view = HqwtView::<u128>::from_bytes(&bytes.0).unwrap();
    assert_eq!(view.rank(0, 1), Some(1));
    assert_eq!(view.rank_prefetch(0, 1), Some(1));
    assert_eq!(view.select(0, 0), Some(0));
    assert_eq!(view.select_cursor(0).unwrap().next(), Some(0));

    let absent = 1u128 << usize::BITS;
    assert_eq!(view.rank(absent, 1), None);
    assert_eq!(view.rank_prefetch(absent, 1), None);
    assert_eq!(view.select(absent, 0), None);
    assert!(view.select_cursor(absent).is_none());
    assert!(view.select_state::<16>(absent).is_none());
    assert_eq!(view.select_state::<16>(0).unwrap().next_in(&view), Some(0));
}

#[test]
fn rejects_invalid_tables_lengths_and_regions() {
    type View<'a> = HqwtView<'a, u8>;
    let bytes = &BYTES_256.0;
    let first_level = &bytes[HEADER..HEADER + HUFF_LEVEL];
    let levels = u16::from_le_bytes(bytes[16..18].try_into().unwrap()) as usize;
    let encode = HEADER + levels * HUFF_LEVEL;
    for cut in [HEADER - 1, encode + 4, bytes.len() - 1] {
        assert_eq!(
            View::from_bytes(&bytes[..cut]).unwrap_err(),
            QwtbError::Truncated
        );
    }
    let mut shifted = Aligned([0; FIXTURE_256.len() + 1]);
    shifted.0[1..].copy_from_slice(bytes);
    assert_eq!(
        View::from_bytes(&shifted.0[1..]).unwrap_err(),
        QwtbError::Misaligned
    );
    let mut changed = Aligned(*bytes);
    changed.0[encode + 4] ^= 1;
    assert_eq!(
        View::from_bytes(&changed.0).unwrap_err(),
        QwtbError::Invalid
    );
    let mut changed = Aligned(*bytes);
    changed.0[HEADER + LEVEL] ^= 1;
    assert_eq!(
        View::from_bytes(&changed.0).unwrap_err(),
        QwtbError::Invalid
    );
    let mut changed = Aligned(*bytes);
    changed.0[word(first_level, 24).unwrap()] ^= 1;
    assert_eq!(
        View::from_bytes(&changed.0).unwrap_err(),
        QwtbError::Invalid
    );
}

#[test]
fn rejects_terminal_code_for_a_continuing_path() {
    let mut bytes = Aligned(BYTES_256.0);
    let encode = HEADER + 3 * HUFF_LEVEL;
    let decode = encode + 39 * 8;
    let encode_code = encode + 28 * 8;
    let decode_code = decode + 5 * 4 + 2 * 12;
    // In this fixture 13 (base four) ends at depth two; 00 continues.
    // Change both tables so they still agree, without touching the levels.
    for at in [encode_code, decode_code] {
        assert_eq!(&bytes.0[at..at + 4], &7u32.to_le_bytes());
        bytes.0[at..at + 4].copy_from_slice(&0u32.to_le_bytes());
    }
    assert_eq!(
        HqwtView::<u8>::from_bytes(&bytes.0).unwrap_err(),
        QwtbError::Invalid
    );
}

#[test]
fn opens_empty_huff_tree() {
    let mut bytes = [0; HEADER];
    bytes[..8].copy_from_slice(b"HQWB\x01\x00\x00\x01");
    let view = HqwtView::<u8>::from_bytes(&bytes).unwrap();
    assert_eq!(view.get(0), None);
    assert_eq!(view.rank(0, 0), None);
    assert_eq!(view.select(0, 0), None);
    assert!(view.select_cursor(0).is_none());
    assert_eq!(view.occs_range(..).unwrap().next(), None);
}
