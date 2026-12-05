use super::*;
use crate::{AccessUnsigned, OccsRangeUnsigned, RankUnsigned, SelectUnsigned, QWT512};
use std::ops::Bound;

#[test]
fn rejects_overflowing_range_bounds() {
    let view = View::from_bytes(&BYTES.0).unwrap();
    assert!(view.occs_range(..=usize::MAX).is_none());
    assert!(view
        .occs_range((Bound::Excluded(usize::MAX), Bound::Unbounded))
        .is_none());
}

#[repr(align(64))]
struct Aligned<const N: usize>([u8; N]);

// qwt512_to_bytes from fork commit 7c8584f, using fixture_input() below.
const FIXTURE: &[u8; 22308] = include_bytes!("plain-512-v1.qwtb");
static BYTES: Aligned<{ FIXTURE.len() }> = Aligned(*FIXTURE);

type View<'a> = QwtView<'a, u8, 512>;

fn fixture_input() -> Vec<u8> {
    (0..20_001)
        .map(|i| match i % 7 {
            0 => 2,
            1 => 19,
            _ => 241,
        })
        .collect()
}

#[test]
fn existing_writer_fixture_matches_owned_and_aliases_every_payload() {
    let bytes = &BYTES.0;
    let data = fixture_input();
    let owned = QWT512::from(data.clone());
    let view = View::from_bytes(bytes).unwrap();
    assert_eq!(view.n_levels, 4);
    for (level, dir) in view.qvs.iter().zip(bytes[HEADER..].chunks_exact(LEVEL)) {
        for (actual, field) in level
            .payload_addresses()
            .into_iter()
            .zip([0, 24, 40, 48, 56, 64])
        {
            assert_eq!(actual, bytes[word(dir, field).unwrap()..].as_ptr());
        }
    }
    let mut occurrences = [0; 256];
    for (i, &symbol) in data.iter().enumerate() {
        assert_eq!(view.get(i), owned.get(i));
        assert_eq!(view.rank(symbol, i), owned.rank(symbol, i));
        let count = &mut occurrences[symbol as usize];
        assert_eq!(view.select(symbol, *count), owned.select(symbol, *count));
        *count += 1;
    }
    for i in [0, 255, 256, 511, 512, 4095, 4096, 8191, 8192, owned.len()] {
        for symbol in [0, 2, 19, 240, 241, 242] {
            assert_eq!(view.rank(symbol, i), owned.rank(symbol, i));
        }
    }
    for (symbol, count) in occurrences.into_iter().enumerate() {
        assert_eq!(view.select(symbol as u8, count), None);
    }
    assert_eq!(view.get(owned.len()), None);
    assert_eq!(view.select(2, usize::MAX), None);
}

#[test]
fn rejects_truncated_misaligned_and_inconsistent_payloads() {
    use QwtbError::*;
    for end in [0, HEADER - 1, HEADER, 576, FIXTURE.len() - 1] {
        assert_eq!(View::from_bytes(&BYTES.0[..end]).unwrap_err(), Truncated);
    }
    let mut shifted = Aligned([0; FIXTURE.len() + 1]);
    shifted.0[1..].copy_from_slice(FIXTURE);
    assert_eq!(View::from_bytes(&shifted.0[1..]).unwrap_err(), Misaligned);
    assert_eq!(
        QwtView::<u8, 256>::from_bytes(FIXTURE).unwrap_err(),
        Unsupported
    );
    assert_eq!(
        QwtView::<u16, 512>::from_bytes(FIXTURE).unwrap_err(),
        Unsupported
    );

    let dir = &FIXTURE[HEADER..HEADER + LEVEL];
    let counter = word(dir, 24).unwrap();
    let second_sample = word(dir, 64).unwrap() + 4;
    for (at, expected) in [
        (6, Unsupported),
        (16, Invalid),
        (HEADER, Misaligned),
        (HEADER + 16, Invalid),
        (HEADER + 88, Invalid),
        (counter, Invalid),
        (second_sample, Invalid),
    ] {
        let mut bytes = Aligned(*FIXTURE);
        bytes.0[at] ^= 1;
        assert_eq!(
            View::from_bytes(&bytes.0).unwrap_err(),
            expected,
            "offset {at}"
        );
    }
}

#[test]
fn block_256_fixture_ends_at_superblock_boundary() {
    // qwt256_to_bytes from fork commit 7c8584f, with 2048 symbols cycling 0..4.
    static BYTES_256: Aligned<864> = Aligned(*include_bytes!("plain-256-v1.qwtb"));
    let view = QwtView::<u8>::from_bytes(&BYTES_256.0).unwrap();
    for symbol in 0..4 {
        assert_eq!(view.rank(symbol, 2048), Some(512));
        assert_eq!(view.select(symbol, 511), Some(2044 + usize::from(symbol)));
    }
    assert_eq!(view.get(2047), Some(3));
}

#[test]
fn select_cursor_matches_source_and_owned() {
    use crate::{WTSupport, QWT256};

    fn check<const B: usize, RS: WTSupport>(
        bytes: &[u8],
        owned: QWaveletTree<u8, RS>,
        source: &[u8],
    ) {
        let view = QwtView::<u8, B>::from_bytes(bytes).unwrap();
        for symbol in 0..=view.sigma {
            let mut detached = QwtView::<u8, B>::from_bytes(bytes)
                .unwrap()
                .select_state::<16>(symbol)
                .unwrap();
            let mut borrowed = view.select_cursor(symbol).unwrap();
            let mut owned_cursor = owned.select_cursor(symbol).unwrap();
            let positions = source.iter().enumerate().filter(|&(_, &v)| v == symbol);
            let count = positions.clone().count();
            assert_eq!(borrowed.len(), count);
            assert_eq!(owned_cursor.len(), count);
            for (i, (position, _)) in positions.enumerate() {
                assert_eq!(borrowed.next(), Some(position));
                assert_eq!(owned_cursor.next(), Some(position));
                assert_eq!(detached.next_in(&view), Some(position));
                assert_eq!(view.select(symbol, i), Some(position));
                assert_eq!(borrowed.len(), count - i - 1);
            }
            assert_eq!(borrowed.next(), None);
            assert_eq!(owned_cursor.next(), None);
            assert_eq!(detached.next_in(&view), None);
        }
        assert!(view.select_cursor(view.sigma + 1).is_none());

        let mut detached = view.select_state::<16>(2).unwrap();
        assert_eq!(detached.next_in(&view), view.select(2, 0));
        let mut empty_bytes = [0; HEADER];
        empty_bytes[..8].copy_from_slice(b"QWTB\x01\x00\x00\x01");
        empty_bytes[6] = u8::from(B == 512);
        let empty = QwtView::<u8, B>::from_bytes(&empty_bytes).unwrap();
        assert_eq!(detached.next_in(&empty), None);
        assert_eq!(detached.next_in(&view), None);
    }

    static BYTES_256: Aligned<864> = Aligned(*include_bytes!("plain-256-v1.qwtb"));
    let source: Vec<u8> = (0..4).cycle().take(2048).collect();
    check::<256, _>(&BYTES_256.0, QWT256::from(source.clone()), &source);
    let source = fixture_input();
    check::<512, _>(&BYTES.0, QWT512::from(source.clone()), &source);
}

#[test]
fn detached_select_resumes_across_view_instances() {
    let (mut first, mut second) = {
        let view = View::from_bytes(&BYTES.0).unwrap();
        assert!(view.select_state::<3>(2).is_none());
        let mut first = view.select_state::<4>(2).unwrap();
        let mut second = view.select_state::<4>(19).unwrap();
        assert_eq!(first.next_in(&view), Some(0));
        assert_eq!(second.next_in(&view), Some(1));
        (first, second)
    };
    let view = View::from_bytes(&BYTES.0).unwrap();
    assert_eq!(second.next_in(&view), Some(8));
    assert_eq!(first.next_in(&view), Some(7));
    assert!(view.select_state::<4>(1).unwrap().is_empty());
    assert!(view.select_state::<4>(242).is_none());
    assert!(!second.skip_to(usize::MAX));
    assert_eq!(second.next_in(&view), None);
}

#[test]
fn detached_select_checks_stale_hints() {
    let original = QWT512::from(vec![1u8, 0, 1, 1]);
    let mut cursor = original.select_state::<1>(1).unwrap();
    assert!(cursor.skip_to(1));
    assert_eq!(cursor.next_in(&original), Some(2));
    // The old position still holds the digit, but its occurrence index changed.
    let other = QWT512::from(vec![1u8, 1, 1, 1]);
    assert_eq!(cursor.next_in(&other), None);
    assert_eq!(cursor.next_in(&original), None);

    let empty = QWT512::from(Vec::<u8>::new());
    let mut cursor = original.select_state::<1>(1).unwrap();
    assert_eq!(cursor.next_in(&empty), None);
}

#[test]
fn empty_view_has_no_levels_and_handles_queries() {
    let mut bytes = [0; HEADER];
    bytes[..8].copy_from_slice(b"QWTB\x01\x00\x01\x01");
    let view = View::from_bytes(&bytes).unwrap();
    assert!(view.qvs.is_empty());
    assert_eq!(view.get(0), None);
    assert_eq!(view.rank(0, 0), Some(0));
    assert_eq!(unsafe { view.rank_prefetch_unchecked(0, 0) }, 0);
    assert_eq!(view.select(0, 0), None);
    assert!(view.select_cursor(0).is_none());
}
