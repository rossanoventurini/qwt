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

fn check<const B: usize, RS: WTSupport, const PFS: bool>(
    bytes: &[u8],
    owned: &HuffQWaveletTree<u8, RS, PFS>,
) {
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
}

#[test]
fn writer_fixtures_match_owned_queries_and_alias_payloads() {
    check::<256, _, _>(&BYTES_256.0, &HQWT256::from(fixture_input()));
    check::<512, _, _>(&BYTES_512.0, &HQWT512::from(fixture_input()));
}

fn check_encoded<const B: usize, const PFS: bool>(
    owned: HuffQWaveletTree<u8, OwnedRSQVector<B>, PFS>,
) {
    let bytes = owned.to_hqwb_bytes().unwrap();
    assert_eq!(&bytes[..6], b"HQWB\x01\x00");
    assert_eq!(bytes[6..8], [u8::from(B == 512), 1]);
    assert_eq!(word(&bytes, 8), Ok(10_001));
    assert_eq!(bytes[16..22], [3, 0, 39, 0, 7, 0]);
    assert_eq!(word(&bytes, HEADER + LEVEL), Ok(10_001));
    let encode = HEADER + 3 * HUFF_LEVEL;
    let first_payload = word(&bytes[HEADER..], 0).unwrap();
    assert_eq!(
        first_payload,
        (encode + 39 * 8 + 7 * 4 + 31 * 12).next_multiple_of(64)
    );
    assert_eq!(&bytes[encode + 4..encode + 8], &2u32.to_le_bytes());
    assert_eq!(&bytes[encode + 8..encode + 16], &[0; 8]);

    let mut storage = vec![0; bytes.len() + 63];
    let start = storage.as_ptr().align_offset(64);
    storage[start..start + bytes.len()].copy_from_slice(&bytes);
    check::<B, _, PFS>(&storage[start..start + bytes.len()], &owned);
}

#[test]
fn encodes_both_block_sizes_and_omits_prefetch_tables() {
    let data = fixture_input();
    check_encoded(HQWT256::from(data.clone()));
    check_encoded(crate::HQWT512Pfs::from(data));
}

fn fixed_encoder_tree<const B: usize>() -> HuffQWaveletTree<u8, OwnedRSQVector<B>> {
    // Pin the code assignments: the builder can order equal-length codes differently.
    HuffQWaveletTree {
        n: 771,
        n_levels: 2,
        codes_encode: [(0, 2), (0, 0), (4, 4), (5, 4)]
            .map(|(content, len)| PrefixCode { content, len })
            .to_vec(),
        codes_decode: vec![vec![], vec![], vec![(0, 0)], vec![], vec![(4, 2), (5, 3)]],
        qvs: vec![
            [0u8, 1, 1].into_iter().cycle().take(771).collect(),
            [0u8, 1].into_iter().cycle().take(514).collect(),
        ],
        lens: vec![771, 514],
        phantom_data: PhantomData,
        prefetch_support: None,
    }
}

#[test]
fn encodes_exact_v1_bytes_for_both_block_sizes() {
    // Both images were emitted by the pre-optimization encoder at 6430445.
    assert_eq!(
        fixed_encoder_tree::<256>().to_hqwb_bytes().unwrap(),
        include_bytes!("encoder-256-v1.hqwb").as_slice(),
    );
    assert_eq!(
        fixed_encoder_tree::<512>().to_hqwb_bytes().unwrap(),
        include_bytes!("encoder-512-v1.hqwb").as_slice(),
    );
}

#[test]
fn encodes_empty_and_single_symbol_trees() {
    let empty = HQWT256::<u8>::from(vec![]).to_hqwb_bytes().unwrap();
    assert_eq!(empty.len(), HEADER);
    assert_eq!(HqwtView::<u8>::from_bytes(&empty).unwrap().len(), 0);

    let bytes = HQWT512::from(vec![9u16; 17]).to_hqwb_bytes().unwrap();
    let mut storage = Aligned([0; 1024]);
    storage.0[..bytes.len()].copy_from_slice(&bytes);
    let view = HqwtView::<u16, 512>::from_bytes(&storage.0[..bytes.len()]).unwrap();
    assert!(view.iter().eq([9; 17]));
    assert_eq!(view.rank(9, 17), Some(17));
    assert_eq!(view.select(9, 16), Some(16));
}

#[test]
fn rejects_an_encode_table_that_exceeds_v1_width() {
    let tree = HQWT256::from(vec![0u16, u16::MAX]);
    assert_eq!(tree.to_hqwb_bytes(), Err(QwtbError::Invalid));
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

    let absent = 1u128 << usize::BITS;
    assert_eq!(view.rank(absent, 1), None);
    assert_eq!(view.rank_prefetch(absent, 1), None);
    assert_eq!(view.select(absent, 0), None);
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
    assert_eq!(view.occs_range(..).unwrap().next(), None);
}
