//! Invariant tests for `RSQVector`: every way of building a value must give
//! `rank` a superblock for each position in `0..=len` (issue #47).

use super::*;

fn vector<const B: usize>(n: usize) -> RSQVector<RSSupportPlain<B>> {
    (0..n).map(|x| (x % 4) as u8).collect()
}

fn default_is_the_empty_vector<const B: usize>() {
    let empty = vector::<B>(0);
    let default = RSQVector::<RSSupportPlain<B>>::default();
    assert_eq!(default, empty);
    for symbol in 0..4 {
        assert_eq!(default.rank(symbol, 0), Some(0));
        assert_eq!(default.rank(symbol, 1), None);
        assert_eq!(default.select(symbol, 0), None);
    }
}

#[test]
fn default_has_rank_support() {
    default_is_the_empty_vector::<256>();
    default_is_the_empty_vector::<512>();
}

fn deserialize_checks_superblocks<const B: usize>() {
    // Lengths around the superblock boundary survive a round trip.
    for n in [0, 1, 8 * B - 1, 8 * B, 8 * B + 1, 3 * 8 * B] {
        let v = vector::<B>(n);
        let bytes = bincode::serialize(&v).unwrap();
        let back: RSQVector<RSSupportPlain<B>> = bincode::deserialize(&bytes).unwrap();
        assert_eq!(back, v);
    }

    // Too few (or too many) superblocks for the stored length are rejected.
    let long = 3 * 8 * B;
    for (len, support_len) in [(long, 10), (10, long), (8 * B, 8 * B - 1)] {
        let mut v = vector::<B>(len);
        v.rs_support = vector::<B>(support_len).rs_support;
        let bytes = bincode::serialize(&v).unwrap();
        assert!(bincode::deserialize::<RSQVector<RSSupportPlain<B>>>(&bytes).is_err());
    }
    let mut v = vector::<B>(10);
    v.rs_support = RSSupportPlain::default();
    let bytes = bincode::serialize(&v).unwrap();
    assert!(bincode::deserialize::<RSQVector<RSSupportPlain<B>>>(&bytes).is_err());
}

#[test]
fn deserialize_rejects_inconsistent_superblocks() {
    deserialize_checks_superblocks::<256>();
    deserialize_checks_superblocks::<512>();
}

/// Earlier releases serialized default (and empty-tree) vectors without any
/// superblock: they still load, with the support rebuilt.
#[test]
fn deserialize_repairs_empty_vector_without_superblocks() {
    let legacy = RSQVector256 {
        qv: QVector::default(),
        rs_support: RSSupportPlain::default(),
        n_occs_smaller: [0; 5],
    };
    let bytes = bincode::serialize(&legacy).unwrap();
    let back: RSQVector256 = bincode::deserialize(&bytes).unwrap();
    assert_eq!(back, vector::<256>(0));
    assert_eq!(back.rank(0, 0), Some(0));
}
