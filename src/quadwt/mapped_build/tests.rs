use super::*;
use crate::{
    qvector::rs_qvector::OwnedRSQVector, HqwtView, HuffQWaveletTree, QWaveletTree, QwtView,
    RankUnsigned, SelectUnsigned,
};

fn input(symbols: &[u32]) -> Vec<u8> {
    symbols.iter().flat_map(|s| s.to_le_bytes()).collect()
}

fn parity<const B: usize>(huffman: bool, symbols: Vec<u32>, capacity: usize) {
    let root = tempfile::tempdir().unwrap();
    let scratch = tempfile::tempdir().unwrap();
    let output = root.path().join("index");
    let options = MappedBuildOptions {
        scratch_dir: scratch.path(),
        io_buffer_bytes: capacity,
        max_scratch_bytes: symbols.len() as u64 * 8,
    };
    let source = input(&symbols);
    let expected = if huffman {
        write_hqwb::<B>(&source[..], &output, options).unwrap();
        HuffQWaveletTree::<u32, OwnedRSQVector<B>>::from(symbols.clone())
            .to_hqwb_bytes()
            .unwrap()
    } else {
        write_qwtb::<B>(&source[..], &output, options).unwrap();
        QWaveletTree::<u32, OwnedRSQVector<B>>::from(symbols.clone())
            .to_qwtb_bytes()
            .unwrap()
    };
    let staged = root.path().join("symbols");
    let staged_output = root.path().join("file-index");
    std::fs::write(&staged, &source).unwrap();
    let options = MappedBuildOptions {
        max_scratch_bytes: symbols.len() as u64 * if huffman { 8 } else { 12 },
        ..options
    };
    let rows = symbols.len() as u64;
    let stats = if huffman {
        write_hqwb_from_file::<B>(&staged, rows, &staged_output, options)
    } else {
        write_qwtb_from_file::<B>(&staged, rows, &staged_output, options)
    }
    .unwrap();
    assert_eq!(scratch.path().read_dir().unwrap().count(), 0);
    let actual = std::fs::read(output).unwrap();
    assert_eq!(std::fs::read(staged_output).unwrap(), actual);
    assert_eq!(std::fs::read(staged).unwrap(), source);
    assert_eq!(stats.output_bytes, actual.len() as u64);
    assert!((rows * 4..=options.max_scratch_bytes).contains(&stats.peak_scratch_bytes));
    assert!(
        actual == expected,
        "encoder parity for B={B}, huffman={huffman}, len={}",
        symbols.len()
    );
    let mut storage = vec![0; actual.len() + 63];
    let offset = storage.as_ptr().align_offset(64);
    let bytes = &mut storage[offset..offset + actual.len()];
    bytes.copy_from_slice(&actual);
    fn ranks(view: &(impl RankUnsigned<Item = u32> + SelectUnsigned), symbols: Vec<u32>) {
        let mut counts = BTreeMap::new();
        for (i, symbol) in symbols.into_iter().enumerate() {
            let count = counts.entry(symbol).or_insert(0);
            assert_eq!(view.rank(symbol, i), Some(*count));
            assert_eq!(view.select(symbol, *count), Some(i));
            *count += 1;
        }
    }
    if huffman {
        let view = HqwtView::<u32, B>::from_bytes(bytes).unwrap();
        assert!(view.iter().eq(symbols.iter().copied()));
        ranks(&view, symbols);
    } else {
        let view = QwtView::<u32, B>::from_bytes(bytes).unwrap();
        assert!(view.iter().eq(symbols.iter().copied()));
        ranks(&view, symbols);
    }
}

#[test]
fn direct_files_match_v1_encoders_and_views() {
    for huffman in [false, true] {
        for n in [0, 1, 255, 256, 257, 511, 512, 513, 2048, 4096, 8192, 8193] {
            let symbols = (0..n)
                .map(|i| if i % 47 == 0 { 10 + i % 13 } else { 0 })
                .collect::<Vec<_>>();
            parity::<256>(huffman, symbols.clone(), 4096);
            parity::<512>(huffman, symbols, 4103);
        }
        parity::<256>(huffman, (0..13).cycle().take(513).collect(), 0);
        parity::<512>(huffman, vec![19; 8193], 4096);
    }
    parity::<256>(false, vec![u32::MAX, 0, 1, u32::MAX], 4096);
    parity::<512>(true, (65_519..=65_534).cycle().take(8192).collect(), 4096);
}

#[test]
fn quota_limits_spool_and_overlapping_generations() {
    let root = tempfile::tempdir().unwrap();
    let scratch = tempfile::tempdir().unwrap();
    let output = root.path().join("index");
    let options = MappedBuildOptions {
        scratch_dir: scratch.path(),
        io_buffer_bytes: 4096,
        max_scratch_bytes: 0,
    };
    let symbols = input(&[0, 7]);
    for max_scratch_bytes in [7, 8, 15] {
        let err = write_qwtb::<256>(
            &symbols[..],
            &output,
            MappedBuildOptions {
                max_scratch_bytes,
                ..options
            },
        )
        .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::StorageFull);
        assert_eq!(root.path().read_dir().unwrap().count(), 0);
        assert_eq!(scratch.path().read_dir().unwrap().count(), 0);
    }
    write_qwtb::<256>(
        &symbols[..],
        &output,
        MappedBuildOptions {
            max_scratch_bytes: 16,
            ..options
        },
    )
    .unwrap();
    assert_eq!(scratch.path().read_dir().unwrap().count(), 0);

    // Only the two symbols with longer codes survive the first Huffman partition.
    let huffman = input(&[0, 1, 2, 3, 4]);
    let huff_output = root.path().join("huff-partition");
    for max_scratch_bytes in [27, 28] {
        let result = write_hqwb::<512>(
            &huffman[..],
            &huff_output,
            MappedBuildOptions {
                max_scratch_bytes,
                ..options
            },
        );
        if max_scratch_bytes == 27 {
            assert_eq!(result.unwrap_err().kind(), io::ErrorKind::StorageFull);
            assert_eq!(root.path().read_dir().unwrap().count(), 1);
        } else {
            result.unwrap();
        }
        assert_eq!(scratch.path().read_dir().unwrap().count(), 0);
    }

    // A singleton Huffman alphabet uses one level, so no second generation is needed.
    let single = input(&[7, 7]);
    write_hqwb::<512>(
        &single[..],
        root.path().join("huff"),
        MappedBuildOptions {
            max_scratch_bytes: 8,
            ..options
        },
    )
    .unwrap();
}

#[test]
fn io_and_format_errors_do_not_publish_or_overwrite() {
    let dir = tempfile::tempdir().unwrap();
    let output = dir.path().join("index");
    let options = MappedBuildOptions {
        scratch_dir: dir.path(),
        io_buffer_bytes: 64,
        max_scratch_bytes: 64,
    };
    let input_error = io::repeat(0).take(4).chain(FailingReader);
    assert_eq!(
        write_qwtb::<256>(input_error, &output, options)
            .unwrap_err()
            .kind(),
        io::ErrorKind::BrokenPipe
    );
    assert_eq!(
        write_qwtb::<256>(&[1, 2, 3][..], &output, options)
            .unwrap_err()
            .kind(),
        io::ErrorKind::UnexpectedEof
    );
    assert_eq!(
        write_hqwb::<512>(&65535u32.to_le_bytes()[..], &output, options)
            .unwrap_err()
            .kind(),
        io::ErrorKind::InvalidData
    );
    assert_eq!(
        write_qwtb::<128>(&[][..], &output, options)
            .unwrap_err()
            .kind(),
        io::ErrorKind::InvalidInput
    );
    assert_eq!(
        write_qwtb::<256>(&[][..], output.join("missing"), options)
            .unwrap_err()
            .kind(),
        io::ErrorKind::NotFound
    );
    assert_eq!(
        write_qwtb::<256>(
            &[][..],
            &output,
            MappedBuildOptions {
                scratch_dir: &output,
                ..options
            }
        )
        .unwrap_err()
        .kind(),
        io::ErrorKind::NotFound
    );
    assert_eq!(dir.path().read_dir().unwrap().count(), 0);

    std::fs::write(&output, b"keep").unwrap();
    let mut stream = io::Cursor::new([0; 4]);
    assert_eq!(
        write_qwtb::<256>(&mut stream, &output, options)
            .unwrap_err()
            .kind(),
        io::ErrorKind::AlreadyExists
    );
    assert_eq!(stream.position(), 0);
    assert_eq!(std::fs::read(output).unwrap(), b"keep");
    assert_eq!(dir.path().read_dir().unwrap().count(), 1);
}

#[test]
fn output_created_after_preflight_is_not_overwritten() {
    let root = tempfile::tempdir().unwrap();
    let output = root.path().join("index");
    let options = MappedBuildOptions {
        scratch_dir: root.path(),
        io_buffer_bytes: 4096,
        max_scratch_bytes: 64,
    };
    struct PublishOnRead<'a>(&'a Path);
    impl Read for PublishOnRead<'_> {
        fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
            std::fs::write(self.0, b"keep")?;
            Ok(0)
        }
    }
    let err = write_qwtb::<256>(PublishOnRead(&output), &output, options).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::AlreadyExists);
    assert_eq!(std::fs::read(output).unwrap(), b"keep");
    assert_eq!(root.path().read_dir().unwrap().count(), 1);
}

#[test]
fn staged_source_counts_once_and_remains_live_across_partitions() {
    let root = tempfile::tempdir().unwrap();
    let scratch = tempfile::tempdir().unwrap();
    let source = root.path().join("source");
    let output = root.path().join("index");
    let options = |max_scratch_bytes| MappedBuildOptions {
        scratch_dir: scratch.path(),
        io_buffer_bytes: 4096,
        max_scratch_bytes,
    };

    // Five equally frequent symbols produce two levels, with two symbols
    // continuing. The source is 20,000 bytes and the partition adds 2,000
    // one-byte records.
    let symbols: Vec<_> = (0..5).cycle().take(5000).collect();
    let bytes = input(&symbols);
    std::fs::write(&source, &bytes).unwrap();
    for cap in [19_999, 21_999] {
        let err = write_hqwb_from_file::<512>(&source, 5000, &output, options(cap)).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::StorageFull);
        assert_eq!(std::fs::read(&source).unwrap(), bytes);
        assert_eq!(root.path().read_dir().unwrap().count(), 1);
        assert_eq!(scratch.path().read_dir().unwrap().count(), 0);
    }
    let stats = write_hqwb_from_file::<512>(&source, 5000, &output, options(22_000)).unwrap();
    assert_eq!(stats.peak_scratch_bytes, 22_000);
    let expected = HuffQWaveletTree::<u32, OwnedRSQVector<512>>::from(symbols)
        .to_hqwb_bytes()
        .unwrap();
    assert_eq!(stats.output_bytes, expected.len() as u64);
    assert_eq!(std::fs::read(&output).unwrap(), expected);
    assert_eq!(std::fs::read(&source).unwrap(), bytes);

    // Three plain levels: source, current partition and next partition overlap.
    let bytes = input(&[0, 16]);
    std::fs::write(&source, &bytes).unwrap();
    let plain = root.path().join("plain");
    let err = write_qwtb_from_file::<256>(&source, 2, &plain, options(11)).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::StorageFull);
    assert_eq!(root.path().read_dir().unwrap().count(), 2);
    assert_eq!(scratch.path().read_dir().unwrap().count(), 0);
    let stats = write_qwtb_from_file::<256>(&source, 2, &plain, options(12)).unwrap();
    assert_eq!(stats.peak_scratch_bytes, 12);
    assert_eq!(std::fs::read(&source).unwrap(), bytes);
    assert_eq!(scratch.path().read_dir().unwrap().count(), 0);
}

#[test]
fn staged_partitions_charge_their_record_width() {
    let root = tempfile::tempdir().unwrap();
    let scratch = tempfile::tempdir().unwrap();
    let source = root.path().join("source");
    let output = root.path().join("index");
    let rows = 513;
    for (max, bytes_per_row) in [(255, 6), (256, 8), (65_536, 10), (16_777_216, 12)] {
        let symbols: Vec<_> = [max, 1].into_iter().cycle().take(rows as usize).collect();
        let bytes = input(&symbols);
        std::fs::write(&source, &bytes).unwrap();
        let options = |max_scratch_bytes| MappedBuildOptions {
            scratch_dir: scratch.path(),
            io_buffer_bytes: 55, // Five bytes per buffer, splitting multibyte records.
            max_scratch_bytes,
        };
        let cap = rows * bytes_per_row;
        let err =
            write_qwtb_from_file::<256>(&source, rows, &output, options(cap - 1)).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::StorageFull);
        assert_eq!(root.path().read_dir().unwrap().count(), 1);
        assert_eq!(scratch.path().read_dir().unwrap().count(), 0);
        let stats = write_qwtb_from_file::<256>(&source, rows, &output, options(cap)).unwrap();
        assert_eq!(stats.peak_scratch_bytes, cap);
        let expected = QWaveletTree::<u32, OwnedRSQVector<256>>::from(symbols)
            .to_qwtb_bytes()
            .unwrap();
        assert_eq!(std::fs::read(&output).unwrap(), expected);
        assert_eq!(std::fs::read(&source).unwrap(), bytes);
        assert_eq!(scratch.path().read_dir().unwrap().count(), 0);
        std::fs::remove_file(&output).unwrap();
    }
}

#[test]
fn staged_source_rejects_wrong_length_and_preserves_existing_output() {
    let root = tempfile::tempdir().unwrap();
    let source = root.path().join("source");
    let output = root.path().join("index");
    let options = MappedBuildOptions {
        scratch_dir: root.path(),
        io_buffer_bytes: 4096,
        max_scratch_bytes: 64,
    };
    let bytes = input(&[0, 7]);
    std::fs::write(&source, &bytes).unwrap();
    for rows in [1, 3, u64::MAX] {
        let err = write_qwtb_from_file::<256>(&source, rows, &output, options).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }
    std::fs::write(&output, b"keep").unwrap();
    for destination in [&source, &output] {
        let err = write_qwtb_from_file::<256>(&source, 2, destination, options).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::AlreadyExists);
    }
    assert_eq!(std::fs::read(&source).unwrap(), bytes);
    let partial = &bytes[..7];
    std::fs::write(&source, partial).unwrap();
    let err =
        write_hqwb_from_file::<512>(&source, 2, root.path().join("new"), options).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    assert_eq!(std::fs::read(&source).unwrap(), partial);
    assert_eq!(std::fs::read(&output).unwrap(), b"keep");
    assert_eq!(root.path().read_dir().unwrap().count(), 2);
}

#[cfg(target_pointer_width = "64")]
#[test]
fn alphabet_bounded_hqwb_matches_owned_and_rejects_bad_bounds() {
    let root = tempfile::tempdir().unwrap();
    let scratch = tempfile::tempdir().unwrap();
    let source = root.path().join("source");
    let output = root.path().join("index");
    let options = MappedBuildOptions {
        scratch_dir: scratch.path(),
        io_buffer_bytes: 4096,
        max_scratch_bytes: 8 * u16::MAX as u64,
    };
    for (symbols, bound) in [
        (vec![], 0),
        (vec![8, 1, 5, 1, 4, 0, 8, 0, 9], 10),
        ((0..65_535).rev().collect(), 65_535),
    ] {
        let bytes = input(&symbols);
        std::fs::write(&source, &bytes).unwrap();
        let build = |bound| {
            write_hqwb_from_file_with_alphabet::<512>(
                &source,
                symbols.len() as u64,
                &output,
                options,
                bound,
            )
        };
        assert_eq!(
            build(65_536).unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
        if bound != 0 {
            for bad in [0, bound - 1] {
                assert_eq!(build(bad).unwrap_err().kind(), io::ErrorKind::InvalidData);
                assert_eq!(std::fs::read(&source).unwrap(), bytes);
                assert_eq!(root.path().read_dir().unwrap().count(), 1);
                assert_eq!(scratch.path().read_dir().unwrap().count(), 0);
            }
        }
        let stats = build(bound).unwrap();
        let expected = HuffQWaveletTree::<u32, OwnedRSQVector<512>>::from(symbols)
            .to_hqwb_bytes()
            .unwrap();
        assert_eq!(std::fs::read(&output).unwrap(), expected);
        assert_eq!(stats.output_bytes, expected.len() as u64);
        assert_eq!(std::fs::read(&source).unwrap(), bytes);
        assert_eq!(scratch.path().read_dir().unwrap().count(), 0);
        std::fs::remove_file(&output).unwrap();
    }
}

#[cfg(target_pointer_width = "64")]
#[test]
fn staged_hqwb_fits_small_budget_and_cleans_up_at_scratch_limit() {
    let root = tempfile::tempdir().unwrap();
    let scratch = tempfile::tempdir().unwrap();
    let source = root.path().join("source");
    let output = root.path().join("index");
    let alphabet = 64;
    // Equal weights over 4^3 symbols keep every row through two partitions.
    let symbols: Vec<_> = (0..alphabet as u32).cycle().take(8192).collect();
    let rows = symbols.len() as u64;
    let bytes = input(&symbols);
    std::fs::write(&source, &bytes).unwrap();
    let workspace = hqwb_workspace_bytes(alphabet).unwrap();
    let io_buffer_bytes = (1024usize * 1024).checked_sub(workspace).unwrap();
    assert!(io_buffer_bytes > 0);
    let build = |max_scratch_bytes| {
        write_hqwb_from_file_with_alphabet::<256>(
            &source,
            rows,
            &output,
            MappedBuildOptions {
                scratch_dir: scratch.path(),
                io_buffer_bytes,
                max_scratch_bytes,
            },
            alphabet,
        )
    };
    let cap = 6 * rows;
    assert_eq!(
        build(cap - 1).unwrap_err().kind(),
        io::ErrorKind::StorageFull
    );
    assert_eq!(root.path().read_dir().unwrap().count(), 1);
    assert_eq!(scratch.path().read_dir().unwrap().count(), 0);
    assert_eq!(std::fs::read(&source).unwrap(), bytes);

    let stats = build(cap).unwrap();
    assert_eq!(stats.peak_scratch_bytes, cap);
    let expected = HuffQWaveletTree::<u32, OwnedRSQVector<256>>::from(symbols)
        .to_hqwb_bytes()
        .unwrap();
    assert_eq!(std::fs::read(&output).unwrap(), expected);
    assert_eq!(std::fs::read(&source).unwrap(), bytes);
    assert_eq!(scratch.path().read_dir().unwrap().count(), 0);
}

struct FailingReader;

impl Read for FailingReader {
    fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
        Err(io::ErrorKind::BrokenPipe.into())
    }
}

#[test]
fn hqwb_mixed_ties_match_owned_and_read_legacy() {
    let symbols: Vec<u32> = (0..21)
        .flat_map(|s| std::iter::repeat_n(s, (1 + ((s * 113) ^ (s >> 3)) % 17) as usize))
        .collect();
    // Generated by write_hqwb::<256> at 560e9785006b08bab87888af6d6ef72ed40eeb06.
    let legacy = include_bytes!("old-mixed-ties.hqwb");
    let mut aligned = vec![0; legacy.len() + 63];
    let offset = aligned.as_ptr().align_offset(64);
    let aligned = &mut aligned[offset..offset + legacy.len()];
    aligned.copy_from_slice(legacy);
    let view = HqwtView::<u32, 256>::from_bytes(aligned).unwrap();
    assert!(view.iter().eq(symbols.iter().copied()));
    let mut counts = [0; 21];
    for (i, &symbol) in symbols.iter().enumerate() {
        let count = &mut counts[symbol as usize];
        assert_eq!(view.rank(symbol, i), Some(*count));
        assert_eq!(view.select(symbol, *count), Some(i));
        *count += 1;
    }

    let owned = HuffQWaveletTree::<u32, OwnedRSQVector<256>>::from(symbols.clone());
    assert_ne!(owned.to_hqwb_bytes().unwrap().as_slice(), legacy);
    parity::<256>(true, symbols.clone(), 4096);
    parity::<512>(true, symbols.clone(), 4096);

    fn quota<const B: usize>(symbols: &[u32]) {
        let root = tempfile::tempdir().unwrap();
        let scratch = tempfile::tempdir().unwrap();
        let source = root.path().join("source");
        let output = root.path().join("index");
        let bytes = input(symbols);
        std::fs::write(&source, &bytes).unwrap();
        let options = |max_scratch_bytes| MappedBuildOptions {
            scratch_dir: scratch.path(),
            io_buffer_bytes: 4096,
            max_scratch_bytes,
        };
        let rows = symbols.len() as u64;
        let cap = 890;
        let err = write_hqwb_from_file::<B>(&source, rows, &output, options(cap - 1)).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::StorageFull);
        assert_eq!(root.path().read_dir().unwrap().count(), 1);
        assert_eq!(scratch.path().read_dir().unwrap().count(), 0);
        assert_eq!(
            write_hqwb_from_file::<B>(&source, rows, &output, options(cap)).unwrap(),
            MappedBuildStats {
                peak_scratch_bytes: cap,
                output_bytes: 1440
            }
        );
        assert_eq!(scratch.path().read_dir().unwrap().count(), 0);
        assert_eq!(std::fs::read(&source).unwrap(), bytes);
    }
    quota::<256>(&symbols);
    quota::<512>(&symbols);
}
