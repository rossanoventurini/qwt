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
    assert_eq!(scratch.path().read_dir().unwrap().count(), 0);
    let actual = std::fs::read(output).unwrap();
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
    parity::<512>(true, vec![65_534, 7, 65_534], 4096);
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
    assert_eq!(
        write_qwtb::<256>(&[0; 4][..], &output, options)
            .unwrap_err()
            .kind(),
        io::ErrorKind::AlreadyExists
    );
    assert_eq!(std::fs::read(output).unwrap(), b"keep");
    assert_eq!(dir.path().read_dir().unwrap().count(), 1);
}

struct FailingReader;

impl Read for FailingReader {
    fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
        Err(io::ErrorKind::BrokenPipe.into())
    }
}
