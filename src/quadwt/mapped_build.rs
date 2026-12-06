//! Bounded-memory external construction of v1 mapped indexes.

use std::{
    collections::BTreeMap,
    fs::File,
    io::{self, BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    path::Path,
};

use tempfile::{tempfile_in, NamedTempFile};

use super::{
    huffqwt::{
        hqwb::{huff_header, HUFF_LEVEL},
        huffman_tables,
    },
    qwtb::{level_layout, plain_header, write_word, QwtbError, HEADER, LEVEL},
};
use crate::{
    qvector::{
        rs_qvector::{
            rank_payloads, sample_count, RankPayload, BLOCKS_IN_SUPERBLOCK, MAX_LEVEL_LEN,
        },
        DataLine,
    },
    utils::msb,
};

/// Resource limits for direct QWTB and HQWB construction.
#[derive(Clone, Copy, Debug)]
pub struct MappedBuildOptions<'a> {
    /// Existing directory for private scratch files, removed on success or error.
    pub scratch_dir: &'a Path,
    /// Maximum combined capacity of the builder's I/O buffers, in bytes.
    /// Excludes caller buffers, fixed-size records, format metadata, and HQWB alphabet state.
    pub io_buffer_bytes: usize,
    /// Maximum live logical bytes in scratch files, including pending buffered writes.
    /// Counts the initial spool and both partition generations while they overlap.
    /// Stream builders exclude the caller's input stream; file-backed builders
    /// include the source file once for the duration of the build. Neither counts
    /// the destination-side temporary or final index.
    pub max_scratch_bytes: u64,
}

/// Build a plain QWTB v1 file from a stream of little-endian `u32` symbols.
///
/// `B` must be 256 or 512. No owned tree or complete encoded buffer is built.
/// An occupied destination is rejected before reading the input. The file is
/// synced and installed without overwriting an existing destination.
/// The destination directory must have space for the index independently of the
/// scratch quota. The parent directory is not synced for crash durability.
///
/// # Errors
/// Propagates I/O errors (including `AlreadyExists`); a short final symbol is
/// `UnexpectedEof`, and exhausting the scratch quota is `StorageFull`. Invalid
/// dimensions are `InvalidData`; unsupported block sizes are `InvalidInput`.
/// On failure the destination is not replaced and temporary files are dropped.
pub fn write_qwtb<const B: usize>(
    input: impl Read,
    output: impl AsRef<Path>,
    options: MappedBuildOptions<'_>,
) -> io::Result<()> {
    build::<B, _>(Source::Stream(input), output.as_ref(), options, false, None).map(|_| ())
}

/// Build a Huffman HQWB v1 file from a stream of little-endian `u32` symbols.
///
/// Same I/O, quota and installation behavior as [`write_qwtb`]. In addition to
/// fixed-size state and I/O buffers, HQWB uses alphabet-bounded workspace.
/// The largest supported symbol is 65,534; larger symbols and codes longer than
/// 32 bits are rejected with `InvalidData`.
///
/// On 64-bit targets, reserve **16 MiB** beyond `io_buffer_bytes` for the
/// current builder's non-I/O workspace. This covers the full supported symbol
/// domain (no caller-side symbol validation needed). It is an allocation-capacity
/// bound for the builder's data structures, not an RSS or allocator limit. It
/// excludes caller-owned values, path storage, allocator overhead and OS caches.
/// For Rust 1.98 and `minimum_redundancy` 0.3.4, budget less than 4 MiB
/// for the frequency tree, 7 MiB for sorting/coding (including frequency pairs,
/// split arrays, code lengths, and assignment work arrays), and 5 MiB for the
/// code tables, encoded header, and fixed-size state. These conservative
/// capacity allowances include temporary vector growth; they are not measured
/// peaks or a guarantee for other collection/dependency implementations.
pub fn write_hqwb<const B: usize>(
    input: impl Read,
    output: impl AsRef<Path>,
    options: MappedBuildOptions<'_>,
) -> io::Result<()> {
    build::<B, _>(Source::Stream(input), output.as_ref(), options, true, None).map(|_| ())
}

/// Logical storage measured during a successful file-backed build.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MappedBuildStats {
    /// Largest total of source and live scratch bytes, including pending writes.
    pub peak_scratch_bytes: u64,
    /// Length of the installed index, including headers and alignment padding.
    pub output_bytes: u64,
}

/// Build QWTB from an existing little-endian `u32` file without spooling it.
///
/// The source must be a regular file containing exactly `expected_rows` symbols
/// and must remain unchanged throughout the build. The builder opens it read-only
/// and counts its logical length once, even after it stops reading the file.
/// Private partitions store symbols in the fewest whole bytes that fit the
/// largest symbol in the source. A length mismatch is `InvalidData`.
/// Otherwise uses the limits and installation rules of [`write_qwtb`].
pub fn write_qwtb_from_file<const B: usize>(
    source: impl AsRef<Path>,
    expected_rows: u64,
    output: impl AsRef<Path>,
    options: MappedBuildOptions<'_>,
) -> io::Result<MappedBuildStats> {
    build::<B, io::Empty>(
        Source::File(source.as_ref(), expected_rows),
        output.as_ref(),
        options,
        false,
        None,
    )
}

/// Build HQWB without spooling the source. See [`write_qwtb_from_file`] for
/// source validation and limits, and [`write_hqwb`] for Huffman workspace bounds.
pub fn write_hqwb_from_file<const B: usize>(
    source: impl AsRef<Path>,
    expected_rows: u64,
    output: impl AsRef<Path>,
    options: MappedBuildOptions<'_>,
) -> io::Result<MappedBuildStats> {
    build::<B, io::Empty>(
        Source::File(source.as_ref(), expected_rows),
        output.as_ref(),
        options,
        true,
        None,
    )
}

/// Returns an HQWB non-I/O workspace allowance for symbol IDs below `alphabet_bound`.
///
/// This allocation-capacity bound applies to [`write_hqwb_from_file_with_alphabet`]
/// on 64-bit targets with Rust 1.98 and `minimum_redundancy` 0.3.4. It excludes
/// I/O buffers, caller state, paths, allocator overhead, and OS caches; it is not
/// an RSS or thread-stack limit. Returns `None` on other pointer widths or for
/// bounds above 65,535.
/// A bound of zero admits only empty input.
///
/// The allowance is 8 KiB of fixed state plus 128 bytes per possible symbol.
/// Counting uses an 8-byte frequency and up to a 16-byte pair per symbol. The
/// subsequent phases release frequencies before coding. Allow up to 96 bytes
/// per symbol for the working pairs, split vectors, the dependency's internal
/// node counts, code lengths and assignment arrays, including vector growth.
/// Emitting the header uses 8 bytes per symbol for encode codes, up to 24 for
/// decode buckets including growth, and 20 for the encoded tables. The fixed
/// allowance includes directory bytes, minimum bucket capacities and writer state.
pub fn hqwb_workspace_bytes(alphabet_bound: usize) -> Option<usize> {
    (cfg!(target_pointer_width = "64") && alphabet_bound <= u16::MAX as usize)
        .then(|| 8 * 1024 + 128 * alphabet_bound)
}

/// Build HQWB from a staged file with a caller-declared exclusive symbol ID bound.
///
/// Reserve [`hqwb_workspace_bytes`] separately from the I/O buffer allowance.
/// The writer rejects an unsupported bound with `InvalidInput` and a source
/// symbol at or above the bound with `InvalidData` before using it as a frequency
/// index. IDs need not be contiguous. See [`write_hqwb_from_file`] for other rules.
pub fn write_hqwb_from_file_with_alphabet<const B: usize>(
    source: impl AsRef<Path>,
    expected_rows: u64,
    output: impl AsRef<Path>,
    options: MappedBuildOptions<'_>,
    alphabet_bound: usize,
) -> io::Result<MappedBuildStats> {
    if hqwb_workspace_bytes(alphabet_bound).is_none() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "unsupported HQWB alphabet bound",
        ));
    }
    build::<B, io::Empty>(
        Source::File(source.as_ref(), expected_rows),
        output.as_ref(),
        options,
        true,
        Some(alphabet_bound),
    )
}

enum Source<'a, R> {
    Stream(R),
    File(&'a Path, u64),
}

fn format_error(error: QwtbError) -> io::Error {
    let kind = match error {
        QwtbError::Unsupported => io::ErrorKind::InvalidInput,
        _ => io::ErrorKind::InvalidData,
    };
    io::Error::new(kind, error)
}

fn read_symbol(input: &mut (impl Read + ?Sized), width: usize) -> io::Result<Option<u32>> {
    let mut bytes = [0; 4];
    loop {
        match input.read(&mut bytes[..1]) {
            Ok(0) => return Ok(None),
            Ok(_) => break,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    input.read_exact(&mut bytes[1..width])?;
    Ok(Some(u32::from_le_bytes(bytes)))
}

fn push_symbol(file: &mut impl Write, bytes: &[u8], live: &mut u64, cap: u64) -> io::Result<()> {
    let end = live
        .checked_add(bytes.len() as u64)
        .ok_or_else(scratch_full)?;
    if end > cap {
        return Err(scratch_full());
    }
    *live = end;
    file.write_all(bytes)
}

fn scratch_full() -> io::Error {
    io::Error::new(
        io::ErrorKind::StorageFull,
        "QWTB/HQWB scratch byte limit exceeded",
    )
}

fn row_mismatch() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "source length does not match expected row count",
    )
}

fn finish(writer: BufWriter<File>) -> io::Result<File> {
    writer.into_inner().map_err(|e| e.into_error())
}

struct ScratchSymbols<'a> {
    files: std::slice::IterMut<'a, File>,
    reader: Option<BufReader<&'a mut File>>,
    capacity: usize,
    width: usize,
}

impl<'a> ScratchSymbols<'a> {
    fn new(files: &'a mut [File], capacity: usize, width: usize) -> Self {
        Self {
            files: files.iter_mut(),
            reader: None,
            capacity,
            width,
        }
    }

    fn next_symbol(&mut self) -> io::Result<Option<u32>> {
        loop {
            if let Some(reader) = &mut self.reader {
                if let Some(record) = reader.buffer().get(..self.width) {
                    let mut bytes = [0; 4];
                    bytes[..self.width].copy_from_slice(record);
                    reader.consume(self.width);
                    return Ok(Some(u32::from_le_bytes(bytes)));
                }
                if let Some(symbol) = read_symbol(reader, self.width)? {
                    return Ok(Some(symbol));
                }
            }
            self.reader = None;
            self.reader = match self.files.next() {
                Some(file) => {
                    file.rewind()?;
                    Some(BufReader::with_capacity(self.capacity, file))
                }
                None => return Ok(None),
            };
        }
    }
}

fn build<const B: usize, R: Read>(
    source: Source<'_, R>,
    output: &Path,
    options: MappedBuildOptions<'_>,
    huffman: bool,
    alphabet_bound: Option<usize>,
) -> io::Result<MappedBuildStats> {
    if !matches!(B, 256 | 512) {
        return Err(format_error(QwtbError::Unsupported));
    }
    match output.symlink_metadata() {
        Ok(_) => return Err(io::ErrorKind::AlreadyExists.into()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(e),
    }
    // At most one reader, four partition writers, and six payload writers coexist.
    let capacity = (options.io_buffer_bytes / 11).min(64 * 1024);
    let mut sigma = 0;
    let mut n = 0;
    let mut freqs = BTreeMap::new();
    let mut dense_freqs = Vec::new();
    let mut scan = |input: &mut dyn Read,
                    visit: &mut dyn FnMut(usize, u32) -> io::Result<()>|
     -> io::Result<()> {
        while let Some(symbol) = read_symbol(input, 4)? {
            n += 1;
            sigma = sigma.max(symbol);
            if n >= MAX_LEVEL_LEN || (huffman && symbol >= u16::MAX.into()) {
                return Err(format_error(QwtbError::Invalid));
            }
            visit(n, symbol)?;
            if let Some(bound) = alphabet_bound {
                if symbol as usize >= bound {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "symbol exceeds HQWB alphabet bound",
                    ));
                }
                if dense_freqs.is_empty() {
                    dense_freqs = vec![0usize; bound];
                }
                dense_freqs[symbol as usize] += 1;
            } else if huffman {
                *freqs.entry(symbol as usize).or_insert(0) += 1;
            }
        }
        Ok(())
    };
    let staged = matches!(&source, Source::File(..));
    let (first_file, source_bytes, mut peak) = match source {
        Source::Stream(input) => {
            let mut input = BufReader::with_capacity(capacity, input);
            let mut spool = BufWriter::with_capacity(capacity, tempfile_in(options.scratch_dir)?);
            let mut live = 0;
            scan(&mut input, &mut |_, symbol| {
                push_symbol(
                    &mut spool,
                    &symbol.to_le_bytes(),
                    &mut live,
                    options.max_scratch_bytes,
                )
            })?;
            (finish(spool)?, 0, live)
        }
        Source::File(path, expected_rows) => {
            if expected_rows >= MAX_LEVEL_LEN as u64 {
                return Err(format_error(QwtbError::Invalid));
            }
            let bytes = expected_rows * 4;
            // Reject special files before opening (e.g. a FIFO may block on open).
            if !path.metadata()?.is_file() {
                return Err(row_mismatch());
            }
            let mut file = File::open(path)?;
            let metadata = file.metadata()?;
            if !metadata.is_file() || metadata.len() != bytes {
                return Err(row_mismatch());
            }
            if bytes > options.max_scratch_bytes {
                return Err(scratch_full());
            }
            scan(
                &mut BufReader::with_capacity(capacity, &mut file),
                &mut |rows, _| {
                    if rows as u64 > expected_rows {
                        Err(row_mismatch())
                    } else {
                        Ok(())
                    }
                },
            )?;
            if n as u64 != expected_rows {
                return Err(row_mismatch());
            }
            (file, bytes, bytes)
        }
    };
    // The public source stays u32; only private staged partitions use narrower records.
    let partition_width = if staged {
        (u32::BITS - sigma.leading_zeros()).div_ceil(8).max(1) as usize
    } else {
        4
    };
    let mut files = vec![first_file];
    let mut current_rows = n;

    let (levels, header, stride, codes) = if huffman {
        let pairs = if alphabet_bound.is_some() {
            let mut pairs =
                Vec::with_capacity(dense_freqs.iter().filter(|&&count| count != 0).count());
            pairs.extend(
                dense_freqs
                    .into_iter()
                    .enumerate()
                    .filter(|&(_, count)| count != 0),
            );
            pairs
        } else {
            freqs.into_iter().collect()
        };
        let (codes, decode) = huffman_tables(sigma as usize, pairs)
            .ok_or_else(|| format_error(QwtbError::Invalid))?;
        let levels = decode.len().saturating_sub(1) / 2;
        (
            levels,
            huff_header::<u32, B>(n, levels, &codes, &decode, &[]),
            HUFF_LEVEL,
            codes,
        )
    } else {
        let levels = if n == 0 {
            0
        } else {
            (msb(sigma) + 1).div_ceil(2) as usize
        };
        (
            levels,
            plain_header::<u32, B>(n, u64::from(sigma), levels),
            LEVEL,
            Vec::new(),
        )
    };
    let mut header = header.map_err(format_error)?;
    let dir = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let staging = tempfile::tempdir_in(dir)?;
    let mut temporary = NamedTempFile::new_in(staging.path())?;
    let mut end = header.len();
    for depth in 0..levels {
        let classify = |symbol: u32| -> io::Result<(usize, bool)> {
            if huffman {
                let bits = 2 * (depth as u32 + 1);
                let code = codes
                    .get(symbol as usize)
                    .filter(|code| code.len >= bits)
                    .ok_or_else(|| format_error(QwtbError::Invalid))?;
                let remaining = code.len - bits;
                Ok((((code.content >> remaining) & 3) as usize, remaining != 0))
            } else if symbol <= sigma {
                Ok((
                    ((symbol >> (2 * (levels - depth - 1))) & 3) as usize,
                    depth + 1 < levels,
                ))
            } else {
                Err(format_error(QwtbError::Invalid))
            }
        };
        let current_width = if depth == 0 { 4 } else { partition_width };
        let mut counts = [0usize; 4];
        let mut reader = ScratchSymbols::new(&mut files, capacity, current_width);
        for _ in 0..current_rows {
            let symbol = reader.next_symbol()?.ok_or_else(row_mismatch)?;
            counts[classify(symbol)?.0] += 1;
        }
        if reader.next_symbol()?.is_some() {
            return Err(row_mismatch());
        }
        let mut offsets = [0; 5];
        for (i, count) in counts.into_iter().enumerate() {
            offsets[i + 1] = offsets[i] + count;
        }
        let len = offsets[4];
        let rank_and_data_counts = [
            len.div_ceil(256),
            len / (B * BLOCKS_IN_SUPERBLOCK) + 1,
            sample_count(counts[0]),
            sample_count(counts[1]),
            sample_count(counts[2]),
            sample_count(counts[3]),
        ];
        let at = HEADER + stride * depth;
        if huffman {
            write_word(&mut header, at + LEVEL, len);
        }
        let (regions, next_end) = level_layout(
            &mut header[at..at + LEVEL],
            end,
            len,
            offsets,
            rank_and_data_counts,
        )
        .map_err(format_error)?;
        end = next_end;

        let mut payload = regions
            .map(|offset| {
                let mut file = temporary.reopen()?;
                file.seek(SeekFrom::Start(offset as u64))?;
                Ok::<_, io::Error>(BufWriter::with_capacity(capacity, file))
            })
            .into_iter()
            .collect::<io::Result<Vec<_>>>()?;
        let mut next = Vec::new();
        if depth + 1 < levels {
            for _ in 0..4 {
                next.push(BufWriter::with_capacity(
                    capacity,
                    tempfile_in(options.scratch_dir)?,
                ));
            }
        }
        // The first generation is the source itself for a file-backed build.
        let current_bytes = if depth == 0 {
            len as u64 * 4
        } else {
            source_bytes + len as u64 * current_width as u64
        };
        let mut live = current_bytes;
        let mut line = DataLine::default();
        let mut reader = ScratchSymbols::new(&mut files, capacity, current_width);
        let (data, rank) = payload.split_at_mut(1);
        rank_payloads::<B, io::Error>(
            len,
            |i| {
                let symbol = reader.next_symbol()?.ok_or(io::ErrorKind::UnexpectedEof)?;
                let (digit, keep) = classify(symbol)?;
                counts[digit] = counts[digit].checked_sub(1).ok_or_else(row_mismatch)?;
                if keep {
                    push_symbol(
                        &mut next[digit],
                        &symbol.to_le_bytes()[..partition_width],
                        &mut live,
                        options.max_scratch_bytes,
                    )?;
                }
                line.set_symbol(digit as u8, i as u8);
                if i as u8 == u8::MAX || i + 1 == len {
                    for word in line.words() {
                        data[0].write_all(&word.to_le_bytes())?;
                    }
                    line = DataLine::default();
                }
                Ok(digit)
            },
            |item| match item {
                RankPayload::Superblock(block) => {
                    for word in block.words() {
                        rank[0].write_all(&word.to_le_bytes())?;
                    }
                    Ok(())
                }
                RankPayload::Sample(digit, id) => rank[digit + 1].write_all(&id.to_le_bytes()),
            },
        )?;
        if reader.next_symbol()?.is_some() {
            return Err(row_mismatch());
        }
        peak = peak.max(live);
        current_rows = ((live - current_bytes) / partition_width as u64) as usize;
        for writer in &mut payload {
            writer.flush()?;
        }
        files = next.into_iter().map(finish).collect::<io::Result<_>>()?;
    }
    temporary.write_all(&header)?;
    let output_bytes = temporary.as_file().metadata()?.len();
    temporary.as_file().sync_all()?;
    temporary.persist_noclobber(output).map_err(|e| e.error)?;
    Ok(MappedBuildStats {
        peak_scratch_bytes: peak,
        output_bytes,
    })
}

#[cfg(all(test, target_endian = "little"))]
mod tests;
