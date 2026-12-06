# QWT: Rust Quad Wavelet Tree
<p align="center">
<a href="https://crates.io/crates/qwt"><img src="https://badgen.infra.medigy.com/crates/v/qwt" /></a>
<a href="https://crates.io/crates/qwt"><img src="https://badgen.infra.medigy.com/crates/d/qwt" /></a>
<a href="LICENSE"><img src="https://badgen.net/static/license/MIT/blue" /></a>
</p>

The [wavelet tree](https://en.wikipedia.org/wiki/Wavelet_Tree) [[1](#bib)] is a compact data structure that for a sequence $S$ of length $n$ over an alphabet of size $\sigma$ requires only $n\lceil\log \sigma \rceil (1+o(1))$ bits of space and can answer *rank* and *select* queries in $\Theta(\log \sigma)$ time.

A rank query counts the number of occurrences of a symbol up to a given position in the sequence. A select query finds the position in the sequence of a symbol with a given rank. These queries have applications in, e.g., compression, computational geometry, and pattern matching in the form of the backward search---the backbone of many compressed full-text indices.

This repository provides a very fast implementation of wavelet trees in Rust. A companion C++ implementation is available [here](https://github.com/MatteoCeregini/quad-wavelet-tree). More precisely, we implement here a variant called wavelet matrix [[2](#bib)], which gives a more elegant implementation.

The Quad Wavelet Tree (**QWT**) improves query performance by using a 4-ary tree instead of a binary tree as the basis of the wavelet tree. The 4-ary tree layout of a wavelet tree helps to halve the number of cache misses during queries and thus reduces the query latency.

An experimental evaluation shows that the quad wavelet tree improves the latency of access, rank, and select queries by a factor of $\approx$ 2 compared to other implementations of wavelet trees (e.g., the implementation in the widely used C++ Succinct Data Structure Library ([SDSL](https://github.com/simongog/sdsl-lite))). For more details, see [Benchmarks](#bench) and the paper [[4](#bib)].

## <a name="faste">Even faster rank query</a>

As previously highlighted, the Quad Wavelet Tree (QWT) enhances query performance by replacing the conventional binary tree structure in the wavelet tree with a 4-ary tree.

When working with moderately large sequences, the primary factor affecting query performance is the cost of the cache misses, which occur at each level of the wavelet tree. However, by utilizing a 4-ary tree structure, we effectively reduce the tree's height by half. Consequently, this reduction in height leads to a proportional decrease in the number of cache misses, resulting in the ~2x improvement in query time.

The **rank** queries can be further improved using a **small prediction model** designed to anticipate and pre-fetch the cache lines required for rank queries. This could give a further improvement up to a factor of 1.6 for rank query.

## <a name="bench">Benchmarks</a>
We report here a few experiments to compare our implementation with other state-of-the-art implementations.
The experiments use a single thread on a server machine with 8 Intel i9-9900KF cores with base frequencies of 3.60 GHz running Ubuntu 23.04 LTS kernel version 6.2.0-36. The code is compiled with Rust 1.73.0. Each core has a dedicated L1 cache of size 32 KiB, a dedicated L2 cache of size 256 KiB, a shared L3 cache of size 16 MiB, and 64 GiB of RAM.
A more detailed experimental evaluation (on different machines) can be found in [[3, 4](#bib)].

The dataset, named [`Big English`](http://pages.di.unipi.it/rossano/big_english.gz), is the concatenation of all 35,750 English text files from the Gutenberg Project that are encoded in ASCII. Headers related to the project were removed, leaving only the actual text. The prefix of size 4 GiB was used. The text has an alphabet with 168 distinct symbols. Below we report details to download the dataset.


| Implementation                                  | *access* (ns) | *rank* (ns) | *select* (ns) | space (MiB) | Language |
| :-------------------------------------------- | ------------: | ----------: | ------------: | ----------: | :---------- |
| [SDSL 2.1.1](https://github.com/simongog/sdsl-lite) |          1178 |         1223 |          2900 |        6089 | C++ |
| [Pasta](https://github.com/pasta-toolbox)     |           1598 |         1729 |          2860 |       4112 | C++ |
| [Sucds 0.8.1](https://github.com/kampersanda/sucds) |         1078   |      1136    |       3088    |        5376 | Rust |
| [Simple-SDS 0.3.1](https://github.com/jltsiren/simple-sds) |       1000      |      1123     |       2879    |        6383 | Rust |
| WT                                           |     1168      |    1172      |      2874     |     4256   | Rust |
| HWT                                          |       608    |      598    |      1625     |    2457     | Rust |
| Qwt256                                       |      584     |   613       |      1623     |       4616 | C++/Rust |
| Qwt256Pfs                                    |       581    |      434    |     1625      |        4621 | Rust |
| Qwt512                                       |       595    |       660   |       1563    |       4360 | C++/Rust |
| Qwt512Pfs                                    |        596   |      479    |     1559      |        4365 | Rust |
| HQwt256                                      |       335    |     312     |      952     |    2710    | Rust |
| HQwt256Pfs                                   |        334   |      263    |       952    |    2713     | Rust |
| HQwt512                                      |       345    |      347    |      911     |      2559  | Rust |
| HQwt512Pfs                                   |      346     |     275     |     906      |      2562   | Rust |

We note that the results for the rank query depend on how we generate the symbols to rank in the query set. Here for every rank query, we choose a symbol at random by following the distribution of symbols in the text, i.e., more frequent symbols are selected more frequently. All the uncompressed data structures have more or less the same performance in ranking rare symbols. The reason is that the portion of the last layers for those rare symbols will likely fit in the cache.

There are eight instances of our proposed wavelet trees, `Qwt256` and `Qwt512`, which are quad wavelet trees with block sizes of 256 and 512 symbols, respectively. The prefix `H` in all Rust implementations indicates that the wavelet trees are compressed using Huffman compression. The suffix `Pfs` in `Qwt256Pfs` and `Qwt512Pfs` indicates that they utilize additional space to store a predicting model, which can accelerate further 'rank' queries. 
Please refer to our full paper [[4](#bib)] for more details.
`WT` and `HWT` are our own implementation of binary wavelet trees (respectively uncompressed and compressed).   

To run the experiments, we need to compile and run the examples with

```bash
RUSTFLAGS="-C target-cpu=native" cargo run --release --example <example_name>
```

`perf_rs_qvector` is used to measure the performance of QuadVectors, which are the building block of our implementation of Wavelet Trees. You can safely ignore it.

`perf_wavelet_tree` measures the performance of a Quad Wavelet Tree built on a given input text.

We can now download and uncompress the [Big English](http://pages.di.unipi.it/rossano/big_english.gz) in the current directory. Then, we take its prefix of length 4 GiB.

```bash
wget http://pages.di.unipi.it/rossano/big_english.gz
gunzip big_english.gz
head -c 4294967296 big_english > big_english.4GiB
```

Note that `perf_wavelet_tree` requires selecting both the queries to run (`--access`, `--rank`, and/or `--select`) and the data structures to benchmark. Each structure has its own flag (`--qwt256`, `--qwt512`, `--qwt256pfs`, `--qwt512pfs`, `--hqwt256`, `--hqwt512`, `--hqwt256pfs`, `--hqwt512pfs`, `--wt`, and `--hwt`); use `--all-structs` to benchmark all of them. If no structure is selected, the tool exits without running any query.

The following command builds the wavelet trees (QWT 256 and 512 with or without prefetching support) on this input text and runs 10 million random *access*, *rank*, and *select* queries.

```bash
RUSTFLAGS="-C target-cpu=native" cargo run --release --example perf_wavelet_tree -- --input-file big_english.4GiB --access --rank --select --qwt256 --qwt512 --qwt256pfs --qwt512pfs
```

We can use the flag `--test-correctness` to perform extra tests to check the index's correctness. We can also specify the number of queries with `n_queries` (default is 10,000,000 queries).

The code measures the *latency* of the queries by forcing the input of each query to depend on the output of the previous one. This is consistent with the use of the queries in a real setting. For example, the more advanced queries supported by compressed text indexes (e.g., CSA or FM-index) decompose into several dependent queries on the underlying wavelet tree.

To repeat the comparison against other Rust libraries, please check out the branch `benchmark`.
Then, run the benchmark `perf_wt_bench` using the following command:

```bash
RUSTFLAGS="-C target-cpu=native" cargo run --release --example  perf_wt_bench -- --input-file big_english.4GiB --rank --select --access
```

## Examples

Run the following Cargo command in your project directory

```bash
cargo add qwt
```

to add the library.

Once the crate has been added, we can easily build a Quad Wavelet Tree with the following code. 

```rust
use qwt::QWT256;

let data = vec![1u8, 0, 1, 0, 2, 4, 5, 3];

let qwt = QWT256::from(data);

assert_eq!(qwt.len(), 8);
```

We can print the space usage of the wavelet tree with

```rust
use qwt::QWT256;
use mem_dbg::{MemSize, SizeFlags};

let data = vec![1u8, 0, 1, 0, 2, 4, 5, 3];

let qwt = QWT256::from(data);

println!("{}", qwt.mem_size(SizeFlags::default()) );
```

A wavelet tree implements `FromIterator` and, thus, we can use `.collect()`.

```rust
use qwt::QWT256;

let qwt: QWT256<_> = (0..10_u8).into_iter().cycle().take(1000).collect();

assert_eq!(qwt.len(), 1000);
```

The data structure supports three operations:
- `get(i)` accesses the `i`-th symbols of the indexed sequence;
- `rank(c, i)` counts the number of occurrences of symbol `c` up to position `i` excluded;
- `select(c, i)` returns the position of the `(i+1)`-th occurrence of symbol `c`.

Here is an example of the three operations.

```rust
use qwt::{QWT256, AccessUnsigned, RankUnsigned, SelectUnsigned};

let data = vec![1u8, 0, 1, 0, 2, 4, 5, 3];

let qwt = QWT256::from(data);

assert_eq!(qwt.get(2), Some(1));
assert_eq!(qwt.get(3), Some(0));
assert_eq!(qwt.get(8), None);

assert_eq!(qwt.rank(1, 2), Some(1));
assert_eq!(qwt.rank(1, 0), Some(0));
assert_eq!(qwt.rank(3, 8), Some(1));
assert_eq!(qwt.rank(1, 9), None);

assert_eq!(qwt.select(1, 0), Some(0));
assert_eq!(qwt.select(0, 1), Some(3));
assert_eq!(qwt.select(4, 0), Some(5));
assert_eq!(qwt.select(1, 3), None);
```

The data structure also supports an efficient `occs_range` operation:
- `occs_range(range)` returns an iterator over pairs `(symbol, count)` for all symbols occurring in the given range of positions.

This operation efficiently computes the distribution of symbol occurrences within a range by traversing only the tree nodes corresponding to symbols actually present, achieving O(k log σ) time complexity where k is the number of distinct symbols in the range. This feature was contributed by Eric Izoita ([@nytopop](https://github.com/nytopop)).

```rust
use qwt::{QWT256, OccsRangeUnsigned};

let data = vec![1u8, 0, 1, 0, 2, 4, 5, 3];
let qwt = QWT256::from(data);

// Count occurrences of each symbol in the range [2..6)
let occs: Vec<_> = qwt.occs_range(2..6).unwrap().collect();
// Returns: [(0, 1), (1, 1), (2, 1), (4, 1)] - symbols 0,1,2,4 each appear once

// Full sequence distribution
let occs: Vec<_> = qwt.occs_range(..).unwrap().collect();
// Returns: [(0, 2), (1, 2), (2, 1), (3, 1), (4, 1), (5, 1)]

// Out-of-bounds ranges return None
assert!(qwt.occs_range(0..100).is_none());
```

In the following example, we use [`QWT256`] to index a sequence over a larger alphabet.

```rust
use qwt::{QWT256, AccessUnsigned, RankUnsigned, SelectUnsigned};

let data = vec![1u32, 0, 1, 0, 2, 1000000, 5, 3];
let qwt = QWT256::from(data);

assert_eq!(qwt.get(2), Some(1));
assert_eq!(qwt.get(5), Some(1000000));
assert_eq!(qwt.get(8), None);
```

Even faster rank queries are obtained with the use of prefetching data structures with [`QWT256Pfs`] and  [`QWT512Pfs`].
In this case use the methods `rank_prefetch` or `rank_prefetch_unchecked`. Here is an example.

```rust
use qwt::QWT256Pfs;

let data = vec![1u32, 0, 1, 0, 2, 1000000, 5, 3];
let qwt = QWT256Pfs::from(data);

assert_eq!(qwt.rank_prefetch(1, 2), Some(1));
assert_eq!(qwt.rank_prefetch(1, 0), Some(0));
assert_eq!(qwt.rank_prefetch(3, 8), Some(1));
assert_eq!(qwt.rank_prefetch(1, 9), None);
```

For more details, take a look at the [documentation](https://docs.rs/qwt/latest/qwt/).

Serialization and deserialization can be done with the final Bincode 1.x release,
[`bincode` 1.3.3](https://docs.rs/bincode/1.3.3/bincode/) (using
`bincode = "=1.3.3"` in `Cargo.toml`), as follows.

```rust
use std::fs;
use std::path::Path;

use qwt::{QWT256, AccessUnsigned};

let data = vec![1u8, 0, 1, 0, 2, 4, 5, 3];
let qwt = QWT256::from(data);

assert_eq!(qwt.get(2), Some(1));

// serialize
let serialized = bincode::serialize(&qwt).unwrap();

// write on file, if needed
let output_filename = "example.qwt256".to_string();
fs::write(Path::new(&output_filename), serialized).unwrap();

// read from file 
let serialized = fs::read(Path::new(&output_filename)).unwrap();

// deserialize
let qwt = bincode::deserialize::<QWT256<u8>>(&serialized).unwrap();

assert_eq!(qwt.get(2), Some(1));

```

All these operations are supported for Huffman-shaped wavelet trees, and it is possible to use them by simply appending an `H` to the uncompressed wavelet tree types:
```rust
use qwt::{HWT, QWT256, HQWT256Pfs, AccessUnsigned};

let data = vec![1u8, 0, 1, 0, 2, 4, 5, 3];
let qwt = QWT256::from(data.clone());
let wt = HWT::from(data.clone());
let hqwt = HQWT256Pfs::from(data);

assert_eq!(qwt.iter().collect::<Vec<_>>(), hqwt.iter().collect::<Vec<_>>());
assert_eq!(wt.iter().collect::<Vec<_>>(), hqwt.iter().collect::<Vec<_>>());

```

We can index any sequence over any [num::traits::Unsigned](https://docs.rs/num/latest/num/traits/trait.Unsigned.html) integers. 
As the space usage depends on the largest value in the sequence, it could be worth remapping the values to remove "holes".

## Borrowing a stored index

Use `QwtView::<u32>::from_bytes(bytes)` for a plain QWTB v1 index or
`HqwtView::<u32>::from_bytes(bytes)` for a Huffman HQWB v1 index. Both use
256-symbol blocks by default; specify `512` as the second type argument for a
512-symbol index. The symbol type must match the file. The views support the
same access, rank, and select traits as the owned trees.

These readers require little-endian hosts and aligned bytes, as provided by a
whole-file memory map. Keep the mapping immutable and untruncated for the life
of the view. Opening validates all level payloads, so it can page in the whole
file even though it does not copy the levels. The Huffman reader also decodes
its code tables into owned memory.

## Encoding an owned index

Call `to_qwtb_bytes()` on an owned `QWT256` or `QWT512`, or `to_hqwb_bytes()`
on an owned `HQWT256` or `HQWT512`. The methods also accept their `Pfs` variants;
the optional prefetch tables are not stored. For example:

```rust
use qwt::QWT512;

let tree = QWT512::from(vec![2u32, 19, 2, 241]);
let bytes = tree.to_qwtb_bytes().unwrap();
```

The encoders hold the complete file in memory. The returned `Vec<u8>` is not
necessarily 64-byte aligned: write it as a whole file for mapping (or copy it
into aligned storage) before borrowing a nonempty index. To publish a file to
other processes, write and sync a temporary file in the destination directory,
then atomically publish it without replacing an existing index. Use the matching
symbol type and block size to reopen it. This does not change Serde serialization.

## Building a mapped index directly

Use `write_qwtb_from_file` or `write_hqwb_from_file` for an existing file of
little-endian `u32` symbols, or `write_qwtb` / `write_hqwb` for a stream.
These build a v1 file without building an owned tree or a complete encoded
`Vec`. For example, for a file with 1,000 rows:

```rust,no_run
use qwt::{write_qwtb_from_file, MappedBuildOptions};
use std::path::Path;

let stats = write_qwtb_from_file::<512>("symbols.u32le", 1_000, "index.qwtb", MappedBuildOptions {
    scratch_dir: Path::new("/scratch"),
    io_buffer_bytes: 256 * 1024,
    max_scratch_bytes: 12_000,
})?;
println!("{} scratch bytes at peak, {} index bytes", stats.peak_scratch_bytes, stats.output_bytes);
# Ok::<(), std::io::Error>(())
```

Use `QwtView::<u32, 512>` to reopen this example. Both writers support 256-
and 512-symbol blocks. Stream builders first spool the input. File-backed
builders validate the expected row count and read the source directly as the
first generation. Keep that file unchanged throughout the build. HQWB writers use the same
deterministic Huffman ordering as the owned encoder; readers also accept older
v1 files written with a different tie order. The scratch
cap counts logical bytes, including pending buffered writes: a file-backed
build counts the original source once throughout, in addition to up to two
private partition generations. Each file-backed partition uses the fewest
whole bytes needed for the largest input symbol (one to four). Eight bytes
per row suffice for HQWB and for QWTB with symbols at most 65,535; QWTB with
wider symbols can need ten or twelve. Eight bytes per row suffice for
streaming input (the caller's stream is excluded). The cap
excludes allocated-block overhead and both staged and published output. The
destination filesystem must accommodate the index independently.

`io_buffer_bytes` limits builder-owned I/O buffer capacity, not total process
memory. For HQWB, reserve another 16 MiB for non-I/O workspace on 64-bit
builds with the audited collection and dependency versions; see `write_hqwb`
for assumptions. If the caller already knows an exclusive upper bound on
staged symbol IDs, use `hqwb_workspace_bytes` to reserve non-I/O workspace
before calling `write_hqwb_from_file_with_alphabet`. For a dense zero-based
alphabet, pass its cardinality. Neither figure accounts for caller buffers
or OS page cache.
The writer drops scratch files on success and
error, syncs the completed index before installing it without overwriting an
existing destination, and does not sync the destination's parent directory.

## <a name="bib">Bibliography</a>
1. Roberto Grossi, Ankur Gupta, and Jeffrey Scott Vitter. *High-order entropy-compressed text indexes.* In SODA, pages 841–850. ACM/SIAM, 2003.
2. Francisco Claude, Gonzalo Navarro, and Alberto Ordóñez Pereira. *The wavelet matrix: An efficient wavelet tree for large alphabets.* Information Systems, 47:15–32, 2015.
3. Matteo Ceregini, Florian Kurpicz, Rossano Venturini. *Faster Wavelet Trees with Quad Vectors*. Data Compression Conference (DCC), 2024.
4. Florian Kurpicz, Angelo Savino, and Rossano Venturini, *Faster Wavelet Tree Queries*. Software: Practice and Experience: 1–16, 2025. [link](https://doi.org/10.1002/spe.70013).
----

Please cite the following [paper](http://doi.org/10.1002/spe.70013) if you use this code.

```bibtex
@article{QWT,
author = {Kurpicz, Florian and Savino, Angelo and Venturini, Rossano},
title = {Faster Wavelet Tree Queries},
journal = {Software: Practice and Experience},
volume = {55},
number = {12},
pages = {1931-1946},
doi = {https://doi.org/10.1002/spe.70013},
url = {https://onlinelibrary.wiley.com/doi/abs/10.1002/spe.70013},
year = {2025}
}
```
