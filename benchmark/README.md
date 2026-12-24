# Benchmarks

Scripts that time the `SnpLinAlg` and `SnpLinAlgStream` products. Recorded runs
are in `results/`.

## Running

The scripts use their own environment, which loads SnpArrays from this checkout.
It needs Julia 1.11 or later.

```sh
julia --project=benchmark -e 'using Pkg; Pkg.instantiate()'
julia -t N --project=benchmark benchmark/<script>.jl [arguments]
```

Each script's header comment lists its arguments and defaults. An empty string
selects the default of an argument.

## Scripts

| Script | Question | Input | Output |
| --- | --- | --- | --- |
| `linalg_kernels.jl` | How fast are the `mul!` kernels, and which register-tile height is best on this CPU? | simulated | report in `results/`, tile assembly in two `.s` files |
| `matmul.jl` | How long do `A*X` and `Aᵀ*X` take on a given `.bed` file? | `.bed` path, or simulated | report in `results/` |
| `streaming_matmul.jl` | How long do the streamed `A*X`, `Aᵀ*X` and `A*(Aᵀ*X)/n` take on a given `.bed` file? | `.bed` path, or simulated | report in `results/` |
| `decode_blas.jl` | Is `SnpLinAlg` faster than decoding blocks to dense matrices and calling BLAS gemm? | `.bed` path, or simulated | report in `results/` |
| `streaming.jl` | What does streaming `A*(Aᵀ*Q)/n` cost against the in-memory products? | simulated | standard output |
| `stream_large_m.jl` | On a file with many samples, how do the streamed products compare with the memory-mapped ones, stage by stage? | `.bed` path (required) | standard output |
| `compare_upstream.jl` | How does this fork compare with the registered package? | simulated | standard output, `<output_prefix>_verify.bin` |
| `compare_verify.jl` | Do two `_verify.bin` files agree? | two `_verify.bin` paths | standard output; fails above tolerance |
| `genie_mailman/` | How does `SnpLinAlg` compare with GENIE's mailman products? | simulated by the harness | CSV files |

`common.jl` holds the helpers the scripts share. It is not run on its own.

## Genotypes

Simulated genotypes come from `SnpArrays.simulate!` and
`SnpArrays.simulate_missing!` through `load_genotypes` in `common.jl`: minor
allele frequencies uniform on [0.05, 0.5], 1% of each SNP missing, fixed seed.
The default size is 8192 samples by 49152 SNPs, about 100 MB packed.

The file is written once to `<prefix>.bed`, under `tempdir()` by default, and
reused by every later run with the same size. Remove it to simulate again.

## Timing

Compilation is kept out of every reported time, in one of two ways.

- **Repeated runs** (`linalg_kernels.jl`, `decode_blas.jl`, `streaming.jl`,
  `compare_upstream.jl`, `genie_mailman/snp.jl`, and the chunk stages of
  `stream_large_m.jl`): BenchmarkTools makes one untimed call, then takes a fixed
  number of samples. The scripts report the minimum, and some the median.
- **Single runs** (`matmul.jl`, `streaming_matmul.jl`, and the rounds of
  `stream_large_m.jl`), for files too large to read twice: the script first runs
  the same calls on simulated genotypes with the same number of samples and few
  SNPs, then times one run on the file. The `compile seconds` column is the
  compile time Julia recorded during the timed run. It should read about 0; a
  larger value means the warm-up missed a method and the row includes
  compilation.

## Comparing with the registered package

`linalg_kernels.jl`, `matmul.jl` and `compare_upstream.jl` also run against the
registered SnpArrays. Create a scratch environment once:

```sh
julia --project=/path/to/scratch \
  -e 'using Pkg; Pkg.add(["SnpArrays", "BenchmarkTools"])'
```

Run the fork first, so that it simulates the genotypes. Then run the registered
package on the same genotype prefix. The two packages are not guaranteed to
simulate identical genotypes, so both runs must read the same file.

```sh
julia -t 12 --project=benchmark benchmark/compare_upstream.jl \
  8192 49152 /tmp/genotypes /tmp/fork
julia -t 12 --project=/path/to/scratch benchmark/compare_upstream.jl \
  8192 49152 /tmp/genotypes /tmp/upstream
julia --project=benchmark benchmark/compare_verify.jl \
  /tmp/fork_verify.bin /tmp/upstream_verify.bin 8192 49152
```

Compare timings only after `compare_verify.jl` passes. For `linalg_kernels.jl`
and `matmul.jl`, compare the `sum(abs2)` rows of the two reports instead.

## Results

A report is named
`<script>_<Sys.CPU_NAME>_<fork|upstream>_t<threads>_<yyyymmdd-HHMMSS>.md`, with
the parts a script does not vary left out. Reports are written to `results/`
unless a script's `results_dir` argument says otherwise. Each one lists the CPU,
Julia version, thread count and matrix shape.

Files in `results/` with other names, such as `x86_avx512_streaming.md`, are
written analyses of runs on one machine, not script reports.

## GENIE comparison

`genie_mailman/bench.cpp` links GENIE's `MatMult` class from
<https://github.com/sriramlab/GENIE> at commit `19a97d4`. Build it in
`benchmark/genie_mailman`:

```sh
GENIE=/path/to/GENIE
g++ -O3 -DNDEBUG -std=c++14 -I$GENIE/include bench.cpp \
  $GENIE/src/{matmult,genotype,storage,functions}.cpp -o bench -pthread
```

`run.sh` then simulates three matrix shapes, times GENIE and `snp.jl` on each at
1 and 4 threads, and writes `genie.csv` and `snp.csv` to `$OUT`
(`$TMPDIR/mmbench` by default). `plot.py` draws the two figures from those
files; the PDFs are in `results/` and the PNGs in `../docs/src/assets/`.
