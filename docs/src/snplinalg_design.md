# Matrix-free products with packed genotypes in SnpLinAlg

## 1. Problem

Let $\mathbf{Z} \in \mathbb{R}^{n \times m}$ be the genotype matrix of $n$ individuals at $m$ variants after coding, imputation, centering, and scaling. Spectral and moment methods for variance components need block products of the form

```math
\mathbf{Z}\mathbf{W}, \qquad \mathbf{Z}^\top\mathbf{U}, \qquad \mathbf{K}\mathbf{U} = \tfrac{1}{m}\,\mathbf{Z}\left(\mathbf{Z}^\top\mathbf{U}\right),
```

where $\mathbf{W} \in \mathbb{R}^{m \times b}$ and $\mathbf{U} \in \mathbb{R}^{n \times b}$ are dense blocks of $b$ columns and $\mathbf{K} = \mathbf{Z}\mathbf{Z}^\top/m$ is the genetic relationship matrix. Here $b$ is the number of traits or of random probes, usually between 1 and a few hundred.

The PLINK `.bed` format stores each genotype in 2 bits. A dense copy of $\mathbf{Z}$ takes $16$ times the storage in single precision and $32$ times in double precision. For a biobank chromosome with $n \approx 10^6$ and $m \approx 10^5$, the packed matrix takes about 28 GB and a single-precision dense copy about 440 GB. `SnpLinAlg` therefore computes every product directly from the packed codes and never forms $\mathbf{Z}$.

The package code and the other pages use `m` for the number of samples and `n` for the number of SNPs. This page uses the statistical convention instead: $n$ individuals and $m$ variants.

## 2. Notation

| Symbol | Meaning |
| --- | --- |
| $n$, $m$ | numbers of individuals (rows) and variants (columns) |
| $b$ | number of columns of the right-hand block |
| $\mathbf{C} \in \{0,1,2,3\}^{n \times m}$ | PLINK genotype codes: $0$ homozygous A1, $1$ missing, $2$ heterozygous, $3$ homozygous A2 |
| $\mathbf{V} \in \mathbb{R}^{4 \times m}$ | value table: $V_{c+1,k}$ is the entry of $\mathbf{Z}$ for code $c$ at variant $k$ |
| $\mu_k$, $\sigma_k$ | mean and standard deviation used to standardize variant $k$ |
| $W_v$ | SIMD lanes per register: $16$ (Float32) or $8$ (Float64) with 64-byte registers, half that with 32-byte registers |
| $u_{32}$, $u_{64}$ | unit roundoff, $2^{-24}$ and $2^{-53}$ |

$\mathbf{Z}_{i,:}$ and $\mathbf{Z}_{:,k}$ denote row $i$ and column $k$.

## 3. Standardization as a lookup

### 3.1 Coding and standardization

Let $g(c)$ be the genotype value of code $c$ under the chosen model. The additive model counts A2 alleles, $g = (0, \cdot, 1, 2)$ for $c = (0, 1, 2, 3)$. The dominant model uses $g = (0, \cdot, 1, 1)$ and the recessive model uses $g = (0, \cdot, 0, 1)$. The mean $\mu_k$ is the average of $g$ over the individuals observed at variant $k$. The standard deviation is the Hardy–Weinberg value implied by $\mu_k$:

```math
\sigma_k^2 =
\begin{cases}
\mu_k\left(1 - \mu_k/2\right) = 2 p_k (1 - p_k), & \text{additive, with } p_k = \mu_k / 2, \\
\mu_k\left(1 - \mu_k\right), & \text{dominant or recessive}.
\end{cases}
```

This is not the sample standard deviation. Under departures from Hardy–Weinberg equilibrium, for example under inbreeding or population structure, the columns of $\mathbf{Z}$ do not have unit sample variance. A variant with $\sigma_k = 0$ is left unscaled.

With centering, scaling, and mean imputation all enabled, the standardized entry is

```math
Z_{ik} =
\begin{cases}
\left(g(C_{ik}) - \mu_k\right)/\sigma_k, & C_{ik} \neq 1, \\
0, & C_{ik} = 1.
\end{cases}
```

### 3.2 The value table

For every option setting, $Z_{ik}$ depends on $(i, k)$ only through the code $C_{ik}$, and $C_{ik}$ takes four values. Hence

```math
Z_{ik} = V_{C_{ik}+1,\,k}, \qquad V_{c+1,k} = \frac{g(c) - \mu_k}{\sigma_k} \quad (c \neq 1), \qquad V_{2,k} = 0,
```

and the whole transform is held in $\mathbf{V}$, $4m$ numbers computed once at construction. When centering or scaling is disabled, the corresponding step is dropped, so an imputed entry is $\mu_k$ or $\mu_k/\sigma_k$ rather than $0$. Without imputation, $V_{2,k}$ is NaN. Every kernel below reads a code and selects one of four values, so standardization adds no work per entry and needs no branch on the model.

**Why not a rank-one correction.** A common alternative computes $\mathbf{Z}\mathbf{w}$ as $\mathbf{G}\mathbf{D}^{-1}\mathbf{w} - \mathbf{1}_n\left(\boldsymbol{\mu}^\top \mathbf{D}^{-1}\mathbf{w}\right)$. Here $\mathbf{G}$ is the uncentered genotype matrix, $\mathbf{D} = \operatorname{diag}(\sigma_1, \ldots, \sigma_m)$, and $\mathbf{1}_n$ is the length-$n$ vector of ones. Both terms grow with $m$ while their difference does not, so the subtraction cancels digits. The rank-one form also needs a separate correction for missing genotypes. The table avoids both problems because the centered value is formed before any sum.

### 3.3 Column norms from counts

Let $N_{ck}$ be the number of individuals with code $c$ at variant $k$. Grouping the sum by code gives

```math
\left\lVert \mathbf{Z}_{:,k} \right\rVert_2^2 = \sum_{c=0}^{3} N_{ck}\, V_{c+1,k}^2 .
```

`sum(abs2, Z; dims = 1)` uses this identity. It costs $O(m)$ once the counts are cached, which SnpArrays already does when it computes $\mu_k$. Codes with $N_{ck} = 0$ are skipped, so a NaN in $V_{2,k}$ does not reach the sum when no genotype is missing.

## 4. Cost model

Let $F$ be the number of fused multiply-adds (FMAs) a product needs and $D$ the number of bytes it must move from main memory. The ratio $F/D$ is its arithmetic intensity. A product can run at full arithmetic speed only if $F/D$ exceeds the machine balance, which is peak FMA rate divided by memory bandwidth. For current x86 servers the balance is roughly 10 to 40 FMA per byte.

For one product with a packed $\mathbf{Z}$ that does not fit in cache, the packed matrix is read once, $D \approx nm/4$ bytes, and $F = nmb$. Hence

```math
\frac{F}{D} \approx 4b \ \text{FMA per byte}.
```

Two regimes follow.

- **Vector products** ($b = 1$). The intensity is about 4 FMA per byte, below machine balance. These products are bound by memory bandwidth. Faster arithmetic cannot help them; only reading fewer bytes per genotype could. The 2-bit format already reads 16 or 32 times fewer bytes than a dense product would.
- **Block products** ($b \gtrsim 8$). The intensity exceeds machine balance and main memory stops being the limit. What limits speed is how often each decoded genotype and each element of $\mathbf{W}$ or $\mathbf{U}$ must be reloaded from L1 and L2 cache. The kernels in Section 5 are designed to keep that reuse inside registers and the private caches.

Applying this to a recorded run makes the point concrete. For chromosome 21 of a synthetic cohort ($n = 1{,}008{,}000$, $m = 109{,}673$, $b = 128$) on an AMD EPYC 7542 with 32 threads, single-precision $\mathbf{Z}\mathbf{W}$ took 23.9 s (`benchmark/results/matmul_znver2_fork_t32_20261004-023735.md`). The packed matrix is about 27.6 GB, so it was streamed at about 1.2 GB/s, far below the DRAM bandwidth of the host. The nominal rate, $nmb$ divided by time, was 592 GFMA/s. Assuming the 2.9 GHz base clock, two 8-lane FMA units per core, and 32 cores, the peak is about $1.48 \times 10^{12}$ FMA/s. So 592 GFMA/s is about 40% of nominal peak, and this product is limited by compute and cache traffic, not by DRAM. The statement "speed is bound by memory movement" is therefore accurate for vector products and for movement between cache levels in block products. It is not accurate for DRAM bandwidth in block products.

## 5. Kernels

No kernel branches on the genotype or the model.

### 5.1 Vector products

These kernels decode 16 individuals at a time from four packed bytes with a byte shuffle and per-lane shifts. They then select among the four broadcast values $V_{1:4,k}$ with two masked blends, without a gather instruction.

For $\mathbf{y} = \mathbf{Z}\mathbf{w}$ with $\mathbf{w} \in \mathbb{R}^m$, individuals are split into blocks, one task each. Each task keeps its block of $\mathbf{y}$ in L1 cache and sweeps every variant $k$, adding $w_k \mathbf{Z}_{\text{block},k}$. For $\mathbf{z} = \mathbf{Z}^\top\mathbf{u}$ with $\mathbf{u} \in \mathbb{R}^n$, variants are split across tasks. Each variant's dot product is formed with SIMD lanes and a tree reduction. Neither split ever has two tasks writing the same output entry, so no atomics or reduction step are needed.

### 5.2 Register-tiled block products

$\mathbf{Z}\mathbf{W}$ and $\mathbf{Z}^\top\mathbf{U}$ follow the structure of a BLAS micro-kernel. A tile of the output with $M_R$ rows and $2W_v$ columns is held in $2M_R$ vector registers. The matching rows of the right-hand block are copied ("packed") into a contiguous buffer, so they can be loaded with unit stride. Codes are taken out of the packed bytes with shifts, and each one selects its value from $\mathbf{V}$ by indexing. On x86-64, a $\mathbf{Z}\mathbf{W}$ tile reads the packed bytes of a variant once for all its rows. For $\mathbf{Z}\mathbf{W}$, each decoded genotype $Z_{ik}$ is broadcast and multiplied into $2W_v$ columns of $\mathbf{W}_{k,:}$, so one decode serves $2W_v$ FMAs. The kernel sweeps a block of variants before writing the tile back.

$M_R$ is chosen so that accumulators, operands, and broadcasts fit in the register file without spilling. For $\mathbf{Z}\mathbf{W}$ it is 6 individuals with 16 AVX2 registers and 8 with 32 AVX-512 registers. For $\mathbf{Z}^\top\mathbf{U}$, where every variant of the tile keeps a broadcast live, it is 2 variants with AVX2 and 4 with AVX-512. On aarch64 it is 6 for both. Block sizes over individuals and variants are set from byte budgets, so the packed panel fits a 256 KB L2 slice and the output and genotype cache lines fit L1. Inspection of the generated assembly on a Xeon 6736P confirms that the inner loop issues 16 FMAs on 512-bit registers with no spills. The assembly and the tile-size sweeps are recorded in `benchmark/results/`.

### 5.3 Lookup-table block product

**Idea.** Group the variants into blocks of four consecutive columns $\{k_1, \ldots, k_4\}$. Individual $i$'s four codes in a block form one byte $\beta_i \in \{0, \ldots, 255\}$. The block's contribution to row $i$ of $\mathbf{Z}\mathbf{W}$,

```math
\sum_{l=1}^{4} V_{c_l(\beta_i)+1,\,k_l}\, \mathbf{W}_{k_l,:},
```

depends on $i$ only through $\beta_i$. Here $c_l(\beta)$ is the $l$th 2-bit field of $\beta$. Building the table

```math
\mathbf{T}_{\beta,:} = \sum_{l=1}^{4} V_{c_l(\beta)+1,\,k_l}\, \mathbf{W}_{k_l,:}, \qquad \beta = 0, \ldots, 255,
```

turns the block's contribution to row $i$ into the single row $\mathbf{T}_{\beta_i,:}$, added once. $\mathbf{T} \in \mathbb{R}^{256 \times b}$ is a temporary used only inside this kernel.

**Operation count.** Per block and per column of $\mathbf{W}$, direct multiplication costs $4n$ FMAs. The lookup costs $4 \cdot 256 = 1024$ FMAs to build $\mathbf{T}$ and $n$ additions to gather from it. The ratio is

```math
\rho(n) = \frac{1024 + n}{4n} \to \frac{1}{4} \quad \text{as } n \to \infty,
```

and the lookup does less arithmetic when $n > 1024/3 \approx 341$. The package switches to the lookup at $n \geq 2048$, where $\rho \leq 0.375$, because the gather pays an indexed load per addition. The switch also requires $b$ at or above a host-specific threshold: $b \geq 4$ on x86-64; on Apple M1, $b \geq 32$ in single precision and never in double precision, since the measured lookup there was never faster in double precision. Tables are built for chunks of 1024 variants and shared by all tasks. Each task gathers 512-individual tiles whose partial sums stay in L1, and the tables of a group of blocks stay in L2.

**Relation to the mailman algorithm.** The construction is the four-Russians idea behind the mailman algorithm (Liberty and Zucker, 2009). GENIE uses mailman for both products. It treats each genotype as a dosage in $\{0, 1, 2\}$, groups variants into segments of length $\ell = \lceil \log_3 n \rceil$, and encodes each individual's segment as a base-3 index in $\{0, \ldots, 3^\ell - 1\}$. For $\mathbf{Z}\mathbf{W}$, GENIE builds the table of all $3^\ell$ dosage combinations of the segment's rows of $\mathbf{W}$ and gathers one row per individual. This is the kernel above, with $\ell = \lceil \log_3 n \rceil$ in place of $\ell = 4$. For $\mathbf{Z}^\top\mathbf{U}$, GENIE first adds each individual's row of $\mathbf{U}$ into the bucket of its index, then reduces the $3^\ell$ buckets to the $\ell$ variant outputs. Centering and scaling are applied afterward as a rank-one correction (Section 3.2).

Because $3^\ell \geq n$, the table has at least as many rows as $\mathbf{Z}$ has individuals. Building it costs $O(3^\ell b) = O(nb)$ per segment, the same order as the gather, so the total is $O(nmb/\ell) = O(nmb/\log n)$. This is an asymptotic gain the fixed $\ell = 4$ here does not have. The price is the table size: $3^\ell b$ entries in double precision, for example $3^{12} \times 100 \times 8$ bytes $\approx 425$ MB at $n = 200{,}000$ and $b = 100$. Such a table cannot stay in cache, so every gather and every bucket update is an essentially random access to main memory. Under threading, GENIE gives each thread its own table, and for $\mathbf{Z}\mathbf{W}$ its own $n \times b$ output, which are summed at the end. Fixing $\ell = 4$ keeps the constant-factor reduction $\rho \to 1/4$, while every gather hits a 256-row table in L1 or L2. This trades the logarithmic factor for cache locality, which Section 4 identifies as the binding constraint for block products. Section 8.1 measures the trade.

## 6. Numerical properties

### 6.1 Determinism

Splitting work across tasks changes which task computes an output entry. It does not change the order in which that entry's terms are summed. Block sizes that depend on the thread count only split the output, never the sum, and the split points of the summation, such as the 1024-variant lookup chunks, are fixed constants. Hence, by construction, results do not depend on the number of threads. The test suite checks agreement at 1, 2, and 12 threads to floating-point tolerance, not bit for bit. The lookup, register-tiled, and vector kernels sum in different orders, so they agree with each other only to rounding error.

### 6.2 Mixed precision

A `SnpLinAlg{Float32}` accepts double-precision $\mathbf{W}$ and output. The right-hand block is rounded to single precision once. Sums are formed in single precision over runs of at most $L$ terms, and each run total is added to the double-precision output. The run limit is $L \leq 1024$ variants for $\mathbf{Z}\mathbf{W}$, $L = 256$ for $\mathbf{Z}\mathbf{w}$, and $L \leq 4096$ individuals for $\mathbf{Z}^\top\mathbf{U}$.

**Bound.** Take one output entry $y = \sum_{j=1}^{N} a_j x_j$. Here $N$ is $m$ or $n$, $a_j$ are single-precision table values (exact inputs), and $x_j$ are the double-precision right-hand entries. Write $\gamma_r(u) = r u / (1 - r u)$ for $r u < 1$. Rounding gives $\hat{x}_j = x_j (1 + \delta_j)$ with $|\delta_j| \leq u_{32}$. The standard bound for recursive summation of a run of $L$ FMA terms gives an error of at most $\gamma_L(u_{32}) \sum |a_j \hat{x}_j|$ over that run. The $R = \lceil N/L \rceil$ run totals are added in double precision with error at most $\gamma_R(u_{64})$ times the sum of their magnitudes. Combining,

```math
\begin{aligned}
|\hat{y} - y| &\leq \left[(1 + u_{32})\left(1 + \gamma_L(u_{32})\right)\left(1 + \gamma_R(u_{64})\right) - 1\right] \sum_{j=1}^{N} |a_j x_j| \\
&= \left[(L + 1)\, u_{32} + R\, u_{64}\right] \sum_{j=1}^{N} |a_j x_j| + O(u_{32}^2).
\end{aligned}
```

With $L = 1024$, the leading factor is about $6.1 \times 10^{-5}$, whatever $N$ is. A pure single-precision sum over all $N = 10^5$ variants has the factor $N u_{32} \approx 6 \times 10^{-3}$. These are worst-case bounds; with independent rounding errors the typical error grows like $\sqrt{L}\,u_{32}$. In the lookup kernel, each table row is itself a 4-term sum, which adds $\gamma_4(u_{32})$ and leaves the bound unchanged to first order.

**What the bound leaves out.** It measures error against $\mathbf{Z}$ as stored in single precision. Its table entries $V_{c+1,k}$ were computed in single precision from a single-precision $\mu_k$. The subtraction $g(c) - \mu_k$ has absolute error of order $u_{32}(|g(c)| + |\mu_k|)/\sigma_k$. That error is small in absolute terms but large relative to $V_{c+1,k}$ when $g(c) \approx \mu_k$. For rare variants, $\sigma_k$ is small and $1/\sigma_k$ amplifies the error. Users who need $\mathbf{Z}$ to double-precision accuracy should construct `SnpLinAlg{Float64}`.

### 6.3 Missing genotypes without imputation

With imputation off, $V_{2,k}$ is NaN. IEEE arithmetic gives $\text{NaN} \cdot 0 = \text{NaN}$, so a missing genotype makes its output entry NaN even when the matching entry of $\mathbf{W}$ is zero. This holds in every kernel, including table rows containing a missing code.

## 7. Streaming and the one-pass relationship-matrix product

When the packed matrix does not fit in memory, `SnpLinAlgStream` reads the `.bed` files as consecutive column chunks $\mathbf{Z}_{(1)}, \ldots, \mathbf{Z}_{(J)}$ of up to 4096 variants. Each chunk is wrapped as its own `SnpLinAlg`. Standardization is per column, so each chunk's table equals the matching columns of the whole-matrix table, and chunked products equal the in-memory ones up to rounding. A background task reads chunk $j+1$ while chunk $j$ is being multiplied.

Because $\mathbf{K}$ factors as a sum over chunks,

```math
\mathbf{K}\mathbf{U} = \sum_{j=1}^{J} \mathbf{Z}_{(j)} \left( \mathbf{s}_{(j)} \odot \mathbf{Z}_{(j)}^\top \mathbf{U} \right),
```

`streamed_grm_mul!` computes $\mathbf{K}\mathbf{U}$ in one pass over the files. Here $\mathbf{s}_{(j)}$ holds the per-variant weights of chunk $j$ (default $1/m$), and $\odot$ multiplies row $k$ of the product by the $k$th weight. Each chunk's $\mathbf{Z}_{(j)}^\top\mathbf{U}$ is a small $|{\text{chunk}}| \times b$ matrix that is used and discarded. A naive application of $\mathbf{Z}$ after $\mathbf{Z}^\top$ would read the files twice. In mixed precision, the intermediate $\mathbf{Z}_{(j)}^\top\mathbf{U}$ is held in single precision and each chunk's contribution is added to the double-precision $\mathbf{K}\mathbf{U}$, so the run length of Section 6.2 is at most one chunk.

## 8. Recorded measurements

Only results recorded in `benchmark/results/` are reported here. Each file lists the host, Julia version, matrix shape, and thread count.

| Host | Shape | Result | Source |
| --- | --- | --- | --- |
| Xeon 6736P, AVX-512, 12 threads | $n = 7580$, $m = 54{,}051$ | Faster than SnpArrays v0.3.23 in 15 of 16 operation, precision, and $b$ cells after tuning, and level in the other; results agree to $10^{-14}$ | `x86_avx512_n1183.md` |
| EPYC 7542, AVX2, 32 threads | $n = 1{,}008{,}000$, $m = 109{,}673$, $b = 128$ | Single precision: $\mathbf{Z}\mathbf{W}$ 23.9 s (lookup), $\mathbf{Z}^\top\mathbf{U}$ 28.7 s. Double precision: 62.0 s and 56.2 s | `matmul_znver2_fork_t32_20261004-023735.md` |
| Sapphire Rapids VM, 4 vCPUs, 1 and 4 threads | three shapes with $nm$ from $10^9$ to $2.5 \times 10^9$; $b \in \{10, 50, 100\}$ | Faster than GENIE's mailman in 36 of 36 cells, by 1.5 to 23.6 times (Section 8.1) | `genie_mailman_sapphirerapids.md` |

### [8.1 Comparison with GENIE's mailman products](@id genie-comparison)

GENIE's `MatMult` class and `mailman.h` were linked unmodified from commit `19a97d4`. The harness is in `benchmark/genie_mailman/` and the full results are in `genie_mailman_sapphirerapids.md`. Both libraries multiplied the same simulated, fully observed, centered and scaled genotypes by the same Gaussian blocks. SnpLinAlg ran in single precision. GENIE ran with its default build: single-precision inputs and outputs, double-precision mailman workspaces, and no SSE. The host was a 4-vCPU Sapphire Rapids cloud VM, so these results say nothing about scaling beyond 4 threads.

![Ratio of mailman time to SnpLinAlg time](assets/genie_mailman_ratio.png)

![Speedup from 1 to 4 threads](assets/genie_mailman_scaling.png)

Ratios of mailman time to SnpLinAlg time (larger favors SnpLinAlg):

| $n$ | $m$ | $b$ | $\mathbf{Z}^\top\mathbf{U}$, 1 thread | $\mathbf{Z}^\top\mathbf{U}$, 4 threads | $\mathbf{Z}\mathbf{W}$, 1 thread | $\mathbf{Z}\mathbf{W}$, 4 threads |
|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 100,000 | 10 | 4.1 | 7.6 | 3.1 | 1.5 |
| 10,000 | 100,000 | 100 | 9.6 | 9.6 | 7.4 | 5.1 |
| 50,000 | 50,000 | 10 | 2.9 | 4.2 | 2.5 | 2.2 |
| 50,000 | 50,000 | 100 | 6.7 | 7.7 | 6.6 | 8.3 |
| 200,000 | 10,000 | 10 | 5.0 | 10.6 | 4.5 | 6.1 |
| 200,000 | 10,000 | 100 | 22.6 | 23.2 | 14.5 | 19.0 |

What the measurements show:

1. SnpLinAlg was faster in all 36 product, shape, $b$, and thread cells. The ratios ranged from 1.5 to 23.6.
2. The advantage grows with $n$ at fixed $nm$. Mailman's table has $3^{\lceil \log_3 n \rceil}$ rows, which grows from $3^9$ to $3^{12}$ across these shapes, and its time per entry grows with it. SnpLinAlg's time per entry stays roughly constant. This is the cache effect predicted above.
3. At 4 threads, mailman scaled by 1.8 to 3.9 times. It scaled worst at $b = 10$ (1.8 to 3.3 times). At $b \ge 50$ its scaling was close to SnpLinAlg's. At $n = 10{,}000$, SnpLinAlg's $\mathbf{Z}\mathbf{W}$ scaled worst of all (1.4 to 2.7 times). That case uses the lookup kernel, which builds its tables before gathering, and at small $n$ the build is a larger share of the work.
4. Mailman's $\mathbf{Z}^\top\mathbf{U}$ error relative to a double-precision reference grew with $n$, from $1.4 \times 10^{-6}$ to $8.8 \times 10^{-6}$. That is consistent with cancellation in its rank-one centering. SnpLinAlg's error stayed between $4 \times 10^{-7}$ and $9 \times 10^{-7}$. For $\mathbf{Z}\mathbf{W}$ the order reverses: mailman's error is about $5 \times 10^{-8}$, because it accumulates in double precision, while SnpLinAlg's is about $3 \times 10^{-7}$, the single-precision level. Constructing `SnpLinAlg{Float64}`, or passing Float64 blocks to a Float32 operator (Section 6.2), closes that gap.
5. Building GENIE with `-march=native` changed its times by under 20% in either direction in the one cell tested, and every ratio stayed above 3.

## 9. Scope and limitations

- The products are exact only for the standardization of Section 3.1, which uses Hardy–Weinberg standard deviations. Any other column weighting must be applied to the right-hand block.
- The lookup kernel helps only $\mathbf{Z}\mathbf{W}$. For $\mathbf{Z}^\top\mathbf{U}$, the analogous table over four individuals would be indexed by bytes spread across four columns, and it is not implemented.
- Tuning constants were measured on a few hosts: Apple M1, Intel Haswell, AMD Zen 2, Zen 4 (virtualized), and Intel Granite Rapids. Other hosts get the defaults for their register width.
- Within one `SnpLinAlg`, concurrent block products are serialized by a lock on the shared workspace.
- The GPU path, `CuSnpArray`, is unchanged from upstream and is not covered here.
