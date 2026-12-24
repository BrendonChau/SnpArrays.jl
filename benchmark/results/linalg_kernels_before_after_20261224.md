# CPU kernels before and after `lookup-bit-tricks`

Before is `6d272ca` on `cuda-extension`, whose CPU kernels match `62def1d` on
`master`; after adds the kernel changes of `29fffbe`. Both versions ran in one
Julia process on the same random genotypes, taking turns for 15 rounds; times are
medians in ms. The outputs were identical in every case. `VECTOR_BYTES = 32`
on `cascadelake` limits an AVX-512 machine to the 32-byte tiles.

## `Aᵀ*X`, register tiles

One thread, `m = 50000`, `n = 2048`.

| Sys.CPU_NAME | VECTOR_BYTES | Type | k | before | after | speedup |
|---|---:|---|---:|---:|---:|---:|
| cascadelake | 64 | Float32 | 2 | 59.7 | 59.5 | 1.00 |
| cascadelake | 64 | Float32 | 8 | 85.5 | 85.7 | 1.00 |
| cascadelake | 64 | Float32 | 32 | 112.5 | 110.9 | 1.01 |
| cascadelake | 64 | Float64 | 2 | 63.4 | 66.6 | 0.95 |
| cascadelake | 64 | Float64 | 8 | 88.3 | 88.3 | 1.00 |
| cascadelake | 64 | Float64 | 32 | 219.5 | 218.1 | 1.01 |
| cascadelake | 32 | Float32 | 2 | 121.7 | 74.0 | 1.64 |
| cascadelake | 32 | Float32 | 8 | 126.9 | 94.3 | 1.34 |
| cascadelake | 32 | Float32 | 32 | 358.4 | 236.2 | 1.52 |
| cascadelake | 32 | Float64 | 2 | 124.6 | 73.5 | 1.69 |
| cascadelake | 32 | Float64 | 8 | 157.6 | 80.7 | 1.95 |
| cascadelake | 32 | Float64 | 32 | 664.4 | 329.6 | 2.02 |
| apple-m1 | 32 | Float32 | 2 | 35.9 | 21.8 | 1.65 |
| apple-m1 | 32 | Float32 | 8 | 36.6 | 32.6 | 1.12 |
| apple-m1 | 32 | Float32 | 32 | 93.7 | 85.6 | 1.09 |
| apple-m1 | 32 | Float64 | 2 | 36.3 | 32.3 | 1.12 |
| apple-m1 | 32 | Float64 | 8 | 45.2 | 41.2 | 1.10 |
| apple-m1 | 32 | Float64 | 32 | 184.8 | 169.2 | 1.09 |

With linear indices for the 4-SNP tiles of 64-byte vectors too, the `after`
times on `cascadelake` were 129.3, 135.1 and 115.1 (`Float32`) and 127.0,
146.9 and 221.5 (`Float64`).

## `A*X`, register tiles

One thread, `m = 2048`, `n = 16384`.

| Sys.CPU_NAME | VECTOR_BYTES | Type | k | before | after | speedup |
|---|---:|---|---:|---:|---:|---:|
| cascadelake | 64 | Float32 | 2 | 50.2 | 22.1 | 2.27 |
| cascadelake | 64 | Float32 | 3 | 50.4 | 22.1 | 2.28 |
| cascadelake | 64 | Float32 | 8 | 51.8 | 28.4 | 1.82 |
| cascadelake | 64 | Float32 | 32 | 86.3 | 54.9 | 1.57 |
| cascadelake | 64 | Float64 | 2 | 51.7 | 23.4 | 2.21 |
| cascadelake | 64 | Float64 | 3 | 50.9 | 23.5 | 2.16 |
| cascadelake | 64 | Float64 | 8 | 52.9 | 29.1 | 1.82 |
| cascadelake | 64 | Float64 | 32 | 158.1 | 92.6 | 1.71 |
| cascadelake | 32 | Float32 | 2 | 41.2 | 29.4 | 1.40 |
| cascadelake | 32 | Float32 | 3 | 41.1 | 29.3 | 1.40 |
| cascadelake | 32 | Float32 | 8 | 50.4 | 31.7 | 1.59 |
| cascadelake | 32 | Float32 | 32 | 132.7 | 99.5 | 1.33 |
| cascadelake | 32 | Float64 | 2 | 41.6 | 28.1 | 1.48 |
| cascadelake | 32 | Float64 | 3 | 41.6 | 28.1 | 1.48 |
| cascadelake | 32 | Float64 | 8 | 48.9 | 38.2 | 1.28 |
| cascadelake | 32 | Float64 | 32 | 193.1 | 150.0 | 1.29 |

`SHARE_ROW_BYTES` is off on `aarch64`. With it on, an M1 took 5.8, 7.3, 11.2
and 22.4 ms instead of 6.4, 6.9, 8.0 and 16.3 at `k` = 2, 8, 16 and 32
(`Float32`, `n = 8192`).

## `A*X`, lookup tables

`m = 50000`, `n = 16384`; 8 threads on `cascadelake`, 4 on `apple-m1`.

| Sys.CPU_NAME | VECTOR_BYTES | Type | k | before | after | speedup |
|---|---:|---|---:|---:|---:|---:|
| cascadelake | 64 | Float32 | 8 | 65.9 | 62.4 | 1.06 |
| cascadelake | 64 | Float32 | 16 | 72.1 | 72.1 | 1.00 |
| cascadelake | 64 | Float32 | 32 | 127.9 | 122.2 | 1.05 |
| cascadelake | 64 | Float64 | 8 | 72.4 | 72.7 | 0.99 |
| cascadelake | 64 | Float64 | 16 | 120.7 | 116.1 | 1.04 |
| cascadelake | 64 | Float64 | 32 | 229.0 | 226.1 | 1.01 |
| cascadelake | 32 | Float32 | 8 | 61.6 | 59.6 | 1.04 |
| cascadelake | 32 | Float32 | 16 | 86.0 | 82.0 | 1.05 |
| cascadelake | 32 | Float32 | 32 | 145.3 | 142.6 | 1.02 |
| cascadelake | 32 | Float64 | 8 | 83.4 | 75.8 | 1.10 |
| cascadelake | 32 | Float64 | 16 | 136.4 | 133.5 | 1.02 |
| cascadelake | 32 | Float64 | 32 | 263.2 | 262.3 | 1.00 |
| apple-m1 | 32 | Float32 | 8 | 91.6 | 56.4 | 1.63 |
| apple-m1 | 32 | Float32 | 16 | 102.5 | 78.5 | 1.31 |
| apple-m1 | 32 | Float32 | 32 | 183.5 | 159.1 | 1.15 |
| apple-m1 | 32 | Float64 | 8 | 102.5 | 78.2 | 1.31 |
| apple-m1 | 32 | Float64 | 16 | 187.2 | 162.7 | 1.15 |
| apple-m1 | 32 | Float64 | 32 | 429.2 | 404.4 | 1.06 |
