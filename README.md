# spektra-fft

A radix-2 Cooley-Tukey Fast Fourier Transform, generic over `f32` and `f64`,
with no dependencies.

An `Fft` is a plan. It precomputes the twiddle factors and the bit-reversal
permutation for one transform length, and every transform of that length reuses
them. Transforming takes `&self`, so one plan serves every thread and every
channel.

```rust
use spektra_fft::{Fft, numbers::complex::Complex};

let plan = Fft::<f32>::new(8192)?;

// Own the buffer, transform in place, allocate nothing per frame.
let mut frame = vec![Complex::new(0.0, 0.0); plan.size()];
plan.transform_in_place(&mut frame)?;

let power: Vec<f32> = frame.iter().map(|bin| bin.norm_sqr()).collect();
# Ok::<(), spektra_fft::FftError>(())
```

## API

| Call | Allocates | For |
| --- | --- | --- |
| `transform_in_place(&mut [Complex<T>])` | no | a signal chain that owns its buffer |
| `transform_into(&[T], &mut [Complex<T>])` | no | real input into a caller-owned buffer |
| `inverse_in_place(&mut [Complex<T>])` | no | going back, scaled by `1/n` |
| `transform(&[Complex<T>])` | yes | convenience outside a hot loop |
| `transform_real(&[T])` | yes | the same, for real input |

Every one of them returns `Result`, and nothing in the crate panics: a length
that is not a power of two or a buffer that does not match the plan comes back
as an `FftError`.

## Precision

`f32` and `f64` both implement the sealed `Float` trait the transform is
generic over. Reach for `f32` when the samples come from an 8- or 12-bit ADC:
it halves the memory traffic and doubles the SIMD lane count, for precision
that sits far below the noise floor anyway.

## Normalization

The forward transform is unnormalized and the inverse divides by `n`, so a
forward followed by an inverse returns the original signal. Same convention as
NumPy and FFTW.

## Features

| Feature | Effect |
| --- | --- |
| `num-complex` | `From`/`Into` between `Complex<T>` and `num_complex::Complex<T>`. Both are `#[repr(C)]` pairs, so the conversion is free. |

Default is no features and no dependencies.

## Performance

Criterion, n = 8192, one x86-64 machine, default target features:

| Benchmark | Time |
| --- | --- |
| `transform_in_place`, f32 | 84.6 µs |
| `transform_in_place`, f64 | 100.1 µs |
| `transform`, f64, allocating | 104.5 µs |

Two things fell out of measuring rather than assuming.

`f32::mul_add` and `f64::mul_add` lower to one instruction on a target with
FMA and to a libm call on one without, and that call dominated the butterfly
loop: the same code was three times slower on baseline x86-64 than under
`-C target-cpu=native`. `Float::fast_mul_add` now picks the fused form at
compile time only where the target can fuse it, which is where the numbers
above come from. Build with `-C target-cpu=native` anyway if you can; it is
still worth a few percent.

Owning the buffer is worth about 4%, not the order of magnitude that "avoid the
allocation" folklore suggests. The reason to use `transform_in_place` in a
signal chain is that it keeps the allocator out of a real-time path, not that
it is dramatically faster.

## Correctness

The tests check the transform against an O(n^2) DFT written straight from the
definition, at every power of two from 2 to 1024 and in both precisions, plus
the round trip through the inverse, Parseval, linearity, an impulse producing a
flat spectrum, and a sinusoid landing in exactly one bin.

## Building

This project is built using [Nix](https://nixos.org).

```sh
nix build
nix flake check --all-systems
```

Plain cargo works too:

```sh
cargo test --all-features
cargo bench
```
