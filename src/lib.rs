//! A radix-2 Cooley-Tukey Fast Fourier Transform, generic over `f32` and
//! `f64`.
//!
//! A [`Fft`] is a plan: it precomputes the twiddle factors and the
//! bit-reversal permutation for one transform length, and every transform of
//! that length then reuses them. Planning takes `&self`, so a single plan can
//! be shared across threads and across channels.
//!
//! ```
//! use spektra_fft::{Fft, numbers::complex::Complex};
//!
//! let plan = Fft::<f64>::new(8)?;
//!
//! let mut signal = [Complex::new(1.0, 0.0); 8];
//! plan.transform_in_place(&mut signal)?;
//!
//! // A constant signal puts all of its energy in the DC bin.
//! assert!((signal[0].re - 8.0).abs() < 1e-12);
//! assert!(signal[1].norm() < 1e-12);
//! # Ok::<(), spektra_fft::FftError>(())
//! ```
//!
//! # Normalization
//!
//! The forward transform is unnormalized and the inverse divides by `n`, so a
//! forward followed by an inverse returns the original signal. This is the
//! same convention as `NumPy` and `FFTW`.

use std::error::Error;
use std::fmt::{self, Display};

use float::Float;
use numbers::complex::Complex;

pub mod float;
pub mod numbers;

/// Why a transform could not run.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum FftError {
    /// The requested length is not a power of two.
    NotPowerOfTwo { size: usize },
    /// The buffer handed to a transform is not the length this plan was built
    /// for.
    LengthMismatch { expected: usize, actual: usize },
}

impl Display for FftError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::NotPowerOfTwo { size } => {
                write!(f, "transform length {size} is not a power of two")
            }
            Self::LengthMismatch { expected, actual } => {
                write!(f, "this plan transforms {expected} samples, got {actual}")
            }
        }
    }
}

impl Error for FftError {}

/// A planned Fast Fourier Transform of one fixed length.
///
/// Build it once with [`Fft::new`] and transform many times. Nothing here is
/// mutated by a transform, so `&self` is enough and a plan is `Sync`.
#[derive(Debug, Clone, PartialEq)]
pub struct Fft<T> {
    /// `n / 2` twiddle factors, `exp(-2*pi*i*k/n)` for `k` in `0..n/2`.
    twiddles: Vec<Complex<T>>,
    /// `bit_reversal[i]` is `i` with its `log2(n)` low bits reversed.
    bit_reversal: Vec<usize>,
    size: usize,
}

impl<T: Float> Fft<T> {
    /// Plan a transform of `size` samples.
    ///
    /// # Errors
    ///
    /// [`FftError::NotPowerOfTwo`] if `size` is not a power of two. Zero is
    /// rejected for the same reason.
    pub fn new(size: usize) -> Result<Self, FftError> {
        if size == 0 || !size.is_power_of_two() {
            return Err(FftError::NotPowerOfTwo { size });
        }

        Ok(Self {
            twiddles: Self::twiddles(size),
            bit_reversal: Self::bit_reversal(size),
            size,
        })
    }

    /// The transform length this plan was built for.
    #[must_use]
    #[inline]
    pub const fn size(&self) -> usize {
        self.size
    }

    /// Transform `data` in place, leaving the spectrum in natural bin order.
    ///
    /// # Errors
    ///
    /// [`FftError::LengthMismatch`] if `data` is not [`Fft::size`] long.
    pub fn transform_in_place(&self, data: &mut [Complex<T>]) -> Result<(), FftError> {
        if data.len() != self.size {
            return Err(FftError::LengthMismatch {
                expected: self.size,
                actual: data.len(),
            });
        }

        self.permute(data);
        self.butterflies(data);

        Ok(())
    }

    /// Widen a real signal into `dst` and transform it in place.
    ///
    /// This is the naive real transform: it runs a full complex FFT with the
    /// imaginary parts zeroed, which costs twice what a split-radix real
    /// transform would.
    ///
    /// # Errors
    ///
    /// [`FftError::LengthMismatch`] if either slice is not [`Fft::size`] long.
    pub fn transform_into(&self, signal: &[T], dst: &mut [Complex<T>]) -> Result<(), FftError> {
        if signal.len() != self.size {
            return Err(FftError::LengthMismatch {
                expected: self.size,
                actual: signal.len(),
            });
        }
        if dst.len() != self.size {
            return Err(FftError::LengthMismatch {
                expected: self.size,
                actual: dst.len(),
            });
        }

        for (slot, &sample) in dst.iter_mut().zip(signal) {
            *slot = Complex::new(sample, T::ZERO);
        }

        self.transform_in_place(dst)
    }

    /// Invert a spectrum in place, scaling by `1/n`.
    ///
    /// Implemented as conjugate, forward transform, conjugate and scale, so it
    /// reuses the same twiddles as the forward direction.
    ///
    /// # Errors
    ///
    /// [`FftError::LengthMismatch`] if `data` is not [`Fft::size`] long.
    pub fn inverse_in_place(&self, data: &mut [Complex<T>]) -> Result<(), FftError> {
        for value in data.iter_mut() {
            *value = value.conj();
        }

        self.transform_in_place(data)?;

        let n = T::from_usize(self.size);
        for value in data.iter_mut() {
            *value = value.conj() / n;
        }

        Ok(())
    }

    /// Transform a complex signal, allocating the output.
    ///
    /// Convenience over [`Fft::transform_in_place`] for callers not in a hot
    /// loop; a signal chain should own its buffer and use the in-place form.
    ///
    /// # Errors
    ///
    /// [`FftError::LengthMismatch`] if `signal` is not [`Fft::size`] long.
    pub fn transform(&self, signal: &[Complex<T>]) -> Result<Vec<Complex<T>>, FftError> {
        let mut data = signal.to_vec();
        self.transform_in_place(&mut data)?;

        Ok(data)
    }

    /// Transform a real signal, allocating the output.
    ///
    /// # Errors
    ///
    /// [`FftError::LengthMismatch`] if `signal` is not [`Fft::size`] long.
    pub fn transform_real(&self, signal: &[T]) -> Result<Vec<Complex<T>>, FftError> {
        let mut data = vec![Complex::new(T::ZERO, T::ZERO); self.size];
        self.transform_into(signal, &mut data)?;

        Ok(data)
    }

    /// `exp(-2*pi*i*k/n)` for `k` in `0..n/2`.
    ///
    /// Each factor comes from its own `sin_cos` rather than from repeatedly
    /// multiplying a step, whose relative error grows with `n` and shows up
    /// first at `f32`.
    fn twiddles(size: usize) -> Vec<Complex<T>> {
        let half = size / 2;
        let base = -(T::PI + T::PI) / T::from_usize(size);

        (0..half)
            .map(|k| {
                let (sin, cos) = (base * T::from_usize(k)).sin_cos();

                Complex::new(cos, sin)
            })
            .collect()
    }

    /// The bit-reversal permutation, built once per plan.
    ///
    /// Each index is derived from its predecessor by incrementing a reversed
    /// counter, so the table costs O(n) rather than the O(n log n) of
    /// reversing every index from scratch.
    fn bit_reversal(size: usize) -> Vec<usize> {
        let mut table = vec![0_usize; size];
        let mut reversed = 0_usize;

        for (index, slot) in table.iter_mut().enumerate() {
            *slot = reversed;

            // Increment `reversed` as if its bits ran the other way: carry
            // from the top down instead of from the bottom up.
            let mut bit = size >> 1;
            while bit != 0 && reversed & bit != 0 {
                reversed ^= bit;
                bit >>= 1;
            }
            reversed |= bit;

            debug_assert!(index < size);
        }

        table
    }

    /// Reorder `data` into bit-reversed order using the planned table.
    fn permute(&self, data: &mut [Complex<T>]) {
        for (index, &target) in self.bit_reversal.iter().enumerate() {
            if target > index {
                data.swap(index, target);
            }
        }
    }

    /// The log2(n) butterfly stages, in place, over bit-reversed input.
    fn butterflies(&self, data: &mut [Complex<T>]) {
        let n = data.len();
        let mut size = 2;

        while size <= n {
            let half = size / 2;
            let step = n / size;

            for block in (0..n).step_by(size) {
                for offset in 0..half {
                    let Some(&twiddle) = self.twiddles.get(offset * step) else {
                        continue;
                    };
                    let Some(&even) = data.get(block + offset) else {
                        continue;
                    };
                    let Some(&odd) = data.get(block + offset + half) else {
                        continue;
                    };
                    let odd = odd * twiddle;

                    if let Some(slot) = data.get_mut(block + offset) {
                        *slot = even + odd;
                    }
                    if let Some(slot) = data.get_mut(block + offset + half) {
                        *slot = even - odd;
                    }
                }
            }

            size *= 2;
        }
    }
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        reason = "the reference DFT and the test signal generator are written straight from the definition, and narrowing to f32 is the point of one of the tests"
    )]

    use super::*;

    /// The O(n^2) definition, used as the reference the fast path is checked
    /// against. Deliberately written straight from the formula.
    fn naive_dft(signal: &[Complex<f64>]) -> Vec<Complex<f64>> {
        let n = signal.len();
        let base = -2.0 * std::f64::consts::PI / n as f64;

        (0..n)
            .map(|k| {
                let mut sum = Complex::new(0.0, 0.0);
                for (index, &sample) in signal.iter().enumerate() {
                    let angle = base * (k * index) as f64;
                    let (sin, cos) = angle.sin_cos();

                    sum += sample * Complex::new(cos, sin);
                }

                sum
            })
            .collect()
    }

    /// A deterministic pseudo-random signal, so a failure reproduces.
    fn signal(n: usize) -> Vec<Complex<f64>> {
        let mut state = 0x2545_F491_4F6C_DD1D_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;

            (state >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
        };

        (0..n).map(|_| Complex::new(next(), next())).collect()
    }

    #[test]
    fn rejects_non_power_of_two() {
        assert_eq!(Fft::<f64>::new(6), Err(FftError::NotPowerOfTwo { size: 6 }));
        assert_eq!(Fft::<f64>::new(0), Err(FftError::NotPowerOfTwo { size: 0 }));
    }

    #[test]
    fn rejects_a_buffer_of_the_wrong_length() {
        let plan = Fft::<f64>::new(8).expect("8 is a power of two");
        let mut data = vec![Complex::new(0.0, 0.0); 4];

        assert_eq!(
            plan.transform_in_place(&mut data),
            Err(FftError::LengthMismatch {
                expected: 8,
                actual: 4
            })
        );
    }

    #[test]
    fn matches_the_naive_dft() {
        for bits in 1..=10 {
            let n = 1_usize << bits;
            let input = signal(n);
            let expected = naive_dft(&input);

            let plan = Fft::<f64>::new(n).expect("a power of two");
            let actual = plan.transform(&input).expect("matching length");

            for (bin, (a, b)) in expected.iter().zip(&actual).enumerate() {
                assert!((*a - *b).norm() < 1e-9, "n = {n}, bin {bin}: {a} != {b}");
            }
        }
    }

    #[test]
    fn matches_the_naive_dft_in_f32() {
        let n = 256;
        let input = signal(n);
        let expected = naive_dft(&input);

        let narrowed: Vec<Complex<f32>> = input
            .iter()
            .map(|z| Complex::new(z.re as f32, z.im as f32))
            .collect();

        let plan = Fft::<f32>::new(n).expect("a power of two");
        let actual = plan.transform(&narrowed).expect("matching length");

        for (bin, (a, b)) in expected.iter().zip(&actual).enumerate() {
            let widened = Complex::new(f64::from(b.re), f64::from(b.im));

            assert!((*a - widened).norm() < 1e-3, "bin {bin}: {a} != {widened}");
        }
    }

    #[test]
    fn round_trips_through_the_inverse() {
        let n = 512;
        let input = signal(n);

        let plan = Fft::<f64>::new(n).expect("a power of two");
        let mut data = input.clone();

        plan.transform_in_place(&mut data).expect("forward");
        plan.inverse_in_place(&mut data).expect("inverse");

        for (index, (a, b)) in input.iter().zip(&data).enumerate() {
            assert!((*a - *b).norm() < 1e-12, "sample {index}: {a} != {b}");
        }
    }

    #[test]
    fn preserves_energy() {
        let n = 256;
        let input = signal(n);

        let plan = Fft::<f64>::new(n).expect("a power of two");
        let spectrum = plan.transform(&input).expect("matching length");

        let time: f64 = input.iter().map(|z| z.norm_sqr()).sum();
        let frequency: f64 = spectrum.iter().map(|z| z.norm_sqr()).sum::<f64>() / n as f64;

        assert!(
            (time - frequency).abs() < 1e-9,
            "Parseval: {time} != {frequency}"
        );
    }

    #[test]
    fn is_linear() {
        let n = 64;
        let a = signal(n);
        let b: Vec<Complex<f64>> = signal(n)
            .iter()
            .map(|z| *z * Complex::new(2.0, 1.0))
            .collect();

        let plan = Fft::<f64>::new(n).expect("a power of two");

        let sum: Vec<Complex<f64>> = a.iter().zip(&b).map(|(x, y)| *x + *y).collect();
        let transformed_sum = plan.transform(&sum).expect("matching length");

        let sum_of_transforms: Vec<Complex<f64>> = plan
            .transform(&a)
            .expect("matching length")
            .iter()
            .zip(&plan.transform(&b).expect("matching length"))
            .map(|(x, y)| *x + *y)
            .collect();

        for (x, y) in transformed_sum.iter().zip(&sum_of_transforms) {
            assert!((*x - *y).norm() < 1e-9);
        }
    }

    #[test]
    fn an_impulse_has_a_flat_spectrum() {
        let n = 32;
        let plan = Fft::<f64>::new(n).expect("a power of two");

        let mut input = vec![Complex::new(0.0, 0.0); n];
        input[0] = Complex::new(1.0, 0.0);

        let spectrum = plan.transform(&input).expect("matching length");
        for bin in &spectrum {
            assert!((bin.norm() - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn a_sinusoid_lands_in_one_bin() {
        let n = 64;
        let k = 7;
        let plan = Fft::<f64>::new(n).expect("a power of two");

        let input: Vec<Complex<f64>> = (0..n)
            .map(|index| {
                let angle = 2.0 * std::f64::consts::PI * (k * index) as f64 / n as f64;
                let (sin, cos) = angle.sin_cos();

                Complex::new(cos, sin)
            })
            .collect();

        let spectrum = plan.transform(&input).expect("matching length");

        for (bin, value) in spectrum.iter().enumerate() {
            let expected = if bin == k { n as f64 } else { 0.0 };

            assert!(
                (value.norm() - expected).abs() < 1e-9,
                "bin {bin} held {value}"
            );
        }
    }

    #[test]
    fn real_and_complex_paths_agree() {
        let n = 128;
        let real: Vec<f64> = signal(n).iter().map(|z| z.re).collect();
        let widened: Vec<Complex<f64>> = real.iter().map(|&x| Complex::new(x, 0.0)).collect();

        let plan = Fft::<f64>::new(n).expect("a power of two");

        let from_real = plan.transform_real(&real).expect("matching length");
        let from_complex = plan.transform(&widened).expect("matching length");

        for (a, b) in from_real.iter().zip(&from_complex) {
            assert!((*a - *b).norm() < 1e-12);
        }
    }
}
