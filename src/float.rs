//! The floating-point abstraction the transform is generic over.
//!
//! Only `f32` and `f64` implement [`Float`], and the trait is sealed so that
//! stays true: every method here maps onto a single hardware instruction or a
//! libm call, and a third implementation would silently change the numerical
//! guarantees the tests assert.

use std::fmt::{Debug, Display};
use std::ops::{
    Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Rem, RemAssign, Sub, SubAssign,
};

mod sealed {
    pub trait Sealed {}

    impl Sealed for f32 {}
    impl Sealed for f64 {}
}

/// A real scalar the transform can run on.
///
/// Pick `f32` on a signal chain fed by an 8- or 12-bit ADC: it halves the
/// memory traffic and doubles the SIMD lane count, and the extra precision of
/// `f64` is well below the noise floor of the samples.
pub trait Float:
    sealed::Sealed
    + Copy
    + Debug
    + Display
    + PartialEq
    + PartialOrd
    + Add<Output = Self>
    + AddAssign
    + Sub<Output = Self>
    + SubAssign
    + Mul<Output = Self>
    + MulAssign
    + Div<Output = Self>
    + DivAssign
    + Rem<Output = Self>
    + RemAssign
    + Neg<Output = Self>
{
    /// The additive identity.
    const ZERO: Self;
    /// The multiplicative identity.
    const ONE: Self;
    /// Archimedes' constant.
    const PI: Self;

    /// Widen a count to this type.
    ///
    /// Used for the transform length and for bin indices, both of which are
    /// far below the exact-integer range of either type at the sizes an FFT
    /// is run at.
    fn from_usize(value: usize) -> Self;

    /// Sine and cosine of the same angle, in one call.
    fn sin_cos(self) -> (Self, Self);

    /// Hyperbolic sine.
    #[must_use]
    fn sinh(self) -> Self;

    /// Hyperbolic cosine.
    #[must_use]
    fn cosh(self) -> Self;

    /// The length of the hypotenuse, without intermediate overflow.
    #[must_use]
    fn hypot(self, other: Self) -> Self;

    /// Fused multiply-add: `self * a + b` with a single rounding.
    #[must_use]
    fn mul_add(self, a: Self, b: Self) -> Self;

    /// `self * a + b`, fused only where the target can fuse it.
    ///
    /// [`Float::mul_add`] lowers to one instruction on a target with FMA and
    /// to a libm call on one without, and that call dominates the butterfly
    /// loop: on baseline x86-64 the transform measured three times slower than
    /// the same code built with `-C target-cpu=native`. So the fusion is
    /// selected at compile time, and a caller who wants the extra accuracy
    /// unconditionally can still reach for `mul_add` directly.
    #[must_use]
    #[inline]
    fn fast_mul_add(self, a: Self, b: Self) -> Self {
        #[cfg(any(target_feature = "fma", target_arch = "aarch64"))]
        {
            self.mul_add(a, b)
        }

        #[cfg(not(any(target_feature = "fma", target_arch = "aarch64")))]
        {
            self * a + b
        }
    }
}

/// Implement [`Float`] by forwarding to the inherent methods of the primitive.
macro_rules! impl_float {
    ($ty:ty, $pi:path) => {
        impl Float for $ty {
            const ZERO: Self = 0.0;
            const ONE: Self = 1.0;
            const PI: Self = $pi;

            #[inline]
            #[expect(
                clippy::cast_precision_loss,
                reason = "transform lengths and bin indices are far below 2^24, the point where f32 stops being exact"
            )]
            fn from_usize(value: usize) -> Self {
                value as Self
            }

            #[inline]
            fn sin_cos(self) -> (Self, Self) {
                Self::sin_cos(self)
            }

            #[inline]
            fn sinh(self) -> Self {
                Self::sinh(self)
            }

            #[inline]
            fn cosh(self) -> Self {
                Self::cosh(self)
            }

            #[inline]
            fn hypot(self, other: Self) -> Self {
                Self::hypot(self, other)
            }

            #[inline]
            fn mul_add(self, a: Self, b: Self) -> Self {
                Self::mul_add(self, a, b)
            }
        }
    };
}

impl_float!(f32, std::f32::consts::PI);
impl_float!(f64, std::f64::consts::PI);
