/*
* A complex number can be visually represented as a pair of numbers (a, b)
* forming a vector on a diagram called an Argand diagram, representing the
* complex plane. Re is the real axis, Im is the imaginary axis, and i is the
* "imaginary unit", that satisfies i2 = −1.
*
* Definition and Usage:
* A complex number is an expression of the form a + bi, where a and b are real
* numbers, and i is an abstract symbol, the so-called imaginary unit, whose
* meaning will be explained further below. For example, 2 + 3i is a complex
* number.
*
* For a complex number a + bi, the real number a is called its real part, and
* the real number b (not the complex number bi) is its imaginary part. The real
* part of a complex number z is denoted Re(z), the imaginary part is Im(z) for
* example, Re(2 + 3i) = 2, Im(2 + 3i) = 3.
*
* A complex number z can be identified with the ordered pair of real numbers
* (Re (z),Im (z)), which may be interpreted as coordinates of a point in a
* Euclidean plane with standard coordinates, which is then called the complex
* plane or Argand diagram,[6][a].[7] The horizontal axis is generally used to
* display the real part, with increasing values to the right, and the imaginary
* part marks the vertical axis, with increasing values upwards.
*
* A real number a can be regarded as a complex number a + 0i, whose imaginary
* part is 0. A purely imaginary number bi is a complex number 0 + bi, whose real
* part is zero. It is common to write a + 0i = a, 0 + bi = bi, and
* a + (−b)i = a − bi; for example, 3 + (−4)i = 3 − 4i.
*
* Addition and Subtraction:
* Two complex numbers a = x + yi and b = u + vi are added by separately adding
* their real and imaginary parts. That is to say:
*   a + b = (x + yi) + (u + vi) = (x + u) + (y + v)i.
* Similarly, subtraction can be performed as:
*   a - b = (x + yi) - (u + vi) = (x - u) + (y - v)i.
*
* The addition can be geometrically visualized as follows: the sum of two
* complex numbers a and b, interpreted as points in the complex plane, is the
* point obtained by building a parallelogram from the three vertices O, and the
* points of the arrows labeled a and b (provided that they are not on a line).
* Equivalently, calling these points A, B, respectively and the fourth point of
* the parallelogram X the triangles OAB and XBA are congruent.
*
* Multiplication:
* The product of two complex numbers is computed as follows:
*   (a + bi) * (c + di) = ac − bd + (ad + bc)i.
* For example,
*   (3 + 2i)(4 − i) = 3 * 4 − (2 * (−1)) + (3 * (−1) + 2 * 4) i = 14 + 5i.
* In particular, this includes as a special case the fundamental formula
*   i^2 = i * i = −1.
* This formula distinguishes the complex number i from any real number, since
* the square of any (negative or positive) real number is always a non-negative
* real number.
*
* With this definition of multiplication and addition, familiar rules for the
* arithmetic of rational or real numbers continue to hold for complex numbers.
* More precisely, the distributive property, the commutative properties
* (of addition and multiplication) hold. Therefore, the complex numbers form an
* algebraic structure known as a field, the same way as the rational or real
* numbers do.
*/

use std::{
    fmt::Display,
    ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Rem, RemAssign, Sub, SubAssign},
};

use crate::float::Float;

#[expect(
    clippy::derive_partial_eq_without_eq,
    reason = "the only inhabitants are f32 and f64, and neither is Eq"
)]
#[derive(Debug, PartialEq, Clone, Copy, Default)]
#[repr(C)]
pub struct Complex<T> {
    pub re: T,
    pub im: T,
}

impl<T: Float> Complex<T> {
    #[must_use]
    #[inline]
    pub const fn new(re: T, im: T) -> Self {
        Self { re, im }
    }

    #[must_use]
    #[inline]
    pub const fn i() -> Self {
        Self::new(T::ZERO, T::ONE)
    }

    #[must_use]
    #[inline]
    pub fn sin(self) -> Self {
        let (sin_re, cos_re) = self.re.sin_cos();

        Self::new(sin_re * self.im.cosh(), cos_re * self.im.sinh())
    }

    #[must_use]
    #[inline]
    pub fn cos(self) -> Self {
        let (sin_re, cos_re) = self.re.sin_cos();

        Self::new(cos_re * self.im.cosh(), -sin_re * self.im.sinh())
    }

    #[must_use]
    #[inline]
    pub fn from_polar(r: T, theta: T) -> Self {
        let (sin, cos) = theta.sin_cos();

        Self::new(r * cos, r * sin)
    }

    /// The magnitude, `sqrt(re^2 + im^2)`.
    ///
    /// Prefer [`Complex::norm_sqr`] when the result is only compared or
    /// squared again, as a power spectrum does: this pays a square root per
    /// call that the caller then throws away.
    #[must_use]
    #[inline]
    pub fn norm(self) -> T {
        self.re.hypot(self.im)
    }

    /// The squared magnitude, `re^2 + im^2`.
    ///
    /// This is the power of a bin, so it is what a periodogram wants.
    #[must_use]
    #[inline]
    pub fn norm_sqr(self) -> T {
        self.re.fast_mul_add(self.re, self.im * self.im)
    }

    /// The complex conjugate, `re - im*i`.
    #[must_use]
    #[inline]
    pub fn conj(self) -> Self {
        Self::new(self.re, -self.im)
    }
}

impl<T: Float> Add for Complex<T> {
    type Output = Self;

    /// a + b = (x + yi) + (u + vi) = (x + u) + (y + v)i
    #[inline]
    fn add(self, rhs: Self) -> Self::Output {
        Self::Output::new(self.re + rhs.re, self.im + rhs.im)
    }
}

impl<T: Float> AddAssign for Complex<T> {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl<T: Float> Sub for Complex<T> {
    type Output = Self;

    /// a - b = (x + yi) - (u + vi) = (x - u) + (y - v)i
    #[inline]
    fn sub(self, rhs: Self) -> Self::Output {
        Self::Output::new(self.re - rhs.re, self.im - rhs.im)
    }
}

impl<T: Float> SubAssign for Complex<T> {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl<T: Float> Mul for Complex<T> {
    type Output = Self;

    /// (a + bi) * (c + di) = ac − bd + (ad + bc)i
    #[inline]
    fn mul(self, rhs: Self) -> Self::Output {
        let re = self.re.fast_mul_add(rhs.re, -(self.im * rhs.im));
        let im = self.re.fast_mul_add(rhs.im, self.im * rhs.re);

        Self::Output::new(re, im)
    }
}

impl<T: Float> MulAssign for Complex<T> {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl<T: Float> Neg for Complex<T> {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self::Output {
        Self::Output::new(-self.re, -self.im)
    }
}

impl<T: Float> Div<T> for Complex<T> {
    type Output = Self;

    #[inline]
    fn div(self, rhs: T) -> Self::Output {
        Self::Output::new(self.re / rhs, self.im / rhs)
    }
}

impl<T: Float> DivAssign<T> for Complex<T> {
    #[inline]
    fn div_assign(&mut self, rhs: T) {
        *self = *self / rhs;
    }
}

impl<T: Float> Rem<T> for Complex<T> {
    type Output = Self;

    #[inline]
    fn rem(self, rhs: T) -> Self::Output {
        Self::Output::new(self.re % rhs, self.im % rhs)
    }
}

impl<T: Float> RemAssign<T> for Complex<T> {
    #[inline]
    fn rem_assign(&mut self, rhs: T) {
        *self = *self % rhs;
    }
}

impl<T: Float> Display for Complex<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.im == T::ZERO {
            return write!(f, "{}", self.re);
        }

        if self.re == T::ZERO {
            return write!(f, "{}i", self.im);
        }

        if self.im > T::ZERO {
            write!(f, "{} + {}i", self.re, self.im)
        } else {
            write!(f, "{} - {}i", self.re, -self.im)
        }
    }
}

#[cfg(feature = "num-complex")]
impl<T: Float> From<num_complex::Complex<T>> for Complex<T> {
    #[inline]
    fn from(value: num_complex::Complex<T>) -> Self {
        Self::new(value.re, value.im)
    }
}

#[cfg(feature = "num-complex")]
impl<T: Float> From<Complex<T>> for num_complex::Complex<T> {
    #[inline]
    fn from(value: Complex<T>) -> Self {
        Self::new(value.re, value.im)
    }
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::suboptimal_flops,
        reason = "the assertions state the identity being checked, not the fastest way to compute it"
    )]

    use std::f64::consts::PI;

    use super::*;

    const fn setup() -> (Complex<f64>, Complex<f64>) {
        let a = Complex::new(5.0, 3.0);
        let b = Complex::new(2.0, 7.0);

        (a, b)
    }

    #[test]
    fn complex_add() {
        let (a, b) = setup();

        let expected = Complex::new(7.0, 10.0);
        let actual = a + b;

        assert_eq!(expected, actual);
    }

    #[test]
    fn complex_sub() {
        let (a, b) = setup();

        let expected = Complex::new(3.0, -4.0);
        let actual = a - b;

        assert_eq!(expected, actual);
    }

    #[test]
    fn complex_mul() {
        let (a, b) = setup();

        let expected = Complex::new(-11.0, 41.0);
        let actual = a * b;

        assert_eq!(expected, actual);
    }

    #[test]
    fn complex_div() {
        let (a, _) = setup();
        let b = 2.0;

        let expected = Complex::new(2.5, 1.5);
        let actual = a / b;

        assert_eq!(expected, actual);
    }

    #[test]
    fn complex_mod() {
        let (a, _) = setup();
        let b = 2.0;

        let expected = Complex::new(1.0, 1.0);
        let actual = a % b;

        assert_eq!(expected, actual);
    }

    #[test]
    fn complex_conj() {
        let (a, _) = setup();

        assert_eq!(a.conj(), Complex::new(5.0, -3.0));
        assert_eq!(a.conj().conj(), a);
    }

    #[test]
    fn norm_sqr_is_norm_squared() {
        let (a, _) = setup();

        assert!((a.norm_sqr() - a.norm() * a.norm()).abs() < 1e-10);
        assert!((a.norm_sqr() - 34.0).abs() < 1e-10);
    }

    #[test]
    fn display_complex() {
        let (a, _) = setup();

        let expected = "5 + 3i".to_string();
        let actual = a.to_string();

        assert_eq!(expected, actual);
    }

    #[test]
    fn display_complex_f32() {
        let a: Complex<f32> = Complex::new(0.0, -2.5);

        assert_eq!(a.to_string(), "-2.5i");
    }

    #[test]
    fn confirm_eulers_identity() {
        const EPSILON: f64 = 1e-10;

        let one = Complex::new(1.0, 0.0);
        let identity = Complex::new(PI.cos(), PI.sin()) + one;

        let expected = Complex::new(0.0, 0.0).re;
        let actual = identity.re;

        // e^i*pi + 1 = 0
        assert!((expected - actual).abs() < EPSILON);
    }
}
