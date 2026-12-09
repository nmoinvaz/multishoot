//! Powers of two and binary exponents taken from an f64's bits, so that no scale the engine picks depends on the
//! platform's libm or on how the compiler evaluates `f64::powi`.

/// 2^e, exact for -1074 <= e <= 1023
pub(crate) const fn pow2(e: i32) -> f64 {
    if e >= -1022 {
        f64::from_bits(((e + 1023) as u64) << 52)
    } else {
        f64::from_bits(1u64 << (e + 1074))
    }
}

/// floor(log2 a) for finite a > 0, from the exponent bits (a subnormal a scaled up by 2^64 first)
pub(crate) fn ilog2(a: f64) -> i32 {
    let (a, off) = if a < f64::MIN_POSITIVE {
        (a * pow2(64), -64)
    } else {
        (a, 0)
    };
    ((a.to_bits() >> 52) & 0x7ff) as i32 - 1023 + off
}

/// base^n by binary powering, the products in the order of compiler-rt's `__powidf2`: the run-time bits of
/// `base.powi(n)` where that calls `__powidf2`, and the same bits on every target. The optimizer may fold `powi` with
/// the compiling host's `pow`, and on MSVC the run-time `f64::powi` is not `__powidf2`.
pub(crate) fn powi(mut base: f64, mut n: u32) -> f64 {
    let mut r = 1.0;
    loop {
        if n & 1 == 1 {
            r *= base;
        }
        n /= 2;
        if n == 0 {
            return r;
        }
        base *= base;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// the first e from -1074 to 1023 where f(e) differs from the product of doubles or halves that reaches 2^e
    fn pow2_mismatch(f: impl Fn(i32) -> f64) -> Option<i32> {
        let mut p = 1.0f64;
        for e in 0..=1023 {
            if f(e) != p {
                return Some(e);
            }
            p *= 2.0;
        }
        let mut p = 1.0f64;
        for e in (-1074..=0).rev() {
            if f(e) != p {
                return Some(e);
            }
            p *= 0.5;
        }
        None
    }

    /// the first (base, n) where f(base, n) differs from the run-time `f64::powi`, over bases from 1 to 2 whose powers
    /// round and n up to 64, where the order of the products decides the last bits
    fn powi_mismatch(f: impl Fn(f64, u32) -> f64) -> Option<(f64, u32)> {
        for i in 1..=64 {
            let base = 1.0 + i as f64 / 67.0;
            for n in 0..=64u32 {
                let want = std::hint::black_box(base).powi(std::hint::black_box(n as i32));
                if f(base, n) != want {
                    return Some((base, n));
                }
            }
        }
        None
    }

    /// pow2 against the products of halves and doubles that reach each exponent, every e from -1074 to 1023; ilog2 of
    /// 2^e, of the f64 below and above it, and of a subnormal; powi against the products one by one for powers of two,
    /// where both are exact, against 3^n written out and against the run-time `f64::powi` (but on MSVC, where it is not
    /// `__powidf2`). Controls: a pow2 without its subnormal branch fails the products below 2^-1022; an ilog2 that
    /// rounds a significand of 2 - 2^-52 up to the next power, as floor(log2 a) by a rounded log2 can, fails the case
    /// below a power of two; a powi that multiplies the base in n times, left to right, fails the run-time powi.
    #[test]
    fn powers_and_exponents_from_bits() {
        assert_eq!(pow2_mismatch(pow2), None);
        assert_eq!(
            pow2_mismatch(|e| f64::from_bits(((e + 1023).max(0) as u64) << 52)),
            Some(-1023),
            "control: the pow2 without subnormals was not caught"
        );
        for e in -1074..=1023 {
            let x = pow2(e);
            assert_eq!(ilog2(x), e);
            // above 2^-1074 the next f64 is 2^-1073
            if e > -1074 {
                assert_eq!(ilog2(x.next_up()), e);
                assert_eq!(ilog2(x.next_down()), e - 1);
            }
        }
        assert_eq!(ilog2(f64::MAX), 1023);
        assert_eq!(ilog2(3.0 * pow2(-1074)), -1073);
        for n in 0..=60u32 {
            assert_eq!(powi(2.0, n), pow2(n as i32));
            assert_eq!(powi(0.5, n), pow2(-(n as i32)));
        }
        assert_eq!(powi(3.0, 5), 243.0);
        assert_eq!(powi(-3.0, 3), -27.0);
        assert_eq!(powi(7.0, 0), 1.0);
        // on MSVC the run-time f64::powi is not __powidf2 (it rounded (68/67)^4 to nearest, where the products land
        // one ulp below), so there it is no reference for the products' order
        if !cfg!(target_env = "msvc") {
            assert_eq!(powi_mismatch(powi), None);
        }
        assert!(
            powi_mismatch(|b, n| (0..n).fold(1.0, |r, _| r * b)).is_some(),
            "control: the powi by products left to right was not caught"
        );
        let rounded_up = |a: f64| {
            let e = ilog2(a);
            if a / pow2(e) >= 2.0 - pow2(-52) {
                e + 1
            } else {
                e
            }
        };
        assert_ne!(
            rounded_up(pow2(10).next_down()),
            9,
            "control: the rounded-up exponent was not caught"
        );
    }
}
