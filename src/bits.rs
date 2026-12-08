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
/// `base.powi(n)`, which the optimizer may instead fold with the compiling host's `pow`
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

    /// pow2 against the products of halves and doubles that reach each exponent, every e from -1074 to 1023; ilog2
    /// of 2^e, of the f64 below and above it, and of a subnormal; powi against the products one by one for powers of
    /// two, where both are exact, and against 3^n written out. Control: an ilog2 that rounds a significand of
    /// 2 - 2^-52 up to the next power, as floor(log2 a) by a rounded log2 can, fails the case below a power of two.
    #[test]
    fn powers_and_exponents_from_bits() {
        let mut p = 1.0f64;
        for e in 0..=1023 {
            assert_eq!(pow2(e), p, "2^{e}");
            p *= 2.0;
        }
        let mut p = 1.0f64;
        for e in (-1074..=0).rev() {
            assert_eq!(pow2(e), p, "2^{e}");
            p *= 0.5;
        }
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
