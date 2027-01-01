//! Autonomous systems whose closed orbits and periods are known in closed form, for `multishoot::flow` and
//! `multishoot::orbit`.
use multishoot::flow::Flow;
use multishoot::lane::DV;
use multishoot::multidouble::native::DDotAcc;
use multishoot::periodic::{sin_cos_pi, PI};
use multishoot::plane::{Complex, Real};
use multishoot::DD;

/// an f64 exactly
pub fn f(x: f64) -> DD {
    DD::from_f64(x)
}

/// the fraction n / d in double-double
pub fn q(n: f64, d: f64) -> DD {
    f(n) / f(d)
}

/// r' = r (1 - r^2), theta' = 1 / (1 + 0.4 cos 2 theta) in the plane: the orbit r = 1 returns as its negative after pi
pub struct Circle;

impl Flow for Circle {
    /// x, y, 1 - r^2, theta', cos 2 theta, 1 / r^2
    type Stage = [DD; 6];
    fn len(&self) -> usize {
        2
    }
    fn rhs(&self, u: &[DD]) -> (Vec<DD>, [DD; 6]) {
        let (x, y) = (u[0], u[1]);
        let r2 = x * x + y * y;
        let (s, inv) = (DD::ONE - r2, DD::ONE / r2);
        let c = (x * x - y * y) * inv;
        let w = DD::ONE / (DD::ONE + q(2.0, 5.0) * c);
        (vec![x * s - w * y, y * s + w * x], [x, y, s, w, c, inv])
    }
    fn tangent(&self, at: &[DD; 6], z: &[DV], w: usize, out: &mut [DV]) {
        let [x, y, s, turn, c, inv] = at.map(DV::splat);
        let e = DV::splat(q(2.0, 5.0));
        for v in 0..w {
            let (dx, dy) = (z[v], z[w + v]);
            let (xx, yy) = ((x * dx).mul_pwr2(2.0), (y * dy).mul_pwr2(2.0));
            let dc = (xx - yy - c * (xx + yy)) * inv;
            let (ds, dw) = (-(xx + yy), -(turn * turn * e * dc));
            out[v] = dx * s + x * ds - dw * y - turn * dy;
            out[w + v] = dy * s + y * ds + dw * x + turn * dx;
        }
    }
}

/// A_t = A + nu (1 + ib) A_xx - (1 + ic) |A|^2 A on m points of a ring with the spectral derivative: the wave of
/// [`Ring::wave`] returns as its negative after pi / |Omega|, Omega = c (1 - nu) + b nu
pub struct Ring {
    pub m: usize,
    pub nu: DD,
    pub b: f64,
    pub c: f64,
    d2: Vec<DD>,
}

impl Ring {
    /// nu = 0.2, b = 1, c = 2, where the wave is stable and Omega = 1.8
    pub fn new(m: usize) -> Self {
        Self::with(m, q(1.0, 5.0), 1.0, 2.0)
    }
    pub fn with(m: usize, nu: DD, b: f64, c: f64) -> Self {
        let entry = |d: usize| {
            let h = (m / 2) as i64;
            let s = (1 - h..=h).fold(DD::ZERO, |s, k| {
                s - sin_cos_pi((2 * k * d as i64) % (2 * m as i64), m as i64).1 * f((k * k) as f64)
            });
            s * nu / f(m as f64)
        };
        let e: Vec<DD> = (0..m).map(entry).collect();
        Ring {
            m,
            nu,
            b,
            c,
            d2: (0..m * m).map(|p| e[(p / m).abs_diff(p % m)]).collect(),
        }
    }
    /// the wave's angular speed, c (1 - nu) + b nu
    pub fn omega(&self) -> DD {
        f(self.c) * (DD::ONE - self.nu) + f(self.b) * self.nu
    }
    pub fn half_period(&self) -> DD {
        let o = self.omega();
        PI / if o.hi < 0.0 { -o } else { o }
    }
    /// the wave after j of `count` parts of the half period
    pub fn wave_at(&self, j: usize, count: usize) -> Vec<DD> {
        let u = Self::wave_of(self.m, self.nu, 1.0);
        let (s, c) = sin_cos_pi(j as i64, count as i64);
        let s = if self.omega().hi < 0.0 { s } else { -s };
        let (a, b) = u.split_at(self.m);
        let re = a.iter().zip(b).map(|(&a, &b)| a * c - b * s);
        re.chain(a.iter().zip(b).map(|(&a, &b)| a * s + b * c)).collect()
    }
    /// The 2 m multipliers of the wave over half its period, closed by the sign, the largest first. A disturbance
    /// a_k e^(ikx) in the wave's frame is tied to the one at -k alone, by the matrix
    ///
    /// ```text
    /// [ L(1 + k)      -(1 + ic) R^2    ]    L(w) = 1 - nu (1 + ib) w^2 + i Omega - 2 (1 + ic) R^2
    /// [ -(1 - ic) R^2  conj(L(1 - k))  ]
    /// ```
    ///
    /// with the wave numbers taken within those of the grid: they are e^(sigma T) of its eigenvalues sigma.
    pub fn multipliers(&self) -> Vec<Complex<DD>> {
        let (r2, time, h) = (DD::ONE - self.nu, self.half_period(), (self.m / 2) as i64);
        let l = |w: i64| {
            let w = (w + h - 1).rem_euclid(self.m as i64) - (h - 1);
            let d = self.nu * f((w * w) as f64);
            Complex::new(
                DD::ONE - d - f(2.0) * r2,
                self.omega() - f(self.b) * d - f(2.0 * self.c) * r2,
            )
        };
        let half = Complex::new(f(0.5), DD::ZERO);
        let off = Complex::new(r2 * r2 * (DD::ONE + f(self.c) * f(self.c)), DD::ZERO);
        let mut all: Vec<Complex<DD>> = (0..self.m as i64)
            .flat_map(|k| {
                let (a, d) = (l(1 + k), l(1 - k).conj());
                let (mean, diff) = ((a + d) * half, (a - d) * half);
                let root = (diff * diff + off).sqrt();
                [mean + root, mean - root].map(|s| {
                    let (size, (sin, cos)) = ((s.re * time).exp(), (s.im * time).sin_cos());
                    Complex::new(size * cos, size * sin)
                })
            })
            .collect();
        all.sort_by(|a, b| b.abs2().re.hi.total_cmp(&a.abs2().re.hi));
        all
    }
    /// the wave at t = 0 for nu = 0.2, times a
    pub fn wave(m: usize, a: f64) -> Vec<DD> {
        Self::wave_of(m, q(1.0, 5.0), a)
    }
    pub fn wave_of(m: usize, nu: DD, a: f64) -> Vec<DD> {
        let r = (DD::ONE - nu).sqrt() * f(a);
        let (s, c): (Vec<DD>, Vec<DD>) = (0..m as i64).map(|j| sin_cos_pi(2 * j, m as i64)).unzip();
        c.into_iter().chain(s).map(|v| v * r).collect()
    }
}

impl Flow for Ring {
    type Stage = Vec<DD>;
    fn len(&self) -> usize {
        2 * self.m
    }
    fn rhs(&self, u: &[DD]) -> (Vec<DD>, Vec<DD>) {
        let m = self.m;
        let (a, b) = u.split_at(m);
        let dd = |v: &[DD], i: usize| {
            (0..m)
                .fold(multishoot::multidouble::dd::DdAcc::zero(), |s, j| {
                    s.add_prod(self.d2[i * m + j], v[j])
                })
                .finish()
        };
        let mut out = vec![DD::ZERO; 2 * m];
        for i in 0..m {
            let (la, lb) = (dd(a, i), dd(b, i));
            let n = a[i] * a[i] + b[i] * b[i];
            out[i] = a[i] + la - lb.mul_f(self.b) - n * (a[i] - b[i].mul_f(self.c));
            out[m + i] = b[i] + lb + la.mul_f(self.b) - n * (b[i] + a[i].mul_f(self.c));
        }
        (out, u.to_vec())
    }
    fn tangent(&self, u: &Vec<DD>, z: &[DV], w: usize, out: &mut [DV]) {
        let m = self.m;
        for v in 0..w {
            let dd = |from: usize, i: usize| {
                (0..m)
                    .fold(DDotAcc::zero(), |s, j| {
                        s.add_prod(DV::splat(self.d2[i * m + j]), z[(from + j) * w + v])
                    })
                    .finish()
            };
            for i in 0..m {
                let (a, b) = (DV::splat(u[i]), DV::splat(u[m + i]));
                let (da, db) = (z[i * w + v], z[(m + i) * w + v]);
                let (la, lb) = (dd(0, i), dd(m, i));
                let (n, dn) = (a * a + b * b, (a * da + b * db).mul_pwr2(2.0));
                out[i * w + v] = da + la - lb.mul_f(self.b) - dn * (a - b.mul_f(self.c)) - n * (da - db.mul_f(self.c));
                out[(m + i) * w + v] =
                    db + lb + la.mul_f(self.b) - dn * (b + a.mul_f(self.c)) - n * (db + da.mul_f(self.c));
            }
        }
    }
}
