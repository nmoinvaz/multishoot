//! Closed orbits of a system y' = f(y) given as Python functions, and the growth of disturbances around them
use crate::flow::{options, Functions};
use crate::{number, vector, whole};
use multishoot::flow::{StepOpts, Steps};
use multishoot::multisolver::newton::NewtonOpts;
use multishoot::orbit::{ClosedOrbit, Closing, MultiplierOpts, Orbit, OrbitOpts, OrbitReport, Uniform};
use multishoot::DD;
use numpy::PyArray2;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// A closed orbit, or the last iterate of a solve that did not find one
#[pyclass(frozen, module = "multishoot")]
struct Closed {
    pieces: Uniform<Functions>,
    opts: StepOpts,
    steps: Vec<Steps>,
    at: Orbit,
    report: OrbitReport,
}

/// The factor by which a small disturbance grows once around an orbit
#[pyclass(frozen, get_all, module = "multishoot")]
#[derive(Clone)]
struct Multiplier {
    /// as pairs (hi, lo)
    re: (f64, f64),
    im: (f64, f64),
    /// its growth rate ln|mu| over the time of the orbit
    rate: (f64, f64),
    residual: f64,
    /// its change in the last turn
    change: f64,
    /// whether the residual and the change are at most the tolerance
    settled: bool,
}

/// The largest multipliers of an orbit
#[pyclass(frozen, get_all, module = "multishoot")]
struct Multipliers {
    /// the largest modulus first
    values: Vec<Multiplier>,
    /// whether each has settled
    converged: bool,
    turns: usize,
    /// the distance of the nearest one from 1, which an exact orbit has: its error. None when those found do not reach
    /// down to 1.
    neutral: Option<f64>,
}

/// How far an orbit's time moves for a residual of 2-norm 1
#[pyclass(frozen, get_all, module = "multishoot")]
struct Drift {
    /// for a residual along each of the weakest directions, weakest first
    along: Vec<f64>,
    /// for the worst residual at right angles to these
    rest: f64,
    /// for the worst residual of all
    most: f64,
    /// the singular values of these directions
    sigma: Vec<f64>,
}

impl Closed {
    /// the pieces for a run of its own
    fn pieces(&self, py: Python<'_>) -> Uniform<Functions> {
        Uniform {
            flow: self.pieces.flow.again(py),
            count: self.pieces.count,
            closing: self.pieces.closing,
        }
    }
}

fn pair(x: DD) -> (f64, f64) {
    (x.hi, x.lo)
}

#[pymethods]
impl Closed {
    /// y at the starts of the pieces, each of shape (2, n)
    #[getter]
    fn starts<'py>(&self, py: Python<'py>) -> Vec<Bound<'py, PyArray2<f64>>> {
        self.at.starts.iter().map(|u| whole(py, u)).collect()
    }
    /// the time after which the orbit closes, as (hi, lo): the period, or half of it with closing="negative"
    #[getter]
    fn time(&self) -> (f64, f64) {
        pair(self.at.time)
    }
    #[getter]
    fn converged(&self) -> bool {
        self.report.converged
    }
    /// whether the solve ended at the floor of double-double, above its tolerance
    #[getter]
    fn at_floor(&self) -> bool {
        self.report.at_floor
    }
    /// whether the solution is a point at rest and no orbit
    #[getter]
    fn at_rest(&self) -> bool {
        self.report.at_rest
    }
    /// the size of Newton's correction left at the solution
    #[getter]
    fn correction(&self) -> f64 {
        self.report.correction
    }
    /// the largest error of a time step over what the tolerances allow
    #[getter]
    fn step_error(&self) -> f64 {
        self.report.step_error
    }
    /// the time steps of all pieces
    #[getter]
    fn steps(&self) -> usize {
        self.report.steps
    }
    /// the Newton matrices formed
    #[getter]
    fn matrices(&self) -> usize {
        self.report.matrices
    }

    /// The `count` largest factors by which small disturbances grow once around the orbit, its Floquet multipliers
    #[pyo3(signature = (count, *, extra=8, turns=60, tol=1e-20))]
    fn multipliers(&self, py: Python<'_>, count: usize, extra: usize, turns: usize, tol: f64) -> PyResult<Multipliers> {
        let opts = MultiplierOpts { extra, turns, tol };
        let pieces = self.pieces(py);
        let m = py.detach(|| {
            let mut o = ClosedOrbit::new(&pieces, &self.at, self.opts)?;
            o.hold_steps(self.steps.clone());
            o.multipliers(&self.at, count, &opts)
        });
        let m = pieces.flow.finish(m)?;
        let values = m.values.iter().map(|v| Multiplier {
            re: pair(v.re),
            im: pair(v.im),
            rate: pair(v.rate(self.at.time)),
            residual: v.residual,
            change: v.change,
            settled: v.settled,
        });
        Ok(Multipliers {
            values: values.collect(),
            converged: m.converged,
            turns: m.turns,
            neutral: m.neutral,
        })
    }

    /// How far the time moves for a residual of 2-norm 1, to first order: for a residual along each of the `count`
    /// weakest directions of the equations, and for the worst one. The residual left times `most` bounds the time's
    /// error, often by far: it is for the worst residual, not for the actual one.
    #[pyo3(signature = (count=3))]
    fn time_drift(&self, py: Python<'_>, count: usize) -> PyResult<Drift> {
        let pieces = self.pieces(py);
        let d = py.detach(|| {
            let mut o = ClosedOrbit::new(&pieces, &self.at, self.opts)?;
            o.hold_steps(self.steps.clone());
            o.time_drift(&self.at, count)
        });
        let (d, pairs) = pieces.flow.finish(d)?;
        Ok(Drift {
            along: d.along,
            rest: d.rest,
            most: d.most,
            sigma: pairs.sigma.iter().map(|s| s.hi).collect(),
        })
    }

    fn __repr__(&self) -> String {
        let (r, yes) = (&self.report, |b: bool| if b { "True" } else { "False" });
        let t = self.at.time.hi;
        format!(
            "Closed(converged={}, time={t}, correction={:.1e})",
            yes(r.converged),
            r.correction
        )
    }
}

/// Find a closed orbit of y' = f(y) and its unknown time by multiple shooting in double-double.
///
/// starts holds y at the starts of equal pieces of the orbit, a guess, each of shape (2, n) or (n,), and time a guess of
/// the whole time. rhs and jacobian are as in evolve. closing="negative" is for an orbit that returns as -y, with the
/// time half the period. A time counts as found only when starts on both sides of it return to it.
#[pyfunction]
#[pyo3(signature = (rhs, jacobian, starts, time, *, closing="same", rtol=1e-12, atol=1e-14, stable=5.0, first=0.01,
    max_steps=20000, tol=1e-26, tol_dz=1e-24, hold=1e-4, rounds=30))]
#[allow(clippy::too_many_arguments)]
fn closed_orbit(
    py: Python<'_>,
    rhs: &Bound<'_, PyAny>,
    jacobian: &Bound<'_, PyAny>,
    starts: Vec<Bound<'_, PyAny>>,
    time: &Bound<'_, PyAny>,
    closing: &str,
    rtol: f64,
    atol: f64,
    stable: f64,
    first: f64,
    max_steps: usize,
    tol: f64,
    tol_dz: f64,
    hold: f64,
    rounds: usize,
) -> PyResult<Closed> {
    let closing = match closing {
        "same" => Closing::Same,
        "negative" => Closing::Negative,
        c => {
            return Err(PyValueError::new_err(format!(
                "closing must be same or negative, not {c}"
            )))
        }
    };
    let start = Orbit {
        starts: starts.iter().map(|u| vector(u, "a start")).collect::<PyResult<_>>()?,
        time: number(time, "time")?,
    };
    let Some(n) = start.starts.first().map(Vec::len) else {
        return Err(PyValueError::new_err("closed_orbit needs at least one start"));
    };
    let steps = options(rtol, atol, stable, first, max_steps, true);
    let usual = OrbitOpts::default();
    let opts = OrbitOpts {
        steps,
        newton: NewtonOpts {
            tol,
            tol_dz,
            ..usual.newton
        },
        hold,
        rounds,
    };
    let pieces = Uniform {
        flow: Functions::new(n, rhs, Some(jacobian))?,
        count: start.starts.len(),
        closing,
    };
    let r = py.detach(|| {
        let mut o = ClosedOrbit::new(&pieces, &start, steps)?;
        let (at, report) = o.run(&start, &opts)?;
        Ok::<_, String>((at, report, o.steps().to_vec()))
    });
    let (at, report, steps) = pieces.flow.finish(r)?;
    Ok(Closed {
        pieces,
        opts: opts.steps,
        steps,
        at,
        report,
    })
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Closed>()?;
    m.add_class::<Drift>()?;
    m.add_class::<Multiplier>()?;
    m.add_class::<Multipliers>()?;
    m.add_function(wrap_pyfunction!(closed_orbit, m)?)
}
