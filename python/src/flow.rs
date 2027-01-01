//! Steps of a system y' = f(y) whose right-hand side is a Python function
use crate::{array, number, refused, vector, whole};
use multishoot::flow::{Flow, StepOpts, Stepper, Steps};
use multishoot::lane::DV;
use multishoot::DD;
use numpy::{PyArray1, PyArray2, PyArray3, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::sync::{Mutex, OnceLock};

/// f and f' as Python functions. The steps of several pieces run on threads, so the calls take the GIL one by one.
/// The first exception is kept and raised when the run ends. From it on every value is NaN and nothing is called.
pub struct Functions {
    n: usize,
    rhs: Py<PyAny>,
    jacobian: Option<Py<PyAny>>,
    raised: Mutex<Option<PyErr>>,
}

/// y, and f'(y) by rows once it is asked for
pub struct Stage {
    y: Vec<DD>,
    jacobian: OnceLock<Vec<DD>>,
}

impl Functions {
    pub fn new(n: usize, rhs: &Bound<'_, PyAny>, jacobian: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        if n == 0 {
            return Err(PyValueError::new_err("the system has no unknowns"));
        }
        Ok(Functions {
            n,
            rhs: rhs.clone().unbind(),
            jacobian: jacobian.map(|j| j.clone().unbind()),
            raised: Mutex::new(None),
        })
    }

    /// the same functions for another run, which keeps its own exception
    pub fn again(&self, py: Python<'_>) -> Self {
        Functions {
            n: self.n,
            rhs: self.rhs.clone_ref(py),
            jacobian: self.jacobian.as_ref().map(|j| j.clone_ref(py)),
            raised: Mutex::new(None),
        }
    }

    fn call(&self, len: usize, f: impl FnOnce(Python<'_>) -> PyResult<Vec<DD>>) -> Vec<DD> {
        let lost = || vec![DD::from_f64(f64::NAN); len];
        if self.raised.lock().unwrap().is_some() {
            return lost();
        }
        Python::attach(f).unwrap_or_else(|e| {
            self.raised.lock().unwrap().get_or_insert(e);
            lost()
        })
    }

    /// a run's result, unless a function raised an exception
    pub fn finish<T>(&self, r: Result<T, impl ToString>) -> PyResult<T> {
        match self.raised.lock().unwrap().take() {
            Some(e) => Err(e),
            None => r.map_err(refused),
        }
    }

    fn matrix(&self, y: &[DD]) -> Vec<DD> {
        let n = self.n;
        self.call(n * n, |py| {
            let f = self.jacobian.as_ref().expect("checked where the tangents start");
            let a = array(&f.bind(py).call1((whole(py, y),))?, "the Jacobian")?;
            let r = a.try_readonly()?;
            let s = r.as_slice()?;
            match *a.shape() {
                [r, c] if (r, c) == (n, n) => Ok(s.iter().map(|&x| DD::from_f64(x)).collect()),
                [2, r, c] if (r, c) == (n, n) => Ok((0..n * n)
                    .map(|i| DD::from_f64(s[i]) + DD::from_f64(s[n * n + i]))
                    .collect()),
                _ => Err(PyValueError::new_err(format!(
                    "the Jacobian must have the shape (2, {n}, {n}) or ({n}, {n}), not {:?}",
                    a.shape()
                ))),
            }
        })
    }
}

impl Flow for Functions {
    type Stage = Stage;
    fn len(&self) -> usize {
        self.n
    }
    fn rhs(&self, y: &[DD]) -> (Vec<DD>, Stage) {
        let f = self.call(self.n, |py| {
            let f = vector(&self.rhs.bind(py).call1((whole(py, y),))?, "the right-hand side")?;
            if f.len() != self.n {
                let (n, got) = (self.n, f.len());
                return Err(PyValueError::new_err(format!(
                    "the right-hand side must have {n} entries, not {got}"
                )));
            }
            Ok(f)
        });
        let stage = Stage {
            y: y.to_vec(),
            jacobian: OnceLock::new(),
        };
        (f, stage)
    }
    fn tangent(&self, at: &Stage, z: &[DV], w: usize, out: &mut [DV]) {
        let a = at.jacobian.get_or_init(|| self.matrix(&at.y));
        for (row, out) in a.chunks_exact(self.n).zip(out.chunks_exact_mut(w)) {
            out.fill(DV::splat(DD::ZERO));
            for (&c, z) in row.iter().zip(z.chunks_exact(w)) {
                if c.hi != 0.0 {
                    let c = DV::splat(c);
                    out.iter_mut().zip(z).for_each(|(o, &z)| *o = *o + c * z);
                }
            }
        }
    }
}

/// A solution at the end of its time
#[pyclass(frozen, get_all, module = "multishoot")]
struct Path {
    /// y at the end, of shape (2, n)
    end: Py<PyArray2<f64>>,
    /// 0 and the ends of the steps, as fractions of the time
    steps: Vec<f64>,
    /// the steps tried and refused
    refused: usize,
    /// the largest spectral radius of f' met, 0 without a Jacobian
    radius: f64,
}

/// the settings, with the steps left to the error alone where there is no Jacobian to bound them by
pub fn options(rtol: f64, atol: f64, stable: f64, first: f64, max_steps: usize, bounded: bool) -> StepOpts {
    StepOpts {
        rtol,
        atol,
        stable: if bounded { stable } else { f64::INFINITY },
        first,
        max_steps,
        ..StepOpts::default()
    }
}

/// Solve y' = f(y) from y0 over the time t (negative: backwards) by DOP853 in double-double.
///
/// rhs(y) gets y of shape (2, n) and returns f in that shape, or (n,) in float64, which limits the accuracy to that.
/// jacobian(y) returns f' of shape (2, n, n) or (n, n). With it the steps are also bounded by the method's stability:
/// the step times the spectral radius of f' is at most `stable`. Raises ValueError where no steps reach the end.
#[pyfunction]
#[pyo3(signature = (rhs, y0, t, *, jacobian=None, rtol=1e-12, atol=1e-14, stable=5.0, first=0.01, max_steps=20000))]
#[allow(clippy::too_many_arguments)]
fn evolve(
    py: Python<'_>,
    rhs: &Bound<'_, PyAny>,
    y0: &Bound<'_, PyAny>,
    t: &Bound<'_, PyAny>,
    jacobian: Option<&Bound<'_, PyAny>>,
    rtol: f64,
    atol: f64,
    stable: f64,
    first: f64,
    max_steps: usize,
) -> PyResult<Path> {
    let (y, t) = (vector(y0, "y0")?, number(t, "t")?);
    let f = Functions::new(y.len(), rhs, jacobian)?;
    let opts = options(rtol, atol, stable, first, max_steps, jacobian.is_some());
    let p = py.detach(|| Stepper::new(&f, opts).evolve(&y, t));
    let p = f.finish(p)?;
    Ok(Path {
        end: whole(py, &p.end).unbind(),
        steps: p.steps.ends().to_vec(),
        refused: p.refused,
        radius: p.radius,
    })
}

type Linear<'py> = (
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray3<f64>>,
    Bound<'py, PyArray2<f64>>,
);

/// The end of given steps and their exact derivative: (end, d end / d start of shape (2, n, n), d end / d t of shape
/// (2, n)). `steps` are evolve's, fractions of the time from 0 to 1, or a number of equal steps.
#[pyfunction]
fn linearize<'py>(
    py: Python<'py>,
    rhs: &Bound<'py, PyAny>,
    jacobian: &Bound<'py, PyAny>,
    y0: &Bound<'py, PyAny>,
    t: &Bound<'py, PyAny>,
    steps: &Bound<'py, PyAny>,
) -> PyResult<Linear<'py>> {
    let (y, t) = (vector(y0, "y0")?, number(t, "t")?);
    let steps = match steps.extract::<usize>() {
        Ok(0) => return Err(PyValueError::new_err("steps must be at least 1")),
        Ok(n) => Steps::uniform(n),
        Err(_) => {
            let ends = steps.extract::<Vec<f64>>()?;
            let rise = ends.iter().zip(ends.iter().skip(1)).all(|(a, b)| a < b);
            if !(rise && ends.first() == Some(&0.0) && ends.last() == Some(&1.0)) {
                return Err(PyValueError::new_err("steps must rise from 0 to 1"));
            }
            Steps::new(ends)
        }
    };
    let n = y.len();
    let f = Functions::new(n, rhs, Some(jacobian))?;
    let l = py.detach(|| Stepper::new(&f, StepOpts::default()).linearize(&y, t, &steps));
    let l = f.finish(Ok::<_, String>(l))?;
    let by_start = PyArray1::from_iter(py, l.by_start.0.into_iter().chain(l.by_start.1));
    Ok((whole(py, &l.end), by_start.reshape([2, n, n])?, whole(py, &l.by_time)))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Path>()?;
    m.add_function(wrap_pyfunction!(evolve, m)?)?;
    m.add_function(wrap_pyfunction!(linearize, m)?)
}
