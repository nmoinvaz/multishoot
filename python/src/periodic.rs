//! Fields on the grids of a periodic variable
use crate::{vector, whole};
use multishoot::periodic::{spectrum as of, Parity, Resampler};
use numpy::PyArray2;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

type Arr<'py> = Bound<'py, PyArray2<f64>>;

fn parity(p: &str, points: &[usize]) -> PyResult<Parity> {
    if points.contains(&0) {
        return Err(PyValueError::new_err("a grid needs at least one point"));
    }
    match p {
        "full" => Ok(Parity::Full),
        "odd" => Ok(Parity::Odd),
        "even" => Ok(Parity::Even),
        p => Err(PyValueError::new_err(format!(
            "parity must be full, odd or even, not {p}"
        ))),
    }
}

/// The Fourier coefficients of a field f of shape (2, m): (k, a, b) with f = sum over k of a_k cos(k theta) +
/// b_k sin(k theta). The m points are 2 pi j / m; or pi j / m for a field with odd or with even harmonics only, whose
/// second half follows from the first.
#[pyfunction]
#[pyo3(signature = (f, *, parity="full"))]
fn spectrum<'py>(py: Python<'py>, f: &Bound<'py, PyAny>, parity: &str) -> PyResult<(Vec<i64>, Arr<'py>, Arr<'py>)> {
    let f = vector(f, "f")?;
    let s = of(self::parity(parity, &[f.len()])?, &f);
    let (a, b): (Vec<_>, Vec<_>) = s.iter().map(|&(_, a, b)| (a, b)).unzip();
    Ok((s.iter().map(|x| x.0).collect(), whole(py, &a), whole(py, &b)))
}

/// A field f of shape (2, m) on the grid of `points` points, by its trigonometric interpolant. parity is as in spectrum.
#[pyfunction]
#[pyo3(signature = (f, points, *, parity="full"))]
fn resample<'py>(py: Python<'py>, f: &Bound<'py, PyAny>, points: usize, parity: &str) -> PyResult<Arr<'py>> {
    let f = vector(f, "f")?;
    let parity = self::parity(parity, &[f.len(), points])?;
    Ok(whole(py, &Resampler::new(parity, f.len(), points).apply(&f)))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(spectrum, m)?)?;
    m.add_function(wrap_pyfunction!(resample, m)?)
}
