//! Python bindings of multishoot. A vector in double-double is a float64 array of shape (2, n), the hi and the lo
//! parts, and a single number a float or a pair (hi, lo).
use multishoot::DD;
use numpy::{PyArray1, PyArray2, PyArrayDyn, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

mod flow;
mod orbit;
mod periodic;

fn refused(e: impl ToString) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// v as a contiguous float64 array, by the package's `_f64`
fn array<'py>(v: &Bound<'py, PyAny>, name: &str) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let a = v.py().import("multishoot")?.getattr("_f64")?.call1((v, name))?;
    a.cast_into::<PyArrayDyn<f64>>().map_err(PyErr::from)
}

/// a vector of shape (2, n), or (n,) in float64
fn vector(v: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<DD>> {
    let a = array(v, name)?;
    let r = a.try_readonly()?;
    let s = r.as_slice()?;
    match *a.shape() {
        [_] => Ok(s.iter().map(|&x| DD::from_f64(x)).collect()),
        // the exact sum of the two parts
        [2, n] => Ok((0..n).map(|i| DD::from_f64(s[i]) + DD::from_f64(s[n + i])).collect()),
        _ => Err(PyTypeError::new_err(format!(
            "{name} must have the shape (2, n) or (n,), not {:?}",
            a.shape()
        ))),
    }
}

fn whole<'py>(py: Python<'py>, v: &[DD]) -> Bound<'py, PyArray2<f64>> {
    let parts = v.iter().map(|x| x.hi).chain(v.iter().map(|x| x.lo));
    let a = PyArray1::from_iter(py, parts);
    a.reshape([2, v.len()]).expect("two parts")
}

/// a number given as a float or as a pair (hi, lo)
fn number(v: &Bound<'_, PyAny>, name: &str) -> PyResult<DD> {
    if let Ok((hi, lo)) = v.extract::<(f64, f64)>() {
        return Ok(DD::from_f64(hi) + DD::from_f64(lo));
    }
    let x = v.extract::<f64>().map(DD::from_f64);
    x.map_err(|_| PyTypeError::new_err(format!("{name} must be a float or a pair (hi, lo)")))
}

#[pymodule]
fn _multishoot(m: &Bound<'_, PyModule>) -> PyResult<()> {
    flow::register(m)?;
    orbit::register(m)?;
    periodic::register(m)
}
