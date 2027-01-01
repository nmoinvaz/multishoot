//! Multiple shooting for boundary-value problems, in double-, quad- and octo-double precision.
//!
//! A boundary-value problem asks for the solution of differential equations that meets conditions at two or more
//! places. Multiple shooting splits the interval at nodes, integrates the equations across each piece from the
//! values held at its start, and asks Newton's method to make every piece end where the next one begins. The unknowns
//! are the values at the nodes, the data of series that start the solution at singular endpoints, and global
//! parameters such as an eigenvalue; the residual is the list of mismatches; it is zero exactly when the pieces join
//! into one solution.
//!
//! The crate is the engine of that method, generic over the equations, built on
//! [`multidouble`](https://github.com/nmoinvaz/multidouble)'s arithmetic:
//!
//! * the equations enter through one trait: the Taylor coefficients of their right-hand side at a point, and the
//!   series that start the solution at the endpoints;
//! * between the nodes the solution is carried by Taylor series, with steps planned so that each truncation term
//!   stays below a tolerance;
//! * the fields may depend on a periodic variable, represented on collocation points, with exact derivatives in it;
//! * the Jacobian is exact, by forward-mode dual numbers over the same code that forms the residual, and so is its
//!   product with a vector, from one pass per block;
//! * Newton's method runs in double-double, quad-double or octo-double (multidouble's `Precision`), as the
//!   conditioning requires, and the residual can be expanded as a Taylor series in a parameter of the equations.
//!
//! Newton's method and the other solvers of F(z) = 0 are the crate [`multisolver`], written over its [`Problem`]
//! trait, which [`Shooting`] implements.
//!
//! Modules:
//!
//! * [`equations`]: the [`Equations`] trait, the state and the Taylor work arrays;
//! * [`taylor`]: Taylor steps, paths, the step planner and the choice of the Taylor order;
//! * [`shooting`]: the layout ([`Shooting`]): nodes, segments, the unknown vector and the residual's blocks;
//! * [`residual`]: the residual F(z) in any precision;
//! * [`jacobian`]: its exact Jacobian by forward-mode duals, with one tangent per evaluation or several (as a
//!   [`Problem`], [`WithTangents`]);
//! * [`sub`]: a block of the Jacobian, `J[rows, cols]`, and of the residual, `F[rows]`, from the evaluations that reach
//!   them;
//! * [`jvp`]: the Jacobian-vector product J v by one forward-mode pass per block, without the Jacobian;
//! * [`fast`]: the f64 Jacobian from f64-tangent lanes, dense or in staircase storage, and the mixed-precision Newton;
//! * [`family`]: the layout as a family in one of its globals ([`InGlobal`], a [`Family`]), for multisolver's
//!   continuation through folds, and the f64 factors of its corrector's bordered matrix;
//! * [`jet`]: the residual's Taylor series in a parameter of the equations;
//! * [`mode`]: the mode matrix, the linearization for perturbations growing at a complex rate, and its determinant,
//!   whose zeros in the rate are counted by multisolver's argument principle;
//! * [`periodic`]: collocation grids in the periodic variable and their derivative matrices;
//! * [`flow`]: explicit steps of an autonomous system y' = f(y) that the caller evaluates and linearizes, such as a
//!   partial differential equation on a grid, with the exact derivative of the steps in the start and in the time;
//! * [`orbit`]: closed orbits of such a system, by multiple shooting around the orbit with the period unknown: the
//!   solution returns to itself or to a mirror image of itself; and the growth rates of its disturbances;
//! * [`implicit`]: Taylor steps of an implicit second-order ODE, a polynomial in y'', with its root branch carried by
//!   continuity and the places where dN/dy'' vanishes reported;
//! * [`interp`]: trigonometric interpolation in any precision, between uniform grids or at any points, and grids
//!   mapped by Boyd's periodic arctan map with their derivative matrices;
//! * [`series`]: the periodic solves of a series at a singular end, one per order, in every lane type;
//! * [`mobius`]: the Moebius variable of a series about a singular end, which keeps a far singularity far;
//! * [`sonic`]: the series about a sonic point of a pointwise first-order system, its branch picked by a guess of its
//!   first order, in any lane type;
//! * [`projected`]: one field's rows of a block replaced by a projection onto its low harmonics;
//! * [`relayout`]: a solution moved to new node positions or another number of collocation points;
//! * [`plane`]: a k-plane of solutions of a linear system y' = J(x) y, real or complex, carried through Taylor steps with an
//!   orthonormalization after each, and the log of its volume; its start plane from the matrix sign function of a frozen J0, and the
//!   matching determinant of two planes;
//! * [`table`]: the Taylor series of a problem's coefficient functions about the start of each step of a path, every
//!   step cut by the width at which the stored series have converged, and the shifted jets at any point between;
//! * [`lane`]: the lane types the engine is generic over, and constants in each lane's own precision;
//! * [`team`]: a fork-join team of helper threads that spin before they park, for parallel phases too short for a
//!   pool's wakeups, and slots for its jobs' results;
//! * [`locate`]: a residual row, as a solver reports it, named by its block, node, field, point and lane
//!   ([`Shooting::locate`]), and an unknown, as a Jacobian column or a Newton correction is indexed, named by its node,
//!   field, point and lane ([`Shooting::locate_unknown`]);
//! * `control` (feature `mutate`): deliberate errors, the controls of the accuracy checks.
mod bits;
#[cfg(feature = "mutate")]
pub mod control;
pub mod equations;
pub mod family;
pub mod fast;
pub mod flow;
pub mod implicit;
pub mod interp;
pub mod jacobian;
pub mod jet;
pub mod jvp;
pub mod lane;
pub mod locate;
pub mod mobius;
pub mod mode;
pub mod orbit;
pub mod periodic;
pub mod plane;
pub mod projected;
pub mod relayout;
pub mod residual;
pub mod series;
pub mod series_c;
pub mod shooting;
pub mod sonic;
pub mod sub;
pub mod table;
pub mod taylor;
pub mod team;
pub mod trunc;

pub use equations::{Equations, State, Work};
pub use family::{BorderedLu, InGlobal};
pub use fast::{BlockLanes, MixedLu, Storage};
pub use jacobian::WithTangents;
pub use lane::LaneConst;
pub use locate::{BlockKind, RowLocation, UnknownLocation};
pub use mobius::Mobius;
pub use mode::{ModeMatrix, Rate};
pub use multidouble;
pub use multidouble::dd::DD;
pub use multidouble::field::{cs, cs_range, cs_w, horner, Fl};
pub use multidouble::precision::{Double, Octo, Precision, Quad};
pub use multidouble::simd::Native;
pub use multisolver;
pub use multisolver::{Family, Jvp, Problem, ResidualJet};
pub use projected::ProjectedRows;
pub use relayout::Parities;
pub use series::{series_lus, Derivative, LaneDerivative, OnTeam, PeriodicLu, Refine};
pub use series_c::{series_lus_c, PeriodicLuC};
pub use shooting::{ExtraRow, SegmentError, Shooting};
pub use sonic::{sonic_series, SeriesNum, SonicOpts, SonicSystem};
pub use taylor::{OrderChoice, OrderCost, OrderSearch, PathError, PathFailure, Plan};
