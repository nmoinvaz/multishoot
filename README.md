# multishoot

[![Build](https://github.com/nmoinvaz/multishoot/actions/workflows/build.yml/badge.svg)](https://github.com/nmoinvaz/multishoot/actions/workflows/build.yml)
[![Lint](https://github.com/nmoinvaz/multishoot/actions/workflows/lint.yml/badge.svg)](https://github.com/nmoinvaz/multishoot/actions/workflows/lint.yml)
[![codecov](https://codecov.io/gh/nmoinvaz/multishoot/graph/badge.svg)](https://codecov.io/gh/nmoinvaz/multishoot)
[![crates.io](https://img.shields.io/crates/v/multishoot.svg)](https://crates.io/crates/multishoot)
[![docs.rs](https://docs.rs/multishoot/badge.svg)](https://docs.rs/multishoot)

Multiple-shooting boundary-value solver for Rust in double-double, quad-double and octo-double precision, with
**bitwise the same results on every SIMD backend**. Taylor series carry the solution across each segment, forward-mode
duals give the exact Jacobian and J v, and [multisolver](https://github.com/nmoinvaz/multisolver) solves for the
unknowns at the nodes.

The equations are written once over a lane type of [multidouble](https://github.com/nmoinvaz/multidouble) and run on
values (the residual), dual numbers (the Jacobian and J v), power series (the residual's series in a parameter) and
complex tangents (the mode matrix).

![One Equations implementation runs on five lane types, each giving the layout one of its products](docs/figures/lanes.svg)

## API

The crate root re-exports the engine's types, multidouble's arithmetic and precisions (`DD`, `Fl`, `cs`, `horner`,
`Precision`, `Double`, `Quad`, `Octo`, ...), multisolver's `Problem`, `Jvp` and `ResidualJet`, and both crates whole.

A state z in the precision P is `P::PARTS` arrays of f64 (2, 4 or 8), part q of unknown i at `z[q][i]`.
multisolver's `prec::parts`, `prec::widen` and `prec::max_abs` borrow its slices, widen it to more parts and give a
residual's max |F|.

### Equations

| Item | What it does |
|---|---|
| `Equations<B>` | the problem's sizes, the Taylor recursion of its right-hand side, and the maps from endpoint data to the end nodes' states |
| `Equations::taylor_coeffs` | Taylor coefficients 1..=kt of every field about x0, from order 0 |
| `Equations::left_state`, `right_state` | the state at the first or last node: boundary conditions at a regular end, a series summed to the node at a singular one ([Singular ends](#singular-ends)) |
| `Equations::prepare`, `try_prepare` | what the endpoint maps need once per evaluation, such as a series' coefficient table; errors return through `try_prepare` |
| `Equations::prepare_rate`, `try_prepare_rate` | the same for a mode-matrix evaluation |
| `Equations::taylor_coeffs_at`, `left_state_at`, `right_state_at` | the same maps for order k in the parameter, from the orders kept; by default they form every order |
| `State<T, B>` | the `NF` fields at a point, `Vec<Fl<T, B>>` |
| `Work<T, B>` | one step's coefficients `c[f][k]`, the scratch series `aux`, the order `kt` and a mode-matrix evaluation's rate |
| `lane::Lane` | the lanes the equations are generic over: values (`DV`, `QV`, `OV`), one tangent (`Du`, `Qu`, `Ou`), a complex tangent (`Dc`), series (`Jet<N>`, `QJet<N>`, `OJet<N>`) and f64 tangents (`Fu`, `Fun<N>`, `Dtn<N>`) |

Each of the `NF` fields is held on M = 8 B collocation points of a periodic variable θ (`Fl<T, B>`). `NL` and `NR`
fields of data start the solution at the left and right ends, `NG` globals (an eigenvalue, a period) enter every block,
and `NAUX` scratch series serve the recursion.

`POINTWISE` says that every method acts on each point alone, as in a problem without a periodic direction whose
lanes hold 8 independent problems; one dual evaluation then gives a field's columns at all M points.
`ORDER_BY_ORDER` marks order-k methods that form one order from the kept ones, so a series of order N costs about N
orders, not N evaluations.

Constants enter in double-double (`Fl::cst`, `Fl::muls`). The parameter of the residual's series enters by
`lane::Param::var`: c on value and dual lanes, c + h on a jet.

### Taylor steps

| Item | What it does |
|---|---|
| `Plan` | the Taylor order `kt`, the tolerance `tol` on the last two terms, the largest step `hmax` |
| `taylor::taylor_step`, `taylor_path` | one Taylor step summed by Horner's rule, and a path of steps through given points |
| `taylor::plan_path`, `try_plan_path` | step points between two ends, each step the largest whose terms of orders kt - 1 and kt stay below `tol`; the second returns a failed step as a `PathError` |
| `taylor::step_size`, `step_from_norms`, `kth_root` | that step from one step's coefficients, or from the two largest norms alone, by a k-th root of IEEE operations alone, the same bits on every platform |
| `Plan::optimal_kt`, `candidate_orders`, `taylor::step_cost` | the order of least cost at `tol` under the step cost k^2 + 20 k, and the orders around it to plan |

A step between f64 points is exact in double-double. A step that would leave less than 40% of the rest becomes half
the rest, so a segment ends in two near-equal steps. `plan_path` panics on a coefficient that is not finite and on a
step that is not positive or does not move x, as at a singularity of the equations; `try_plan_path` returns the x and
the failure instead.

![Taylor step lengths near a pole and beyond it, and the cost of a layout at every Taylor order](docs/figures/taylor.svg)

### Plane stepper

A k-plane of solutions of a linear system y' = J(x) y, carried through Taylor steps and orthonormalized after each, for
modes that grow at rates a plain integration cannot keep apart. The caller supplies the jets of J's nonzero entries; the
module knows nothing of the problem.

| Item | What it does |
|---|---|
| `plane::Real` | the scalar: `f64`, `DD`, `QD` or `OD` (`Precision`'s scalars lack division, square root and logarithm, and `f64` is none) |
| `plane::Complex` | a complex scalar of the plane, a pair of lane values: the orthonormalization takes the Hermitian product and R keeps a real positive diagonal, so the phase of the columns stays in Q and `ln_vol` stays real; real data on it give the real lane's bits |
| `plane::JetSource`, `Jets`, `Entry` | J's nonzero pattern and its Taylor coefficients about any point, from the caller; `JetSource::limit` (default infinity) is the longest step from a point that its jets serve, and `Plane::advance` takes no longer step |
| `plane::Plane::new`, `advance` | the plane from a basis (its volume recorded), carried from xa to xb by steps of the planner's rule (`Plan`), orthonormalized after each (positive diagonal) |
| `Plane::columns`, `ln_vol` | the orthonormal basis, and the log of the volume gained: `sum ln R_ii` of every step, so `(g_1 + ... + g_k) x` for the k fastest modes and `Re int tr J dx` for k = n |
| `plane::orthonormalize` | Gram-Schmidt of the columns of a column-major matrix (Hermitian product on a complex scalar), twice per column, the diagonal of R positive |
| `plane::det`, `inverse` | the determinant and inverse of a column-major `n x n` matrix over the plane's scalar, pivoting on `mag`; a zero pivot is `StartError::ZeroPivot`, a NaN or infinite candidate `NotFinite`, and nothing is divided by a zero pivot |
| `plane::matrix_sign` | the matrix sign function by the Newton iteration scaled by `abs(det X)^(-1/n)` for its first 8 steps, stopped at a relative change of `10 sqrt(eps)` plus one step; `NoConvergence` at 60 steps, and `NearAxis` where the sides of the eigenvalues change under a roundoff perturbation (an eigenvalue on the imaginary axis or within roundoff of it) |
| `plane::stable_plane_framed`, `stable_plane` | the basis `P F` of the decaying (`Side::Decaying`) or growing start plane of a frozen matrix J0, P = (I -+ S) / 2 and F a fixed frame, whose orientation is the plane's; `stable_plane` picks the frame from P by a pivoted Gram-Schmidt, and its orientation can change with J0 |
| `plane::det_join` | `det[Q_1, Q_2, ...]` (the planes' orthonormal bases side by side, in order): the matching determinant, with the phase of a complex system; `Shape` unless the planes' k sum to n, `ZeroPivot` for planes that share a vector |

![The plane stepper keeping a plane of two modes and its log-volume to roundoff in f64, DD and QD, while the same columns carried alone lose it where 16x = ln(1/eps)](docs/figures/plane.svg)

### Taylor tables

The series of a system's coefficient functions about the start of each step of a path, for a problem whose coefficients are
known only numerically (a background that was integrated). Each step is cut by the width at which the *stored* functions'
own series have converged, not by the source's: the product of a regular background with `1/r^2` has a pole where the
background has none. The caller supplies the series at any point; the module knows nothing of any one problem.

| Item | What it does |
|---|---|
| `table::SeriesSource` | the caller's F functions: their coefficients about any point, and the point up to which they hold (the end of the source's own piece) |
| `table::Table::build`, `Opts` | the table of a path (either direction): each step is `fraction` of the width at which every stored series passes `t_k <= tail S + atol` for its last `last` orders, at most the source's piece, the path's end or `hmax` |
| `table::SeriesSource::series_scaled` | optional: the same coefficients times `2^(q k)`, for a source whose coefficients leave `f64`'s range near a pole; the table asks for it where `series` is not finite, lowering `q` until they are, and stores `q` per step |
| `Table::shifted`, `find`, `headroom` | the jets of a function about any point of the path, shifted from the step that holds it by `x0 - start` formed in the lane (exact in `DD`, `QD` and `OD`, rounded in `f64` where the two points are not within a factor of 2 of each other); which step holds a point; the width left from a point; `shifted` panics on a scaled step whose unscaled coefficients overflow |
| `Table::shifted_scaled`, `scale` | the jets of a scaled step in its scaled variable `t 2^-q`, and the `q` of a step |
| `Table::bounds`, `width`, `series`, `map` | a step's ends and width, its stored coefficients, and the table in another scalar (built in `DD`, used in `f64`) |
| `table::shift`, `TableJets` | the polynomial shift; the table as a `plane::JetSource` (function e is entry e of J) |

The terms of the test are formed from a mantissa and a power of two and the step points from IEEE operations, so they are the same
bits on every backend. Six limits are documented in the module. The test sees only the last `last` orders (a function with a
symmetry of period p about a step start needs `last` > p; the default is 4). A source without `series_scaled` cannot approach a
pole closer than the distance at which its last coefficient leaves `f64`'s range, `f64::MAX^(-1/nb)` times the function's scale:
5.3e-11 at nb 30 and 7.3e-6 at nb 60 by the formula, 5.27e-11 and 7.13e-6 measured on `1/(x - 5)` (`NotFinite`; `Stall` where a
step stops moving x first). A source with it is retried in a scaled variable and reaches `Stall` 10 (`f64`) to 15 (`DD`, `QD`)
ulps below the pole. A plane over a scaled step panics, since `TableJets` reads `Table::shifted` and a plane stepper has no scaled
variable. The stored coefficients underflow too: where `d^-(k+1)` underflows to zero (a pole far from the path, a function of tiny
scale) the rule sees no tail and the table takes the cap step, silently. A consumer of `Table::shifted` has to keep its steps
within `Table::headroom` (without that, `fraction` has to leave room for its
longest step: a plane stepper at tol 100 eps without a cap passes at the default 0.3 and fails its volume check at 0.7 in
double-double). `TableJets` does it for the plane: `JetSource::limit` returns the room left in the width and `Plane::advance` cuts
each step to it.

![The steps of a Taylor table following 0.097 of the distance to a pole of its stored functions, and its lookup within 1.6e-29 where the source's own series summed to its piece end diverge](docs/figures/table.svg)

### Implicit ODEs

For `N(x, y, y', y'') = sum_g A_g(x) y^a y'^b y''^c = 0`, a polynomial in y'' of any degree. The caller gives the monomials
and, at each step's start, the Taylor coefficients of every A_g (`Coefficients`); the module knows nothing of any one problem.

| Item | What it does |
|---|---|
| `implicit::Scalar`, `Real` | the numbers: `f64`, `DD`, `QD`, `OD`, and `Fl<T, 1>` of any lane (duals and jets included) |
| `implicit::Recursion` | the Taylor series of one step: order k of N set to zero and solved for `y''_k`, one division by `A0 = dN/dy''` per step |
| `implicit::Walker`, `WalkOpts`, `WalkOut` | a walk by the planner's rule (`taylor::step_from_norms`) with checkpoints, `form`, `planned` and `advance` for a caller that watches each step |
| `implicit::Branch` | `Project`: one Newton correction of y'' at each step's start; `Conserve`: none, N stays at its start value; `Auto { reach }`: `Conserve`, with `Project`'s correction at a step that approaches a zero of `A0` (`Branch::AUTO`: `reach` 4 planned steps) |
| `Stop::ZeroPivot`, `Stop::Pivot`, `WalkOut::zero`, `WalkOut::crossings` | where `A0` vanishes: a step that starts at `A0 = 0`, one that starts with `\|A0\| <= pivot_abs` and the estimate of the zero, when there is one, the sign changes of `A0` between step starts and at the interior points of a step that the walk steps over (crossings, each placed at the zero of `A0`'s series in the step when that series brackets one) |
| `implicit::taylor_shift` | the jet of a polynomial in x about x0 in the scalar's precision |

The branch is chosen once, by the data, and carried; no root is picked by its order among the roots. Two branches can be
confused only where roots meet, where `A0 = 0`. A sign change of `A0` between two step starts, as the first `form` at
each reads it, is a crossing: the walk steps over it and, where the series of `A0` in the step brackets a zero and the
bracket closes, locates it (`Crossing::located`); otherwise `Crossing::x` is the start of the bracket and not a zero. A
crossing says nothing of the multiplicity of the root of N in y'' there: for `N = z^3 - x z` on the branch `z = 0`,
`A0 = -x` changes sign at `x = 0`. `A0` is also read at `WalkOpts::step_samples` interior points of each step, so a
step that passes two zeros of `A0` and ends with the sign it started with reports both, each located in the bracket
between neighboring points of opposite sign, or not located where the step's series of `A0` does not bracket it. A point
whose reading is not finite in `f64` has no sign. A pair of zeros with no point between them is not seen, and one closer
than `1 / (step_samples + 1)` of the step may not be. The default is 0, which reads none, so a step over two zeros of `A0`
reports none. Reading 8 points costs +11% of an `f64` step's time, +1.6% in double-double and nothing measurable in
quad-double. A step that starts with `|A0| <= pivot_abs` stops the walk
with an estimate of the zero, `x* = x - beta A0 / A0'` with
`beta = 1 / (1 - A0 A0'' / A0'^2)`: exact for `A0 ~ c |x* - x|^beta`, an estimate otherwise. There is none
(`WalkOut::zero` is `None`) where the series of `A0` has no slope, a constant pivot below `pivot_abs` for one, where
`beta` is not a positive normal number, or where the zero is not a finite coordinate; the estimate does not depend on the range
of `a0 / a1` or of the step's scale, and is right to the lane's precision or absent.

Near a double root of N in y'' use `Project` or `Auto`. `Conserve` keeps N at its start value, a rounding eps and not 0, and for
N = eps a double root is two roots: the crossing becomes an avoided crossing, the Taylor series about a point at
distance d has radius about d, the steps shrink toward it, and the walk ends with `Stop::Tiny` or follows the other
branch. `Project` makes one Newton correction of y'' at each step's start, which reduces the residual of N when the
state is near the branch and so may let the walk cross. It is one correction, not a projection onto N = 0: for
`N = y''^2 - 1` at `y'' = 2` it gives `y'' = 1.25`, where N is still 0.5625, and a residual that stays nonzero, at
roundoff too, can give an avoided crossing: for `N = z^2 - x^2` the level `N = eps > 0` has the branch
`z = sqrt(x^2 + eps)`, which does not cross zero. `Project` promises neither a zero of N nor a crossing. Where the start
is on the branch to roundoff (N small against `A0`) and `A0` stays away from 0, the two agree to roundoff and `Conserve`
costs less.

`Branch::Auto { reach }` is `Conserve` except at a step start where `A0`'s series in the planned step has a real zero ahead
within `reach` planned steps (the roots of `a0 + a1 s + a2 s^2`). There it corrects y'' once, as `Project` does, and forms
the series again, so a step that triggers costs about two `Project` steps and the others a `Conserve` step
(`WalkOut::corrections` counts the triggers). The correction has to come before the step that would reach the zero, when
`|A0|` is still far from 0: a `Conserve` step from there stops short of the crossing and the next ones shrink to `Stop::Tiny`,
and a rule on `|A0|` alone acts too late. `reach = 0` is `Conserve` and `Branch::AUTO` has `reach` 4; neither depends on the
scale of N, of x or of the number type. `Auto` is no better than `Conserve` where N's terms shrink faster than the conserved
residual (a branch that decays by many orders of magnitude): there use `Project`.

The coefficients of a series are accurate to about eps times the series' size, not to eps each: the relative error of
`c_k` grows about threefold per order (order k of N is a cancelling convolution), and what a step uses, `sum |dc_k| h^k`,
stays within roundoff of `sum |c_k| h^k`.

### Closed orbits

For an autonomous system `y' = f(y)` that the caller evaluates and linearizes, such as a partial differential equation on a
grid: the orbit that returns to itself, or to its negative after half a period, with the time unknown. The modules know
nothing of the problem. The solution and its derivatives are in double-double; the steps are chosen in `f64`.

| Item | What it does |
|---|---|
| `flow::Flow` | the caller's side: `rhs` gives f(y) and what its linearization reads, `tangent` applies the linearization to vectors of eight tangents |
| `flow::Stepper::evolve`, `StepOpts` | adaptive steps of order 8 (DOP853), also bounded by an estimate of the spectral radius of f' at both ends of a step (`stable`, infinite for none), against the growth of a stiff system's fast modes in the matrix of the steps |
| `Stepper::replay`, `linearize`, `Steps` | given steps taken again, bit for bit, and their exact derivative in the start and in the time |
| `orbit::Pieces`, `Uniform` | the orbit in pieces, each with its own flow, and the linear map from the end of one to the start of the next: a change of grid, or the symmetry that closes the orbit |
| `orbit::ClosedOrbit::solve`, `OrbitOpts` | Newton's method for the starts of the pieces and the time, on multisolver's damped loop; the time steps and the phase condition are chosen anew until the iterate is near, and from there one matrix serves the steps as long as each cuts the residual 10 times |
| `ClosedOrbit::time_drift` | how far the time can move while the residual stays small, along each of the equations' weakest directions and at most: the residual left times it bounds the time's error |
| `ClosedOrbit::multipliers`, `MultiplierOpts` | the factors by which small disturbances grow once around the orbit (its Floquet multipliers), the largest first, and their growth rates, each with its residual and whether it has settled, for one Newton matrix; the distance of one of them from 1 is a check of the orbit and its time steps |
| `ClosedOrbit` | the equations as a `Problem`, for multisolver's other solvers, and `factors`, their Newton matrix with the pieces eliminated |

The method's published coefficients have 30 digits, which meet its order conditions to 3e-29. `scripts/dop853.py` refines
them until the conditions hold beyond double-double.

![Three open pieces of a start closing into the orbit, and the error of its return falling to 1e-30 with the coefficients in full and stopping at 1e-16 with them in f64](docs/figures/orbit.svg)

![The multipliers of an unstable wave on those of the formula, in the complex plane with the unit circle, and the growth rates they give](docs/figures/multipliers.svg)

### The layout

| Item | What it does |
|---|---|
| `Shooting<E, B>` | the equations, the nodes, each segment's step points, the extra rows, the row factors and the projected rows |
| `Shooting::new`, `plan_segments` | a layout on increasing nodes, and every segment's steps planned from a state z, on rayon tasks |
| `Shooting::plan_segments_auto`, `OrderChoice` | the segments planned at each candidate order, keeping the cheapest by step counts; `OrderChoice::refined_orders` gives a second pass |
| `Shooting::try_plan_segments`, `try_plan_segments_auto`, `SegmentError` | the same, with a segment whose path fails returned as its index, order and `PathError` instead of a panic, the layout left as it was |
| `Shooting::try_plan_order_search`, `OrderSearch`, `OrderChoice::edge_orders` | passes of `try_plan_segments_auto`: the ladder, the orders near its choice, then past the lowest or highest order kept while the cost keeps falling there; an order whose coefficients overflow or whose step underflows to zero is dropped and its pass made again |
| `ExtraRow` | a linear condition `sum_i w_i z_i - rhs = 0`: a phase condition, a normalization, a pinned unknown |
| `Shooting::off_node`, `off_right`, `off_global`, `row_block`, `row_extra` | the offsets of the unknowns and of the residual's rows |
| `Shooting::locate`, `RowLocation`, `BlockKind` | the inverse of the row layout: a row index, such as a solver reports for a non-finite residual, as its block, node, field, point, vector and lane, or its extra row |
| `Shooting::locate_unknown`, `UnknownLocation` | the inverse of the unknowns' layout: an unknown's index, such as a Jacobian column or the largest entry of a Newton correction, as the left data, its node, the right data or a global, with its field, point, vector and lane |
| `Shooting::block_inputs`, `block_target`, `block_state` | what block b reads, the node it is matched to, and the state it produces |
| `Shooting::match_node`, `row_scale` | the last segment that runs outward (the later ones run inward), and a factor per residual row |

With K nodes the unknowns are

```text
z = [ left data (NL M) | node 0 (NF M) | ... | node K-1 (NF M) | right data (NR M) | globals (NG) ]
```

and the residual has K + 1 blocks of NF M rows, then the extra rows. Block 0 is the left end's state minus node 0,
block b is segment b's Taylor path minus its target node, and block K is the right end's state minus node K-1. The
system is square when NL + NR = NF with one extra row per global.

![Newton's iterates on the usage example closing the gaps between the segments' Taylor paths, and the blocks of z and F](docs/figures/layout.svg)

### Residual and derivatives

| Item | What it does |
|---|---|
| `Shooting::residual::<P>` | F(z) in the precision P, each block on its own rayon task under `par` |
| `Shooting::jacobian::<P>` | the exact Jacobian dF/dz by forward-mode duals over the residual's code, as column-major part arrays; at `Quad` and `Octo`, four columns per evaluation (`jacobian_tangents` with `Qun<4>`, `Oun<4>`), with the one-tangent bits |
| `Shooting::jacobian_tangents::<P, T>` | `jacobian`, bit for bit, from lanes with N tangents (multidouble's `Dun<N>`, `Qun<N>`, `Oun<N>`): one block evaluation for up to N columns |
| `Shooting::with_tangents` | the layout as a `Problem` (`WithTangents`) in double-, quad- or octo-double whose Jacobian is `jacobian_tangents` at 1, 2, 4 or 8 tangents |
| `Shooting::in_flight` | the most evaluations of each block's columns under way at a time, in every method that forms columns on threads: it bounds the peak memory of an endpoint series by its limit, not by the number of threads |
| `Shooting::jacobian_sub::<P>`, `residual_sub::<P>` | `J[rows, cols]` and `F[rows]`, bit for bit, from only the evaluations that reach them |
| `Shooting::jvp::<P>` | J v and F together, one dual pass per block, without the Jacobian |
| `Shooting::taylor_check::<P>` | each block's truncation error, estimated from the residual with every step halved |
| `Shooting::newton::<P>`, `newton_step::<P>` | multisolver's damped Newton method and its step on this layout |

The Jacobian takes one block evaluation per column, or per input field for a pointwise problem. J v costs K + 1
evaluations, so a Krylov solver needs no matrix.

![The Jacobian's pattern filled one dual evaluation at a time, against J v's one pass per block](docs/figures/jacobian.svg)

### Series in a parameter

| Item | What it does |
|---|---|
| `Shooting::residual_jet::<P, N>` | the residual's coefficients in the equations' parameter on the jet state `sum_k z_k h^k`, on jets of N coefficients |
| `Shooting::jet_session::<P, N>`, `jet::JetSession` | the same series one order at a time: `next` takes z_k and returns order k + 1 with z_(k+1) zero, and `order` reads an order formed |
| `JetSession::tangent_from`, `Shooting::jet_tangent_from` | from a given order on, each order moved by its tangent once z_k is given, equal to `residual_jet`'s to rounding; the field sets it for the sessions of `jet_orders`, which multisolver's series of a branch takes |

Order 0 is the residual; with z_1 given, order 1 is J z_1 + dF/dparameter. A session keeps each block's state, its
endpoint series and each step's work between orders. With the order-k methods an order costs about one evaluation at
one coefficient; with their defaults a session gives `residual_jet`'s bits at its cost.

![Partial sums of the branch's series in the parameter converging up to the fold of Bratu's problem](docs/figures/series.svg)

### Mode matrix

| Item | What it does |
|---|---|
| `Rate` | the complex growth rate λ of a mode-matrix evaluation, zero otherwise; `Rate::shift` marks a t-derivative |
| `ModeMatrix` | M(λ), the linearization for perturbations growing as exp(λt), in complex double-double; `logdet` gives ln\|det M\| and arg det M, `solve` M⁻¹v, both eliminated inside the staircase that a shooting layout's entries fill, and `times` M v |
| `Shooting::mode_matrix`, `mode_logdet` | M(λ) at a background z from complex tangents (`Dc`), the globals and extra rows held fixed, and its log-determinant |
| `Shooting::mode_matrix_real::<P>` | M(λ) at a real λ in any precision, from P's real tangents (`Du`, `Qu`, `Ou`), as column-major part arrays; at `Double` it is `mode_matrix`'s real part, bit for bit |
| `Shooting::mode_jvp::<P>` | M(λ) v at a real λ in any precision, one dual pass per block, without the matrix (the products of an inverse iteration on M(λ)) |
| `Shooting::mode_staircase` | M(λ) at a real λ in the staircase storage of `jacobian_staircase`, its entries rounded to f64 and the globals held (the factors of an inverse iteration on M(λ), without the dense matrix) |
| `Shooting::mode_logdets` | `mode_logdet` at many rates on rayon tasks, each value that rate's bits |
| `Shooting::mode_interpolant`, `ModeInterpolant` | M(λ) on a span of rates as a polynomial in λ, from its values at a few real ones, for a search that needs many determinants; its error is the caller's to check at the farthest rates |
| `Shooting::mode_winding`, `mode_zero` | the winding number of det M(λ) along a polygon (the modes inside, less any poles), and one mode's rate by Muller's method |

At λ = 0, M is the Jacobian's leading block. det M(λ) vanishes at each mode exp(λt) g of the linearized problem, so
its winding number along a closed contour counts the modes inside, when det M has no poles there.

![The winding number of det M along a contour around two modes, and ln|det M| against its closed form](docs/figures/mode.svg)

### Periodic direction and relayout

| Item | What it does |
|---|---|
| `periodic::Parity` | a field's symmetry under θ → θ + π: odd or even harmonics on the half grid, or all of them on the full grid |
| `periodic::dmat` | d/dθ on the M points of a grid, exact for harmonics below its Nyquist |
| `periodic::dmat_c`, `dmat_od`, `DMatC` | d/dθ with the f64 remainder of each double-double entry, applied by the quad- and octo-double lanes (about 2⁻¹⁵⁹ per entry), and its entries in octo-double |
| `periodic::theta`, `sin_cos`, `sin_cos_grid`, `sin_cos_pi`, `sin_cos_pi_od` | the grid points, and sines and cosines in double-double, those of rational multiples of π also in octo-double |
| `periodic::spectrum`, `tail`, `Resampler` | a field's Fourier coefficients, its resolution, and its interpolant on another number of points |
| `interp::Interp`, `ArctanMap`, `dmat_mapped` | trigonometric interpolation in any precision, between uniform grids or at any points, from entries formed in octo-double; Boyd's periodic arctan map of a grid and its d/dθ |
| `ProjectedRows`, `Shooting::project_rows` | one field's rows of a block replaced by Π (state - target) + Π' y: its high harmonics unmatched and those of the pinned unknowns y held at zero |
| `Parities` | each field's parity at the left end, at the nodes and at the right end |
| `Shooting::renode`, `resample` | a solution moved to new node positions or to another number of collocation points, to start a Newton solve there |
| `Shooting::resample_in::<P>` | `resample` in any precision, between uniform or mapped grids |
| `Shooting::split_segments::<P>` | segments of more than `max_steps` steps cut at their step points into blocks of their own, to balance the threads; the residual keeps its rows bit for bit |

The projector Π onto the low harmonics is formed in octo-double from cosines of exact multiples of π, and each
precision reads its leading parts, so the projected rows are exact to the precision of the solve.

![A field on the half grid resampled to 64 points, and segments split into blocks of at most 20 steps](docs/figures/periodic.svg)

### Singular ends

| Item | What it does |
|---|---|
| `PeriodicLu` | the factors of ω D + diag κ at the double-double values, the preconditioner of one order of a series at a singular end, with those of a mode matrix's rate |
| `PeriodicLu::solve` | that order's system in the lane's own arithmetic: refined in quad- and octo-double, a tangent (one, several, complex or f64) by the differentiated system, a jet order by order, the t-derivative ω D shifted by the rate; the f64 lanes by the double-double factors with `f64_dd` |
| `Derivative` | the D a solve applies: `DMat`, `DMatC` or its view `DMatRef` with the remainders on the quad- and octo-double lanes, or the caller's own |
| `OnTeam`, `LaneDerivative` | a derivative whose quad- and octo-double products and refinement residuals a `team::Team` forms, one job per lane vector, bit for bit the derivative's: for a series that is evaluated alone |
| `PeriodicLu::solve_at`, `Refine` | `solve` for one jet order alone, bit for bit, for a series formed one order at a time; the refinement steps |
| `series_lus` | the factors of every order's ω D + diag κ_k, k = 0..=K, from ω D formed once |
| `PeriodicLu::factor_f64`, `series_lus_f64` | the same factored in f64, each solve refined in the lane's own arithmetic: for an evaluation that solves with each factorization a few times, such as a residual |
| `PeriodicLuC`, `series_lus_c` | the same for a complex ω and κ: the factors of the doubled real system `[[ω_r D + κ_r, −(ω_i D + κ_i)], [ω_i D + κ_i, ω_r D + κ_r]]` on the pair (f_r, f_i), at zero imaginary parts holding `PeriodicLu`'s bits in the diagonal blocks |
| `PeriodicLuC::solve`, `solve_at` | the pair's system in every lane but `Dc`, refined, differentiated and jet-ordered as `PeriodicLu::solve` is, with the complex product written out in four lane products |
| `Mobius` | the variable τ = t / t_l, t = (1 - w) / (1 + a w), of a series about w = 1 summed at w_l (τ = 1): w's coefficients, the products with w by a two-term recurrence, w^j d/dw (j = 0, 1, 2) as polynomials in τ, the sum at the node |
| `LaneConst` | a constant held in octo-double and applied in each lane's own precision; `LaneConst::recip(k)` is 1/k rounded part by part |
| `sonic_series`, `SonicSystem`, `SonicOpts`, `SeriesNum` | the series about a sonic point of a pointwise first-order system F(s, y, y') = 0, in double-double, a field of lanes or a complex number (multisolver's `Cx`): order 1 by Newton's method from the caller's guess, which picks the branch, each later order by its affine system |
| `trunc::mul`, `div`, `powr`, `exp`, `deriv`, `integ`, `compose`, `invert`, `shift`, `horner` | truncated power series of any `SeriesNum` to order n, the operations a `SonicSystem`'s residual is formed from: products, quotients, f^(p/q) from the caller's f_0^(p/q), exp, the derivative and antiderivative, composition, reversion, the shift to another point and the sum; `mul_k`, `lin`, `add`, `sub` and `scale` with them |

At a regular singular point x = 0, a field that the equations slave meets at order k the periodic system
(ω D + diag κ_k) f_k = r_k: κ_k holds the indicial k and the field's own coefficient, r_k the orders below.
The equations factor every order once per evaluation in `prepare`, from the state's double-double values, and solve
each order in `left_state` or `right_state`, so one code serves the residual, the Jacobian and the jets. The snippet
prepares at rate zero. A mode-matrix evaluation prepares through `Equations::try_prepare_rate` and passes the rate it
receives to `series_lus`, whose factors then shift the tangents' solves.

```rust,ignore
// prepare, at rate zero: the factors of every order at the state's omega
let kap = |k: usize| kappa_dd.iter().map(|&c| c + DD::from_f64(k as f64)).collect();
let lus = series_lus(&d, omega_dd, order, kap, Rate::ZERO, true)?;
// left_state, in the lane T: order k from the orders below, then the sum at the node
for k in 0..=order {
    let r = /* order k's right-hand side from f[..k] */;
    f.push(lus[k].solve(&d, omega, &kappa.adds(DD::from_f64(k as f64)), &r));
}
horner(&f, x)
```

The Moebius variable keeps a singularity at w = 0 far from the node. The series about w = 1 converges at the node when
every singularity of the solution, mapped by `Mobius::tau`, lies outside the unit disc in τ, which the caller checks:
a > 0 does not ensure it, and the constructor's |a t_l| < 1 places only w = ∞ outside. With a = 1 and w_l = 1/4 a pole
at w = 2 sits at τ = -5/9, inside, while the affine series in 1 - w converges there. Where the condition holds the
series converges where the affine one need not, and the coefficients of a solution regular at w = 0, which the affine
recurrence loses digits on as a minimal solution, stay of order one. Its constants are not exact in double-double, so
they are `LaneConst`s: a double-double constant caps a quad- or octo-double lane at 2^-106.

A pointwise first-order system has a sonic point where one equation's coefficient of y' vanishes, as a wind's does where
its speed meets the sound speed. `sonic_series` forms the solution's series there from y(0) and a guess of y_1. Order 1
is quadratic in y_1, with one root per branch through the point, and Newton's method from the guess takes the nearest.
Each later order k is affine in y_k, with a coefficient that grows with k, and is singular at a resonance, which the
result names. That coefficient is formed from a step of y_k the size of the order's residual, so that a series whose
coefficients grow like C^k keeps its digits past the 32 / log10 C orders where a unit step loses them. The system gives
its residual series and which equations are singular. The number type is `DD` for constants or `Fl<T, B>` inside an
endpoint map, so that a series about a point that depends on unknowns carries their tangents into the map.

### Fast path

| Item | What it does |
|---|---|
| `Shooting::jacobian_f64::<T>` | the Jacobian in f64 from lanes with f64 tangents (`Fu`, `Fun<N>`, `Dtn<N>`), several columns per evaluation |
| `Shooting::jacobian_f64_by::<T>`, `BlockLanes` | the same with each block's columns on lanes of its own: T, `Dtn<4>`, or the double-double Jacobian's columns rounded to f64 |
| `Shooting::jacobian_staircase::<T>`, `jacobian_staircase_by` | the same Jacobian built block by block and factored in staircase storage (multidouble's `StaircaseLu`), never dense, with one lane type or one for each block |
| `Storage`, `MixedLu` | dense or staircase storage, and the f64 factors, which solve in double-double |
| `Shooting::newton_mixed::<P, T>`, `newton_step_mixed`, `mixed_lu`, `mixed_lu_by` | Newton's method with the residual in P and the f64 Jacobian as its matrix, and that matrix's factors, with one lane type or one for each block |
| `Shooting::newton_quasi_mixed::<P, T>` | the same with Broyden's updates (multisolver's QNERR) between its factorizations, so that most steps cost a residual and a solve, and no Jacobian |

The mixed Newton method converges linearly to `newton`'s root, each step contracting by about the f64 Jacobian's
relative error times the conditioning. Staircase storage needs one global and one extra row, with terms on the left
data, the global and node 0.

![Newton with the exact, the f64 dense and staircase, and the Broyden-updated Jacobians: steps and time](docs/figures/fast.svg)

`team::Team` runs a short parallel phase on helper threads that spin for a bounded time (`Team::with_spin`, 300 us by
default) after each job before they park, so that a phase of a few hundred microseconds is not paid for in thread
wakeups; `team::Slots` holds one result per job.

### Solvers

`Shooting` implements three traits of multisolver, and its family view a fourth, whose solvers run on any problem
that does:

| Trait | What it gives | Used by |
|---|---|---|
| `Problem<P>` | `len`, `residual` and `jacobian` | Newton, chord, quasi-Newton (QNERR), Levenberg-Marquardt, Newton with weak directions removed, deflation of known roots |
| `Jvp<P>` | `jvp`, J v without the Jacobian | the Krylov-refined Newton method |
| `ResidualJet<P>` | `residual_jet` on jets of 8, 16 or 32 coefficients, and `jet_orders`: a `JetSession` (with the tangent update from `jet_tangent_from`) when `ORDER_BY_ORDER` is set, else multisolver's `Recompute` | the asymptotic numerical method, the exact tangent predictor |
| `Family<P>` | `residual_at`, `jacobian_at` and `dp_at` at any parameter, through `Shooting::in_global` (`InGlobal`) | pseudo-arclength continuation through folds, the fold's location |

![Shooting and its family view implement multisolver's traits, which its solvers run on](docs/figures/solvers.svg)

`Shooting::in_global(g, pin)` takes global g as the parameter p and drops the extra row `pin` that fixes it, so that
F(z, p) is the layout's residual without that row, dF/dz its Jacobian without that row and g's column, and dF/dp one
J v. `InGlobal::bordered_lu::<P, T>` factors the corrector's bordered matrix in f64 from the lanes T, as the layout's
Jacobian with that row replaced by the tangent; it stays nonsingular at a simple fold, where J alone is singular.

A pointwise layout's global is one number for all 8 lanes. Eight copies of one problem then fold together, and the
bordered matrix of the corrector and of `locate_fold` is singular there. Give lane j the parameter a_j p, as Bratu's
problem in `tests/family.rs` does with a_j = 1 / (j + 1), so that one lane folds first and the fold is simple. A start
solved at a_j = 1 is a Newton start for the other lanes only while the a_j stay close to 1 (in one problem, 1.03 was
too far), so factors far from 1 need a start valid for each, such as Bratu's u = 0 at p = 0.

![Pseudo-arclength continuation through the fold of Bratu's problem, the fold located](docs/figures/continuation.svg)

Every Newton solve takes multisolver's `NewtonOpts`, whose `scaling: Scaling::Iterates { floor }` measures each unknown
relative to its own size (NLEQ-ERR's scaled norms), for layouts whose node states and globals, such as a period or an
eigenvalue, differ by orders of magnitude.

## Installation

Add the crate from [crates.io](https://crates.io/crates/multishoot):

```sh
cargo add multishoot
```

It needs Rust 1.89 or later. It re-exports multidouble and multisolver, so it needs no other dependency. The feature
`portable` selects multidouble's plain-array backend on every target, and `mutate` adds the tests' deliberate errors.

## Usage

The example solves y'' = 3/2 y² on [0, 1] with y(0) = 4 / a² and y(1) = 4 / (1 + a)², whose solution is
y = 4 / (a + x)², for 8 values of a, one per lane, so the problem is pointwise. Newton's method starts in double-double
from the line between the end values, and a quad-double solve refines the root.

```rust
use multishoot::lane::{Lane, DV};
use multishoot::multidouble::dd::split;
use multishoot::multisolver::{prec::widen, NewtonOpts};
use multishoot::{cs, Double, Equations, Fl, Plan, Quad, Shooting, State, Work, DD};

/// y'' = 3/2 y^2 as y' = p, p' = 3/2 y^2, with y given at both ends
struct Model {
    y0: Fl<DV, 1>,
    y1: Fl<DV, 1>,
}

impl Equations<1> for Model {
    const NF: usize = 2; // y, p
    const NL: usize = 1; // p(0)
    const NR: usize = 1; // p(1)
    const POINTWISE: bool = true;
    type Prep = ();

    /// (k + 1) y_(k+1) = p_k, (k + 1) p_(k+1) = 3/2 (y y)_k
    fn taylor_coeffs<T: Lane>(&self, _x0: f64, _g: &[T], w: &mut Work<T, 1>) {
        for k in 0..w.kt {
            let ik = DD::ONE / DD::from_f64((k + 1) as f64);
            let yy = cs(&w.c[0], &w.c[0], k);
            w.c[0][k + 1] = w.c[1][k].muls(ik);
            w.c[1][k + 1] = yy.muls(DD::from_f64(1.5) * ik);
        }
    }

    fn left_state<T: Lane>(&self, _x: f64, data: &[Fl<T, 1>], _g: &[T], _prep: &()) -> State<T, 1> {
        vec![Fl::cst(&self.y0), data[0]]
    }

    fn right_state<T: Lane>(&self, _x: f64, data: &[Fl<T, 1>], _g: &[T], _prep: &()) -> State<T, 1> {
        vec![Fl::cst(&self.y1), data[0]]
    }
}

/// y = 4 / (a + x)^2 at x, a = 1 + j / 8 on lane j
fn exact(x: f64) -> Fl<DV, 1> {
    let v: Vec<DD> = (0..8)
        .map(|j| {
            let s = DD::from_f64(1.0 + j as f64 / 8.0 + x);
            DD::from_f64(4.0) / (s * s)
        })
        .collect();
    let (hi, lo) = split(&v);
    Fl::load(&hi, &lo)
}

fn main() {
    let model = Model {
        y0: exact(0.0),
        y1: exact(1.0),
    };
    let mut sh = Shooting::new(model, vec![0.0, 0.25, 0.5, 0.75, 1.0], 24);

    // z = [p(0) | y, p at each node | p(1)], 8 lanes each, as hi and lo parts; the start is the line between the ends
    let mut z = vec![vec![0.0; sh.len()]; 2];
    for j in 0..8 {
        let (y0, y1) = (sh.eq.y0.get(j).hi, sh.eq.y1.get(j).hi);
        z[0][j] = y1 - y0;
        for (i, &x) in sh.nodes.iter().enumerate() {
            z[0][sh.off_node(i) + j] = y0 + (y1 - y0) * x;
            z[0][sh.off_node(i) + 8 + j] = y1 - y0;
        }
        z[0][sh.off_right() + j] = y1 - y0;
    }
    let plan = Plan {
        kt: 24,
        tol: 1e-32,
        hmax: 0.25,
    };
    sh.plan_segments(&z[0], &z[1], &plan);

    let rep = sh.newton::<Double>(&mut z, &NewtonOpts::default()).unwrap();
    assert!(rep.converged);
    let err = (0..sh.k())
        .map(|i| {
            let o = sh.off_node(i);
            (Fl::<DV, 1>::load(&z[0][o..o + 8], &z[1][o..o + 8]) - exact(sh.nodes[i])).amax()
        })
        .fold(0.0, f64::max);
    let fnorm: Vec<String> = rep.fnorm.iter().map(|f| format!("{f:.1e}")).collect();
    println!("double-double: max |F| {}; max |y - y*| {err:.1e}", fnorm.join(", "));

    // the same problem in quad-double, from the double-double root
    let mut zq = widen(&z, 4);
    let opts = NewtonOpts {
        tol: 1e-60,
        ..Default::default()
    };
    let rep = sh.newton::<Quad>(&mut zq, &opts).unwrap();
    assert!(rep.converged);
    println!("quad-double: max |F| {:.1e}", rep.fnorm.last().unwrap());
}
```

It prints

```text
double-double: max |F| 5.6e0, 2.8e-1, 2.0e-3, 8.8e-8, 2.0e-16, 1.7e-31; max |y - y*| 3.7e-32
quad-double: max |F| 5.3e-64
```

The steps are planned once, from the start. The quad-double root is the discrete system's to quad-double rounding, but
the end values are double-double constants (`Fl::cst`), so it stays about 1e-32 from y*.

## Building and testing

```sh
cargo test --release                                            # SSE2 on x86-64, NEON on aarch64
cargo test --release --features portable                        # the plain-array backend
RUSTFLAGS="-C target-feature=+avx2,+fma" cargo test --release   # AVX2
cargo test --release --features mutate                          # the mutation controls
cargo fmt --check
cargo clippy --all-targets --features mutate -- -D warnings
cargo clippy --all-targets --features portable,mutate -- -D warnings
cargo llvm-cov --release --features mutate                      # coverage (cargo-llvm-cov)
```

The tests run in release mode, as the planted problems run Newton's method in quad-double and octo-double. A default
aarch64 build is the NEON backend. CI runs the suite on:

- SSE2, AVX2 and portable on x86-64 Linux, and the mutation controls;
- NEON on ARM64 Linux and macOS;
- MSVC on Windows x64.

It also runs coverage, rustfmt, clippy on three backends, the documentation, and a check at the minimum Rust version.

![NEON and the portable backend give the same bits for the usage example's roots; on SSE2 and AVX2, CI checks the tests' pinned hashes instead](docs/figures/backends.svg)

`lean/` holds Lean 4 proofs, on Mathlib alone, of facts the octo-double sines and cosines rest on.
`Multishoot/PiOD.lean` proves that `PI_OD`'s eight parts are π's greedy round-to-nearest expansion, from π to 470 bits
by Machin's formula. `Multishoot/ReducePi.lean` proves that `reduce_pi` and `quadrant` give the sine and cosine of
(p/q)π exactly from a remainder within π/4. CI builds them, audits their axioms, and checks the parts against
`src/periodic.rs`:

```sh
cd lean && lake exe cache get && lake build
```

## References

1. R. E. Wengert, "A simple automatic derivative evaluation program", Commun. ACM 7(8), 463–464, 1964,
   [doi:10.1145/355586.364791](https://doi.org/10.1145/355586.364791). Forward-mode duals, the exact Jacobian and J v.
2. C. B. Moler, "Iterative refinement in floating point", J. ACM 14(2), 316–321, 1967,
   [doi:10.1145/321386.321394](https://doi.org/10.1145/321386.321394). The mixed-precision Newton step and the
   refined periodic solves of endpoint maps.
3. L. N. Trefethen, *Spectral Methods in MATLAB*, SIAM, Philadelphia, 2000, ch. 3,
   [doi:10.1137/1.9780898719598](https://doi.org/10.1137/1.9780898719598). The derivative matrix of the periodic grid.
4. W. Gautschi, "Computational aspects of three-term recurrence relations", SIAM Rev. 9(1), 24–82, 1967,
   [doi:10.1137/1009002](https://doi.org/10.1137/1009002). Minimal solutions of a recurrence, which forward recursion
   loses, and which a singular end's series in the Moebius variable no longer is.
5. E. Hairer, S. P. Nørsett and G. Wanner, *Solving Ordinary Differential Equations I*, 2nd ed., Springer, Berlin, 1993,
   sec. II.10, [doi:10.1007/978-3-540-78862-1](https://doi.org/10.1007/978-3-540-78862-1). The method DOP853 of the
   closed orbits' steps.

## Python

The folder `python` has bindings for numpy arrays and equations written as Python functions: time steps with their exact
derivative, closed orbits and their growth rates ([python/README.md](python/README.md)). From a clone,
`pip install ./python`.

## Related crates

- [multidouble](https://github.com/nmoinvaz/multidouble) is the double-, quad- and octo-double arithmetic this crate
  is written over, with the dual numbers that give its exact Jacobians.
- [multisolver](https://github.com/nmoinvaz/multisolver) holds the nonlinear solvers that this crate's layout is
  solved with, from Newton's method to the argument-principle zero count.

## License

BSD 3-Clause, see [LICENSE](LICENSE).
