//! Where a residual row or an unknown sits in the layout: the inverse of [`Shooting::row_block`] and
//! [`Shooting::row_extra`], of the unknowns' offsets ([`Shooting::off_node`], [`Shooting::off_right`] and
//! [`Shooting::off_global`]), and of the interleave of a field's M values over lanes. A solver reports a bad row as a
//! flat index (multisolver's `NewtonReport::non_finite_row` is one, in the order of the residual) and a Newton
//! correction or a Jacobian column is indexed by an unknown; [`Shooting::locate`] and [`Shooting::locate_unknown`]
//! name them.
//!
//! ```text
//! row = (block NF + equation) M + point        block 0..=K
//! row = (K + 1) NF M + index                   extra row
//!
//! z = left: NL M | node i: NF M, i = 0..K | right: NR M | NG globals
//! z = off_node(i) + field M + point            node i; the left and right data likewise from their offsets
//! ```
//!
//! and a point j of a field is lane j % 8 of vector j / 8.
use crate::equations::Equations;
use crate::shooting::Shooting;
use std::fmt;

/// What a residual block holds
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockKind {
    /// the state at node 0 from the left data, minus node 0
    Left,
    /// the Taylor path of the segment from node `from`, minus the node at its other end
    Segment { from: usize },
    /// the state at node K-1 from the right data, minus node K-1
    Right,
}

/// A residual row in the layout of a [`Shooting`]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RowLocation {
    /// One of the M rows of a field of block `block`: the mismatch at collocation point `point` of the field
    /// `equation` against node `node`, at position `x`.
    Block {
        block: usize,
        kind: BlockKind,
        /// the node the block's state is matched to
        node: usize,
        /// the position of `node`
        x: f64,
        /// the field of the state, 0..NF
        equation: usize,
        /// the collocation point, 0..M
        point: usize,
        /// whether the field's rows are a projected condition ([`crate::projected`]), which mixes the points
        projected: bool,
    },
    /// the `index`th of the extra rows
    Extra { index: usize },
}

impl RowLocation {
    /// the lane of the point within its vector, None for an extra row
    pub fn lane(&self) -> Option<usize> {
        match *self {
            RowLocation::Block { point, .. } => Some(point % 8),
            RowLocation::Extra { .. } => None,
        }
    }

    /// the vector of the field that holds the point, None for an extra row
    pub fn vector(&self) -> Option<usize> {
        match *self {
            RowLocation::Block { point, .. } => Some(point / 8),
            RowLocation::Extra { .. } => None,
        }
    }
}

impl fmt::Display for RowLocation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            RowLocation::Block {
                block,
                kind,
                node,
                x,
                equation,
                point,
                projected,
            } => {
                let what = match kind {
                    BlockKind::Left => "left data".to_string(),
                    BlockKind::Segment { from } => format!("segment from node {from}"),
                    BlockKind::Right => "right data".to_string(),
                };
                let mark = if projected { " (projected)" } else { "" };
                write!(
                    f,
                    "block {block} ({what} to node {node}, x = {x}), equation {equation}{mark}, point {point} \
                     (vector {}, lane {})",
                    point / 8,
                    point % 8
                )
            }
            RowLocation::Extra { index } => write!(f, "extra row {index}"),
        }
    }
}

/// An unknown in the layout of a [`Shooting`]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum UnknownLocation {
    /// The value at collocation point `point` of the field `field` of the left data
    Left { field: usize, point: usize },
    /// The value at collocation point `point` of the field `field` of the state at node `node`, at position `x`
    Node {
        node: usize,
        /// the position of `node`
        x: f64,
        /// the field of the state, 0..NF
        field: usize,
        /// the collocation point, 0..M
        point: usize,
    },
    /// The value at collocation point `point` of the field `field` of the right data
    Right { field: usize, point: usize },
    /// The `index`th of the global unknowns
    Global { index: usize },
}

impl UnknownLocation {
    /// the lane of the point within its vector, None for a global
    pub fn lane(&self) -> Option<usize> {
        self.point().map(|p| p % 8)
    }

    /// the vector of the field that holds the point, None for a global
    pub fn vector(&self) -> Option<usize> {
        self.point().map(|p| p / 8)
    }

    fn point(&self) -> Option<usize> {
        match *self {
            UnknownLocation::Left { point, .. }
            | UnknownLocation::Node { point, .. }
            | UnknownLocation::Right { point, .. } => Some(point),
            UnknownLocation::Global { .. } => None,
        }
    }
}

impl fmt::Display for UnknownLocation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let at = |f: &mut fmt::Formatter<'_>, field: usize, point: usize| {
            write!(
                f,
                "field {field}, point {point} (vector {}, lane {})",
                point / 8,
                point % 8
            )
        };
        match *self {
            UnknownLocation::Left { field, point } => {
                write!(f, "left data, ")?;
                at(f, field, point)
            }
            UnknownLocation::Node { node, x, field, point } => {
                write!(f, "node {node} (x = {x}), ")?;
                at(f, field, point)
            }
            UnknownLocation::Right { field, point } => {
                write!(f, "right data, ")?;
                at(f, field, point)
            }
            UnknownLocation::Global { index } => write!(f, "global {index}"),
        }
    }
}

impl<E: Equations<B>, const B: usize> Shooting<E, B> {
    /// The place of residual row `row`, in the order of [`Shooting::residual`]: its block, the node that block is
    /// matched to, the field and the collocation point (with the vector and lane of the point), or the extra row.
    /// None past the last row.
    pub fn locate(&self, row: usize) -> Option<RowLocation> {
        if row >= self.rows() {
            return None;
        }
        let (m, nb, k) = (Self::M, E::NF * Self::M, self.k());
        if row >= self.row_extra() {
            return Some(RowLocation::Extra {
                index: row - self.row_extra(),
            });
        }
        let block = row / nb;
        let r = row - self.row_block(block);
        let (equation, point) = (r / m, r % m);
        let kind = if block == 0 {
            BlockKind::Left
        } else if block < k {
            BlockKind::Segment {
                from: self.seg_source(block),
            }
        } else {
            BlockKind::Right
        };
        let node = (self.block_target(block) - self.off_node(0)) / nb;
        Some(RowLocation::Block {
            block,
            kind,
            node,
            x: self.nodes[node],
            equation,
            point,
            projected: self.projected.iter().any(|p| p.block == block && p.field == equation),
        })
    }

    /// The place of unknown `index`, in the order of z: the left data, the K nodes, the right data, then the globals.
    /// Its field and collocation point (with the vector and lane of the point), the node and its position, or the
    /// global. None past the last unknown. The inverse of [`Shooting::off_node`], [`Shooting::off_right`] and
    /// [`Shooting::off_global`], as [`Shooting::locate`] is of the rows.
    pub fn locate_unknown(&self, index: usize) -> Option<UnknownLocation> {
        if index >= self.len() {
            return None;
        }
        let (m, nb) = (Self::M, E::NF * Self::M);
        Some(if index < self.off_node(0) {
            UnknownLocation::Left {
                field: index / m,
                point: index % m,
            }
        } else if index < self.off_right() {
            let r = index - self.off_node(0);
            let node = r / nb;
            UnknownLocation::Node {
                node,
                x: self.nodes[node],
                field: r % nb / m,
                point: r % m,
            }
        } else if index < self.off_global() {
            let r = index - self.off_right();
            UnknownLocation::Right {
                field: r / m,
                point: r % m,
            }
        } else {
            UnknownLocation::Global {
                index: index - self.off_global(),
            }
        })
    }
}
