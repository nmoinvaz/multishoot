//! Where a residual row sits in the layout: the inverse of [`Shooting::row_block`] and [`Shooting::row_extra`] and of
//! the interleave of a field's M values over lanes. A solver reports a bad row as a flat index (multisolver's
//! `NewtonReport::non_finite_row` is one, in the order of the residual); [`Shooting::locate`] names it.
//!
//! ```text
//! row = (block NF + equation) M + point        block 0..=K
//! row = (K + 1) NF M + index                   extra row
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
}
