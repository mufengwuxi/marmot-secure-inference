#![allow(warnings)]
//! Some core cryptographic primitives used by Delphi.
// removed for newer rustc
// removed for newer rustc
// removed for newer rustc
// removed for newer rustc
// removed for newer rustc
// removed for newer rustc
#![forbid(unsafe_code)]

/// Defines `struct`s and `trait`s for constructing additively-shared ring
/// elements.
pub mod additive_share;
/// Defines `struct`s and `trait`s for multiplying additive shares.
pub mod beavers_mul;
/// Generates a circuit for computing the ReLU of an additively shared value.
pub mod gc;

pub use additive_share::{AdditiveShare, Share};
pub use beavers_mul::*;
pub use gc::relu;
