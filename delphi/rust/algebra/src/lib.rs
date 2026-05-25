#![allow(warnings)]
// removed for newer rustc
// removed for newer rustc
// removed for newer rustc
// removed for newer rustc
// removed for newer rustc
// removed for newer rustc

#[macro_use]
extern crate derivative;

use rand::{CryptoRng, RngCore};

#[cfg_attr(test, macro_use)]
pub mod bytes;
pub use self::bytes::*;

pub mod biginteger;
pub use self::biginteger::*;

pub mod fields;
pub use self::fields::*;

pub mod fixed_point;
pub use fixed_point::*;

pub mod polynomial;
pub use polynomial::*;

pub trait UniformRandom {
    /// Samples a uniformly random field element.
    fn uniform<R: RngCore + CryptoRng>(r: &mut R) -> Self;
}
