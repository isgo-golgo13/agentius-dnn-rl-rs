//! Reference environments and the registry that builds them by name.
//!
//! [`Corridor`] is small enough to solve in seconds on a CPU, which makes it
//! the proof that the whole training stack works. Real environments (a crawl
//! frontier, a peer-selection simulator) implement the same trait and are
//! added to [`make`].

mod corridor;

pub use corridor::Corridor;

use rl_core::{Environment, RlError};

/// The names [`make`] accepts.
pub const NAMES: &[&str] = &["corridor"];

/// Build the environment registered under `name`.
pub fn make(name: &str) -> Result<Box<dyn Environment>, RlError> {
    match name {
        "corridor" => Ok(Box::new(Corridor::new(9, 40))),
        other => Err(RlError::UnknownEnvironment(other.to_owned())),
    }
}
