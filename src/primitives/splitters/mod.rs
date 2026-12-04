//! Splitters: fan-out stages. A [`Split`] adapts a [`Splitter`] + one child pipeline
//! per branch into a single terminal [`Primitive`].

primitives! { Splitter:
    segment => SegmentSplit,
    ez => EzSplit,
}

mod split;
pub use split::Split;
