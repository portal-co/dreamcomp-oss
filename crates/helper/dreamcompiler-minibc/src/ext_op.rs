//! Ext-op encoding trait, `BlockExit`, and `serialise_segments`.
//!
//! These types are interpreter-agnostic: they describe the byte-stream
//! protocol for MiniBC exit nodes without depending on any particular backend
//! (C interpreter, JIT, etc.) or on the `LowerEnv` lowering harness.
//!
//! # Byte-stream model
//!
//! Every MiniBC segment ends with a `0xFF` Exit byte followed by an **exit
//! node** — zero or more embedder-defined bytes described by a [`BlockExit`]
//! value.
//!
//! | [`BlockExit`] variant | Bytes after `0xFF` | Runtime |
//! |---|---|---|
//! | `Halt` | none | interpreter stops |
//! | `ResumeMiniBC(op)` | `encode_ext_op(op, pc)` | embedder acts, then MiniBC resumes |
//! | `ResumeExt(ops)` | `encode_ext_op(ops[0], pc₀) …` | chain of ext-ops, no MiniBC between |
//!
//! `pc` is a monotone **byte index** from the start of the output buffer;
//! [`serialise_segments`] threads it through all MiniOp bytes, `0xFF` bytes,
//! and ext-op bytes so that each [`encode_ext_op`][EncodeExtOp::encode_ext_op]
//! call receives the correct absolute position.
//!
//! # Fixup protocol
//!
//! [`serialise_segments`] returns a [`SegmentMap`] that records, for every
//! segment, the exact byte offset of:
//!
//! - the `0xFF` exit byte  (`exit_pc`)
//! - the first ext-op byte (`ext_pc`)  — equal to `exit_pc + 1`
//!
//! Backends that emit branch targets as part of ext-op bytes (e.g. absolute
//! jump targets) and need to patch forward references can use this information
//! to locate the precise bytes to overwrite, without guessing offsets ahead of
//! time.

#[cfg(feature = "alloc")]
use crate::{Encode, MiniOp};

#[cfg(feature = "alloc")]
use alloc::vec::Vec;

// ── EncodeExtOp trait ─────────────────────────────────────────────────────────

/// The minimal capability needed to serialise an external operation into bytes.
///
/// Implement this on any type that acts as an ext-op *source* — typically the
/// same type that also implements `LowerEnv` in `dreamcompiler-mini-target`.
///
/// For backends with no external operations, set `type ExtOp =
/// core::convert::Infallible`; `encode_ext_op` becomes statically
/// unreachable.
pub trait EncodeExtOp {
    /// The embedder-defined external operation type.
    ///
    /// Set to [`core::convert::Infallible`] for no external operations.
    type ExtOp;

    /// Serialise `op` into bytes starting at byte index `pc`.
    ///
    /// `pc` is the absolute byte index of the first byte this call will emit.
    /// Implementations may use it to write pc-relative jump offsets.
    ///
    /// Returns the byte index *after* the last byte written.
    fn encode_ext_op(op: &Self::ExtOp, pc: u32, out: &mut dyn FnMut(u8)) -> u32;
}

// ── BlockExit ─────────────────────────────────────────────────────────────────

/// What happens after the `0xFF` Exit byte that terminates each MiniBC segment.
///
/// The `0xFF` byte is always emitted; `BlockExit` controls the bytes that
/// follow it and what the embedder runtime does next.
///
/// # Invariants
///
/// - [`Halt`][BlockExit::Halt] should appear as the exit of the *last* segment
///   in any well-formed block.
/// - [`ResumeExt`][BlockExit::ResumeExt] with an empty slice is equivalent to
///   [`Halt`][BlockExit::Halt] (no ext bytes written); prefer `Halt` for clarity.
pub enum BlockExit<'a, E: EncodeExtOp> {
    /// Bare termination: only the `0xFF` byte is emitted.  The runtime stops.
    Halt,

    /// One external operation, after which MiniBC resumes at the next byte.
    ///
    /// Emits: `0xFF  encode_ext_op(op, pc_of_first_ext_byte)`
    ResumeMiniBC(&'a E::ExtOp),

    /// A chain of external operations with no MiniBC between them.
    ///
    /// Emits: `0xFF  encode_ext_op(ops[0], pc₀)  encode_ext_op(ops[1], pc₁)  …`
    ///
    /// Each call receives the running `pc` so pc-relative fields are correct.
    ResumeExt(&'a [E::ExtOp]),
}

// ── SegmentInfo / SegmentMap ──────────────────────────────────────────────────

/// The byte-level location of one segment's exit node, as recorded by
/// [`serialise_segments`].
///
/// Backends that write jump targets into ext-op bytes and need to patch
/// forward references use these offsets to find the precise bytes to
/// overwrite after all target addresses are resolved.
///
/// ```text
/// … [ops bytes] [0xFF] [ext-op bytes] …
///  ↑                ↑        ↑
/// start_pc       exit_pc   ext_pc  (= exit_pc + 1, or None for Halt)
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SegmentInfo {
    /// Byte offset of the first opcode byte of this segment (the segment start).
    pub start_pc: u32,
    /// Byte offset of the `0xFF` exit byte for this segment.
    pub exit_pc: u32,
    /// Byte offset of the first ext-op byte for this segment, or `None` for
    /// [`BlockExit::Halt`] (which emits no bytes after `0xFF`).
    pub ext_pc: Option<u32>,
}

/// The per-segment exit locations returned by [`serialise_segments`].
///
/// `map[i]` corresponds to `segments[i]`.
#[cfg(feature = "alloc")]
pub type SegmentMap = Vec<SegmentInfo>;

// ── serialise_segments ────────────────────────────────────────────────────────

/// Serialise a sequence of `(ops, exit)` segments into `out`, threading `pc`
/// (byte index) throughout.
///
/// `pc` is initialised from `out.len()` so that callers appending to a
/// pre-filled buffer get correct absolute byte offsets in ext-op fields.
///
/// Returns a [`SegmentMap`] — one [`SegmentInfo`] per input segment — giving
/// the byte offsets of each segment's `0xFF` exit byte and the first ext-op
/// byte (if any).  Backends use this to patch forward-reference target fields
/// without having to predict byte positions ahead of time.
///
/// ## Per-segment wire layout
///
/// ```text
/// [MiniOp bytes…]  0xFF  [exit-node bytes…]
/// ```
///
/// - [`BlockExit::Halt`] — only `0xFF`.
/// - [`BlockExit::ResumeMiniBC(op)`][BlockExit::ResumeMiniBC] — `0xFF` then `encode_ext_op(op, pc)`.
/// - [`BlockExit::ResumeExt(ops)`][BlockExit::ResumeExt] — `0xFF` then each op concatenated.
#[cfg(feature = "alloc")]
pub fn serialise_segments<E: EncodeExtOp>(
    segments: &[(&[MiniOp], BlockExit<'_, E>)],
    out: &mut Vec<u8>,
) -> SegmentMap {
    serialise_segments_at::<E>(out.len() as u32, segments, out)
}

/// Offset-respecting variant of [`serialise_segments`] (plan
/// `docs/incremental-recompilation-plan.md` M5): pc-relative encodings
/// (ext-ops) are seeded from `base_pc` instead of `out.len()`, so a
/// segment group can be encoded for a fixed, pre-known absolute position —
/// e.g. its slot inside a [`crate::container`] — before that position is
/// actually reached in the output buffer. `out` must still be empty (or
/// exactly `base_pc` bytes shorter than the intended absolute base); the
/// returned [`SegmentMap`] pcs are absolute starting at `base_pc`.
#[cfg(feature = "alloc")]
pub fn serialise_segments_at<E: EncodeExtOp>(
    base_pc: u32,
    segments: &[(&[MiniOp], BlockExit<'_, E>)],
    out: &mut Vec<u8>,
) -> SegmentMap {
    // `out` receives the encoded bytes; the first byte written is assigned
    // pc `base_pc` (for the legacy wrapper, `out` is non-empty and
    // `base_pc == out.len()`, so bytes land exactly at their pc).
    let mut pc = base_pc;
    let mut map = Vec::with_capacity(segments.len());

    for (ops, exit) in segments {
        let start_pc = pc;
        for op in *ops {
            pc = op.encode(pc, &mut |b| out.push(b));
        }

        let exit_pc = pc;
        pc = MiniOp::Exit.encode(pc, &mut |b| out.push(b));

        let ext_pc = match exit {
            BlockExit::Halt => None,
            BlockExit::ResumeMiniBC(op) => {
                let start = pc;
                pc = E::encode_ext_op(op, pc, &mut |b| out.push(b));
                Some(start)
            }
            BlockExit::ResumeExt(ops) => {
                if ops.is_empty() {
                    None
                } else {
                    let start = pc;
                    for op in *ops {
                        pc = E::encode_ext_op(op, pc, &mut |b| out.push(b));
                    }
                    Some(start)
                }
            }
        };

        map.push(SegmentInfo {
            start_pc,
            exit_pc,
            ext_pc,
        });
    }

    map
}
