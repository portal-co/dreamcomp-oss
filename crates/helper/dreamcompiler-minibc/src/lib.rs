#![cfg_attr(not(feature = "std"), no_std)]
//! MiniBC bytecode definitions, encode/decode, and ext-op protocol.
//!
//! The `alloc` feature enables [`ext_op::serialise_segments`].
//! C interpreter codegen lives in the separate `dreamcompiler-minibc-c-interp` crate.
//!
//! # Value model
//!
//! Every register slot is a single `uint64_t`.  The interpreter maintains one
//! flat array:
//!
//! ```text
//! uint64_t store[N];
//! ```
//!
//! All operations read from and write to this array.
//!
//! ## Fast-path integer ops
//!
//! `Add`, `Subtract`, `Multiply`, `ShiftLeft`, `BitwiseAnd`, `BitwiseNot`,
//! `Increment` are **fast-path** operations.  They cast their source slots to
//! `uint8_t`, perform the operation on 8-bit values, and store the result back
//! as a `uint64_t`.  This is the cheap path for small-integer arithmetic and
//! works correctly for any slot whose value fits in a byte — which is always
//! true for values produced by `LoadConst`.
//!
//! ## Generic f64 ops
//!
//! `FAdd`, `FSubtract`, `FMultiply`, `FDivide` are **generic** operations.
//! They reinterpret a slot's 64-bit value as an IEEE-754 `double` (via
//! `memcpy`), perform the operation, and write the result back.  A slot loaded
//! with `LoadConst64` carrying the little-endian bits of a `double` value is
//! the canonical input to these ops.
//!
//! ## NaN-boxing ops
//!
//! `BoxPtr`, `UnboxPtr`, `IsFloat`, `GetTag` work on slots treated as NaN-box
//! `uint64_t` values.  See the [NaN-boxing scheme](#nan-boxing-scheme) below.
//!
//! `BoxI64` and `UnboxI64` pack/unpack a 64-bit integer through a caller-managed
//! high-bits table (`MnHiTable`).  The table is kept as a parameter to both the
//! C interpreter and the generated C functions; the Rust interpreter holds it on
//! the [`MiniInterp`] struct.  See the [NaN-boxed 64-bit integer layout] section.
//!
//! # NaN-boxing scheme
//!
//! A NaN-boxed value is a `uint64_t` with the following layout:
//!
//! ```text
//!  63          51 50    48 47                               0
//! ┌──────────────┬────────┬─────────────────────────────────┐
//! │ sign=1  e=7FF│  tag   │           payload               │
//! │ qNaN prefix  │ 3 bits │           48 bits               │
//! └──────────────┴────────┴─────────────────────────────────┘
//! ```
//!
//! **Sentinel mask**: `0xFFF8_0000_0000_0000` — the *negative* quiet-NaN
//! prefix (sign bit = 1, exponent all-ones, quiet bit = 1).  Any slot whose
//! top 13 bits match this mask is a **tagged value**; anything else is a plain
//! IEEE-754 double.
//!
//! **Float NaN canonicalisation**: All NaN float values (positive or negative,
//! quiet or signalling) are normalised to the canonical positive quiet NaN
//! `0x7FF8_0000_0000_0000` by `BoxPtr`/float-producing ops before being
//! stored.  This value does **not** match the sentinel mask and is therefore
//! always treated as a plain float by `IsFloat`.
//!
//! **Tag** (bits 50..48, 3 bits → values 0–7):
//!
//! | Tag | Meaning |
//! |-----|---------|
//! | 0 | Boolean (`false` = payload 0, `true` = payload 1) |
//! | 1 | Null (`null`) |
//! | 2 | Undefined (`undefined`) |
//! | 3 | Pointer / object reference |
//! | 4–7 | Application-defined |
//!
//! The four singleton constants are defined in [`nanbox`]:
//! [`nanbox::NANBOX_FALSE`], [`nanbox::NANBOX_TRUE`],
//! [`nanbox::NANBOX_NULL`], [`nanbox::NANBOX_UNDEF`].
//!
//! **Payload** (bits 47..0, 48 bits):
//!
//! * **32-bit targets** (`sizeof(void*) == 4`): the lower 32 bits hold the
//!   raw pointer directly.
//! * **64-bit targets** (`sizeof(void*) == 8`): the lower 32 bits hold a
//!   **table index** into an external `void* ptr_table[]`.  Callers manage
//!   the table; the interpreter never dereferences it.
//!
//! ## NaN-boxed 64-bit integer (I64) layout
//!
//! 64-bit integer values cannot fit entirely within the 48-bit payload, so
//! they are split: the lower 16 bits are stored inline and the upper 48 bits
//! live in a caller-managed `MnHiTable` addressed by a 32-bit index.
//!
//! ```text
//!  63          51 50    48 47                16 15                0
//! ┌──────────────┬────────┬──────────────────┬───────────────────┐
//! │ 0xFFF8 prefix│ tag=4  │    idx (32 bits) │   lo16 (16 bits)  │
//! │  (NAN_MASK)  │ 3 bits │                  │  stored inline     │
//! └──────────────┴────────┴──────────────────┴───────────────────┘
//! ```
//!
//! * **`lo16`** (bits 15..0): lower 16 bits of the i64, stored inline.
//! * **`idx`** (bits 47..16): 32-bit index into `MnHiTable`;
//!   `hi_table[idx]` holds `(i64 >> 16)` — the upper 48 bits.
//!   The table is kept as a parameter to both the C interpreter and the
//!   generated C functions; the Rust interpreter holds it on [`MiniInterp`].
//!
//! The conventional tag for I64 values is [`nanbox::TAG_I64`] = 4.
//!
//! **Boxing** (`BoxI64`): given a register holding a raw i64 (as `u64` bits),
//! allocates a table slot for the upper 48 bits and produces
//! `NAN_MASK | (TAG_I64 << 48) | (idx << 16) | lo16`.
//!
//! **Unboxing** (`UnboxI64`): reads `hi_table[idx]` and combines with `lo16`
//! to reconstruct the original i64.

use num_enum::{IntoPrimitive, TryFromPrimitive};
pub use portal_pc_asm_common::types::reg::Reg;
#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(feature = "alloc")]
pub mod container;
pub mod ext_op;

// ── NaN-box sentinel constants ────────────────────────────────────────────────

/// Canonical bit patterns for the four MiniBC singleton values.
///
/// Every slot is a `uint64_t` / `u64`.  Slots that do not match the
/// NaN-box sentinel mask (`NAN_MASK`) are plain IEEE-754 `double`s; slots
/// that do match are **tagged values** whose 3-bit tag and 48-bit payload
/// encode a non-numeric JS value.
///
/// # Layout
///
/// ```text
///  63          51 50    48 47                               0
/// ┌──────────────┬────────┬─────────────────────────────────┐
/// │ 0xFFF8 prefix│  tag   │           payload               │
/// │  (NAN_MASK)  │ 3 bits │           48 bits               │
/// └──────────────┴────────┴─────────────────────────────────┘
/// ```
///
/// # Singleton table
///
/// | Constant       | Bits                       | tag | payload | JS meaning |
/// |----------------|----------------------------|-----|---------|------------|
/// | [`NANBOX_FALSE`]| `0xFFF8_0000_0000_0000`   |  0  |    0    | `false`    |
/// | [`NANBOX_TRUE`] | `0xFFF8_0000_0000_0001`   |  0  |    1    | `true`     |
/// | [`NANBOX_NULL`] | `0xFFF9_0000_0000_0000`   |  1  |    0    | `null`     |
/// | [`NANBOX_UNDEF`]| `0xFFFA_0000_0000_0000`   |  2  |    0    | `undefined`|
///
/// # Truthiness
///
/// The conditional ext-ops use `mn_is_truthy(v)`:
///
/// - `false` (`NANBOX_FALSE`): payload = 0 → **falsy**
/// - `true`  (`NANBOX_TRUE`):  payload = 1 → **truthy**  (bottom bit set)
/// - `null`  (`NANBOX_NULL`):  payload = 0 → **falsy**
/// - `undefined` (`NANBOX_UNDEF`): payload = 0 → **falsy**
/// - `0.0` (bits = 0): zero → **falsy**
/// - any other `double`: non-zero float → **truthy**
///
/// The check: a value is truthy iff it is non-zero AND either it is a plain
/// float (`(v & NAN_MASK) != NAN_MASK`) or it has the bottom payload bit set
/// (`v & 1 != 0`):
///
/// ```text
/// mn_is_truthy(v) = (v != 0) && ( !(v & NAN_MASK == NAN_MASK) || (v & 1) )
/// ```
///
/// This correctly handles the five falsy MiniBC values (`false`, `null`,
/// `undefined`, `0.0`, and NaN-box sentinels with zero payload).
#[cfg(feature = "interp")]
pub mod interp;

pub mod nanbox {
    /// Sentinel mask: top 13 bits of any tagged value.
    /// `0xFFF8_0000_0000_0000` — negative quiet-NaN prefix.
    pub const NAN_MASK: u64 = 0xFFF8_0000_0000_0000;

    /// The float NaN canonicalisation target.
    /// Arithmetic NaN results are stored as this value, which is a plain
    /// positive quiet NaN and does **not** match `NAN_MASK`.
    pub const FLOAT_NAN: u64 = 0x7FF8_0000_0000_0000;

    /// `false` — `NAN_MASK | tag=0 | payload=0`.
    /// Bottom bit 0 → falsy under `mn_is_truthy`.
    pub const NANBOX_FALSE: u64 = NAN_MASK; // 0xFFF8_0000_0000_0000

    /// `true` — `NAN_MASK | tag=0 | payload=1`.
    /// Bottom bit 1 → truthy under `mn_is_truthy`.
    pub const NANBOX_TRUE: u64 = NAN_MASK | 1; // 0xFFF8_0000_0000_0001

    /// `null` — `NAN_MASK | tag=1 | payload=0`.
    /// Bottom bit 0 → falsy under `mn_is_truthy`.
    pub const NANBOX_NULL: u64 = NAN_MASK | (1 << 48); // 0xFFF9_0000_0000_0000

    /// `undefined` — `NAN_MASK | tag=2 | payload=0`.
    /// Bottom bit 0 → falsy under `mn_is_truthy`.
    pub const NANBOX_UNDEF: u64 = NAN_MASK | (2 << 48); // 0xFFFA_0000_0000_0000

    /// Conventional tag for NaN-boxed 64-bit integers (i64 / BigInt).
    ///
    /// Layout: `NAN_MASK | (TAG_I64 << 48) | (idx << 16) | lo16`
    /// where `lo16` = lower 16 bits of the i64 and `idx` = 32-bit index into
    /// the caller-managed `MnHiTable`; `table[idx]` = `(i64 >> 16)`.
    pub const TAG_I64: u8 = 4;

    /// Tag for `null` — see the singleton table above.
    const TAG_NULL: u64 = 1;
    /// Tag for `undefined` — see the singleton table above.
    const TAG_UNDEF: u64 = 2;
    /// Tag for a heap object reference (`HeapAlloc`'s own boxed result).
    const TAG_OBJREF: u64 = 3;

    /// Return `true` if `v` is truthy under MiniBC/JS semantics.
    ///
    /// A plain IEEE-754 double is truthy iff non-zero. A tagged value's
    /// truthiness depends on its tag: `null`/`undefined` are always falsy;
    /// an object reference is always truthy (its payload is a heap byte
    /// offset — not a truthiness signal, unlike `true`/`false`'s payload,
    /// so an object happening to land at an even offset must not read as
    /// falsy); any other tagged value (the boolean singletons, and any
    /// application-defined tag 4-7 payload such as a boxed i64) falls back
    /// to the bottom-payload-bit convention `true`/`false` use.
    #[inline]
    pub const fn is_truthy(v: u64) -> bool {
        if (v & NAN_MASK) != NAN_MASK {
            return v != 0;
        }
        match (v >> 48) & 0x7 {
            TAG_NULL | TAG_UNDEF => false,
            TAG_OBJREF => true,
            _ => (v & 1) != 0,
        }
    }
}

// ── Opcode enum ───────────────────────────────────────────────────────────────

#[repr(u8)]
#[derive(
    Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, TryFromPrimitive, IntoPrimitive,
)]
#[cfg_attr(
    feature = "rkyv-impl",
    derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)
)]
#[non_exhaustive]
pub enum MiniBc {
    /// Terminate the interpreter loop.
    Exit = 0xFF,

    // ── Constant loads (0x00–0x01) ────────────────────────────────────────────
    /// `LoadConst(dst: Reg, val: u8)`
    ///
    /// Fast-path constant: store a small integer (0–255) into `store[dst]`.
    /// Equivalent to `LoadConst64` with a zero-extended 8-bit value.
    LoadConst = 0x00,

    /// `LoadConst64(dst: Reg, bits: [u8; 8])`
    ///
    /// Generic constant: store the little-endian 64-bit value `bits` into
    /// `store[dst]`.  Use this for full `double` values or large integers.
    LoadConst64 = 0x01,

    /// `Move(src: Reg, dst: Reg)`
    ///
    /// Copy `store[src]` verbatim into `store[dst]`.  This is a full 64-bit
    /// copy — the slot value is not interpreted or transformed.  Use this for
    /// register-to-register moves, `Just`-identity copies, and block-parameter
    /// shuffles (replacing the old `LoadConst(0) + Add(src, 0, dst)` idiom
    /// which was only correct for 8-bit integer slots).
    Move = 0x02,

    // ── Fast-path integer ops (0x10–0x1F) ────────────────────────────────────
    //
    // All ops in this range truncate operands to `uint8_t` before operating,
    // storing the result as a `uint64_t`.  Correct for values produced by
    // `LoadConst` or previous fast-path ops.
    /// `Add(a: Reg, b: Reg, dst: Reg)`  →  `store[dst] = (u8)store[a] + (u8)store[b]`
    Add = 0x10,
    /// `Subtract(a, b, dst)`  →  `store[dst] = (u8)store[a] - (u8)store[b]`
    Subtract,
    /// `Multiply(a, b, dst)`  →  `store[dst] = (u8)store[a] * (u8)store[b]`
    Multiply,
    /// `ShiftLeft(a, b, dst)`  →  `store[dst] = (u8)store[a] << (u8)store[b]`
    ShiftLeft,
    /// `BitwiseAnd(a, b, dst)`  →  `store[dst] = (u8)store[a] & (u8)store[b]`
    BitwiseAnd,
    /// `BitwiseNot(src, dst)`  →  `store[dst] = (u8)~store[src]`
    BitwiseNot,
    /// `Increment(dst)`  →  `store[dst] = (u8)(store[dst] + 1)`
    Increment,
    /// `ShiftRight(a, b, dst)` (R1, arithmetic/signed) →
    /// `store[dst] = (u16)((i16)store[a] >> (store[b] & 15))`
    ShiftRight = 0x17,
    /// `ShiftRightUnsigned(a, b, dst)` (R1, logical) →
    /// `store[dst] = store[a] >> (store[b] & 15)`
    ShiftRightUnsigned,
    /// `BitwiseOr(a, b, dst)` (R1) → `store[dst] = store[a] | store[b]`
    BitwiseOr,
    /// `BitwiseXor(a, b, dst)` (R1) → `store[dst] = store[a] ^ store[b]`
    BitwiseXor,

    // ── Generic f64 ops (0x20–0x2F) ───────────────────────────────────────────
    //
    // All ops in this range reinterpret their operand slots as `double` via
    // `memcpy`, operate in full IEEE-754 double precision, and write the
    // result back as a `uint64_t` (also via `memcpy`).
    /// `FAdd(a: Reg, b: Reg, dst: Reg)`
    ///
    /// `store[dst] = double(store[a]) + double(store[b])`
    FAdd = 0x20,
    /// `FSubtract(a, b, dst)`
    FSubtract,
    /// `FMultiply(a, b, dst)`
    FMultiply,
    /// `FDivide(a, b, dst)`
    FDivide,
    /// `FModulo(a, b, dst)`
    ///
    /// `store[dst] = double(store[a]) % double(store[b])` — Rust's `%` on
    /// `f64` is IEEE 754 remainder (`fmod`: result takes the sign of the
    /// dividend), matching JS `%` semantics exactly. Placed at `0x2A`
    /// (rather than immediately after `FDivide`) since `Eq` already claims
    /// `0x24` with no gap — still within the "generic f64 ops" `0x20`-`0x2F`
    /// range, just after the comparison family that fills `0x24`-`0x29`.
    FModulo = 0x2A,
    /// `FFloor(src, dst)` — `store[dst] = floor(double(store[src]))`.
    FFloor = 0x2B,
    /// `FTrunc(src, dst)` — `store[dst] = trunc(double(store[src]))`.
    FTrunc = 0x2C,
    /// `FMin(a, b, dst)` — `store[dst] = min(double(store[a]), double(store[b]))`.
    FMin = 0x2D,

    // ── Comparison ops (0x24–0x29) ────────────────────────────────────────────
    //
    // All six produce a proper NaN-boxed JS boolean (`nanbox::NANBOX_TRUE`/
    // `NANBOX_FALSE`), not a raw 0/1 double — so the result can be stored,
    // compared with `===`, or fed straight into `Cond`'s `is_truthy` check
    // with no further conversion. `Eq`/`Neq` compare the raw 64-bit slot bits
    // (works uniformly across doubles, tagged booleans/null/undefined, and
    // pointers — mirrors the CPS-C backend's `{a} == {b}` raw comparison).
    // `Lt`/`Lte`/`Gt`/`Gte` reinterpret both operands as `double` first (mirrors
    // the CPS-C backend's `mn_slot_to_f64(...)` comparisons) since bitwise
    // ordering of two doubles does not match numeric ordering.
    /// `Eq(a: Reg, b: Reg, dst: Reg)` → `store[dst] = (store[a] == store[b]) ? NANBOX_TRUE : NANBOX_FALSE` (raw bits)
    Eq = 0x24,
    /// `Neq(a, b, dst)` → `store[dst] = (store[a] != store[b]) ? NANBOX_TRUE : NANBOX_FALSE` (raw bits)
    Neq,
    /// `Lt(a, b, dst)` → `store[dst] = (double(store[a]) < double(store[b])) ? NANBOX_TRUE : NANBOX_FALSE`
    Lt,
    /// `Lte(a, b, dst)` → `store[dst] = (double(store[a]) <= double(store[b])) ? NANBOX_TRUE : NANBOX_FALSE`
    Lte,
    /// `Gt(a, b, dst)` → `store[dst] = (double(store[a]) > double(store[b])) ? NANBOX_TRUE : NANBOX_FALSE`
    Gt,
    /// `Gte(a, b, dst)` → `store[dst] = (double(store[a]) >= double(store[b])) ? NANBOX_TRUE : NANBOX_FALSE`
    Gte,

    // ── 32-bit integer ops (0x40–0x4F) ───────────────────────────────────────
    //
    // These mirror JavaScript's bitwise operators.  Each op reads its source
    // slots as `double` (via `memcpy`), applies `(int32_t)` or `(uint32_t)`
    // truncation per the JS ToInt32/ToUint32 spec, operates on 32-bit values,
    // then stores the result back as `mn_double_to_slot((double)result)`.
    //
    // Arithmetic (+, -, *) is intentionally absent from the 0x40 range: those
    // are handled by Add32/Subtract32/Multiply32 (0x50 range) for Fast* operations
    // that assume values are already 32-bit integers.
    /// `BitwiseOr32(a, b, dst)` → `store[dst] = double((i32)double(store[a]) | (i32)double(store[b]))`
    BitwiseOr32 = 0x40,
    /// `BitwiseAnd32(a, b, dst)` → `store[dst] = double((i32)double(store[a]) & (i32)double(store[b]))`
    BitwiseAnd32,
    /// `BitwiseXor32(a, b, dst)` → `store[dst] = double((i32)double(store[a]) ^ (i32)double(store[b]))`
    BitwiseXor32,
    /// `BitwiseNot32(src, dst)` → `store[dst] = double(~(i32)double(store[src]))`
    BitwiseNot32,
    /// `ShiftLeft32(a, b, dst)` → `store[dst] = double((i32)double(store[a]) << ((u32)double(store[b]) & 31))`
    ShiftLeft32,
    /// `ShiftRight32(a, b, dst)` (arithmetic / signed `>>`) → `store[dst] = double((i32)double(store[a]) >> ((u32)double(store[b]) & 31))`
    ShiftRight32,
    /// `ShiftRightUnsigned32(a, b, dst)` (logical / unsigned `>>>`) → `store[dst] = double((u32)double(store[a]) >> ((u32)double(store[b]) & 31))`
    ShiftRightUnsigned32,

    // ── 32-bit Fast* ops (0x50–0x5F) ─────────────────────────────────────────
    //
    // Fast* operations assume inputs are already 32-bit integers (no conversion).
    // These perform arithmetic/comparison directly on the bit representation.
    /// `Add32(a, b, dst)` → `store[dst] = double((i32)double(store[a]) + (i32)double(store[b]))`
    Add32 = 0x50,
    /// `Subtract32(a, b, dst)` → `store[dst] = double((i32)double(store[a]) - (i32)double(store[b]))`
    Subtract32,
    /// `Multiply32(a, b, dst)` → `store[dst] = double((i32)double(store[a]) * (i32)double(store[b]))`
    Multiply32,
    /// `Eq32(a, b, dst)` → `store[dst] = double((i32)double(store[a]) == (i32)double(store[b]) ? 1 : 0)`
    Eq32,

    // ── 64-bit integer ops (0x60–0x6F) ───────────────────────────────────────
    //
    // These ops treat slots as raw 64-bit signed integers (`int64_t`/`i64`).
    // Inputs are read as `(int64_t)store[a]`; results are stored as `(uint64_t)result`.
    // No f64 conversion occurs — these are pure 64-bit wrapping integer ops.
    /// `Add64(a, b, dst)` → `store[dst] = (uint64_t)((int64_t)store[a] + (int64_t)store[b])`
    Add64 = 0x60,
    /// `Subtract64(a, b, dst)` → `store[dst] = (uint64_t)((int64_t)store[a] - (int64_t)store[b])`
    Subtract64,
    /// `Multiply64(a, b, dst)` → `store[dst] = (uint64_t)((int64_t)store[a] * (int64_t)store[b])`
    Multiply64,
    /// `BitwiseAnd64(a, b, dst)` → `store[dst] = store[a] & store[b]`
    BitwiseAnd64,
    /// `BitwiseOr64(a, b, dst)` → `store[dst] = store[a] | store[b]`
    BitwiseOr64,
    /// `BitwiseXor64(a, b, dst)` → `store[dst] = store[a] ^ store[b]`
    BitwiseXor64,
    /// `BitwiseNot64(src, dst)` → `store[dst] = ~store[src]`
    BitwiseNot64,
    /// `ShiftLeft64(a, b, dst)` → `store[dst] = (uint64_t)((int64_t)store[a] << (store[b] & 63))`
    ShiftLeft64,
    /// `ShiftRight64(a, b, dst)` (arithmetic) → `store[dst] = (uint64_t)((int64_t)store[a] >> (store[b] & 63))`
    ShiftRight64,
    /// `ShiftRightUnsigned64(a, b, dst)` (logical) → `store[dst] = store[a] >> (store[b] & 63)`
    ShiftRightUnsigned64,
    /// `F64ToI64(src, dst)` — convert f64 slot to raw i64 bits.
    /// `store[dst] = (uint64_t)(int64_t)double(store[src])`
    F64ToI64,
    /// `I64ToF64(src, dst)` — convert raw i64 bits to f64 slot.
    /// `store[dst] = mn_double_to_slot((double)(int64_t)store[src])`
    I64ToF64,

    /// `BoxPtr(src: Reg, tag: u8, dst: Reg)`
    ///
    /// Wraps the pointer/index value held in `store[src]` as a tagged NaN-box
    /// value in `store[dst]`.
    ///
    /// * 32-bit: `store[src]` lower 32 bits = raw pointer.
    /// * 64-bit: `store[src]` lower 32 bits = index into caller's `ptr_table`.
    BoxPtr = 0x30,

    /// `UnboxPtr(src: Reg, dst: Reg)`
    ///
    /// Extracts the pointer/index from `store[src]` into `store[dst]`.
    /// On 32-bit, writes the raw pointer; on 64-bit, writes the 32-bit index.
    UnboxPtr,

    /// `IsFloat(src: Reg, dst: Reg)`
    ///
    /// Writes `1` to `store[dst]` if `store[src]` is a plain `double`
    /// (does not match the NaN-box sentinel), `0` otherwise.
    IsFloat,

    /// `GetTag(src: Reg, dst: Reg)`
    ///
    /// Extracts the 3-bit tag from a NaN-box in `store[src]` and writes it
    /// to `store[dst]`.  Returns `0` for plain float values.
    GetTag,

    // ── NaN-boxed i64 ops (0x34–0x35) ─────────────────────────────────────────
    //
    // These ops encode/decode 64-bit integers through a caller-managed MnHiTable.
    // The lower 16 bits are stored inline; the upper 48 bits live in the table
    // addressed by a 32-bit index.  See the crate-level [NaN-boxed 64-bit integer
    // layout] section for the full bit diagram.
    /// `BoxI64(src: Reg, dst: Reg)`
    ///
    /// Packs a raw i64 (held in `store[src]` as u64 bits) into a NaN-boxed slot:
    /// allocates `mn_hi_table_intern(hi_table, store[src] >> 16)` → `idx`,
    /// then `store[dst] = NAN_MASK | (TAG_I64 << 48) | (idx << 16) | (store[src] & 0xFFFF)`.
    BoxI64 = 0x34,

    /// `UnboxI64(src: Reg, dst: Reg)`
    ///
    /// Reconstructs a raw i64 from a NaN-boxed slot:
    /// `lo16 = store[src] & 0xFFFF; idx = (store[src] >> 16) & 0xFFFF_FFFF;`
    /// `store[dst] = (mn_hi_table_get(hi_table, idx) << 16) | lo16`
    UnboxI64,

    // ── Width-bridge conversions (0x36) ───────────────────────────────────────
    //
    // `Convert(src: Reg, dst: Reg, kind: u8)` changes the register-run width of a
    // *raw integer* value: it gathers `ConvKind::src_form()` registers at `src`,
    // zero/sign-extends or truncates per `kind`, and scatters
    // `ConvKind::dst_form()` registers at `dst`.  This is the only op whose source
    // and destination operands span different register-run widths, so its
    // `reg_form()` is `None` (the run widths come from the `kind` byte, not the
    // opcode).  Representation changes *within* R4 (raw-i64 ↔ f64 ↔ NaN-box) are
    // handled by `F64ToI64`/`I64ToF64`/`BoxI64`/`UnboxI64`, not `Convert`.
    Convert = 0x36,

    // ── Spill ops (0x70–0x71) ─────────────────────────────────────────────────
    //
    // The register allocator uses a flat spill frame — a small side array
    // separate from the main `store[]` — when all registers are live at the
    // same time.  Up to 64 spill slots are supported.
    //
    // The interpreter maintains a `spill_frame[64]` array and the C interpreter
    // header includes a local `uint64_t mn_spill[64]` in the dispatch function.
    /// `SpillStore(src: Reg, slot: u8)`
    ///
    /// Save `store[src]` to `spill_frame[slot]`.  Used by the register
    /// allocator when it must evict a live value to make room for a new result.
    SpillStore = 0x70,

    /// `SpillLoad(slot: u8, dst: Reg)`
    ///
    /// Restore `spill_frame[slot]` into `store[dst]`.  Used by the register
    /// allocator when it needs a spilled value back in a register.
    SpillLoad,

    // ── Call stack ops (0x72–0x73) ────────────────────────────────────────────
    //
    // Unlike the fixed-slot spill frame above, these push/pop a genuine LIFO
    // stack — needed for a non-tail `Call`, which must save any caller
    // register still live after the call and restore it once the callee
    // returns, correctly nested even under recursion (a fixed spill slot
    // would be clobbered by the callee's own use of the same slot number).
    // The interpreter maintains one shared runtime stack for both these ops
    // and `StdExtOp::Call`'s return-address pushes, so a call site's
    // save/call/restore sequence and its return unwind stay correctly LIFO-
    // nested with each other and with any nested calls in between.
    /// `Push(src: Reg)`
    ///
    /// Push `store[src]` onto the runtime call stack.
    Push = 0x72,

    /// `Pop(dst: Reg)`
    ///
    /// Pop the top of the runtime call stack into `store[dst]`.
    Pop,

    // ── Raw-ALU sub-op tables (0x74–0x75) ───────────────────────────────────
    //
    // Raw-word semantics: slots carry uninterpreted bit patterns (no f64
    // mediation, no NaN-boxing); i32 sub-ops read the low 32 bits and write
    // zero-extended results; comparisons produce raw 0/1; divisions and
    // remainders trap (division by zero; `INT_MIN / -1` for signed division).
    /// `AluRaw(a: Reg, b: Reg, dst: Reg, sub: AluRawOp)` — raw three-register
    /// ALU op selected by the stable-tagged `sub` byte.
    AluRaw = 0x74,
    /// `AluUn(src: Reg, dst: Reg, sub: AluUnOp)` — raw unary op selected by
    /// the stable-tagged `sub` byte.
    AluUn = 0x75,

    /// `Trap` — deterministic abnormal exit (`InterpError::Trapped`), for
    /// compiled-code trap paths (unreachable, failed bounds checks in
    /// embedder runtimes).
    Trap = 0x76,
}

/// Sub-op table for [`MiniBc::AluRaw`]. Encoding: the sub-op byte follows the
/// three register operands (`opcode a b dst sub`). Tags are stable: never
/// reassign or reuse a retired tag.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, TryFromPrimitive, IntoPrimitive,
)]
#[cfg_attr(
    feature = "rkyv-impl",
    derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)
)]
#[repr(u8)]
pub enum AluRawOp {
    Add32 = 0x00,
    Sub32 = 0x01,
    Mul32 = 0x02,
    Div32S = 0x03,
    Div32U = 0x04,
    Rem32S = 0x05,
    Rem32U = 0x06,
    And32 = 0x07,
    Or32 = 0x08,
    Xor32 = 0x09,
    Shl32 = 0x0A,
    Shr32S = 0x0B,
    Shr32U = 0x0C,
    Eq32 = 0x0D,
    Ne32 = 0x0E,
    Lt32S = 0x0F,
    Lt32U = 0x10,
    Le32S = 0x11,
    Le32U = 0x12,
    Gt32S = 0x13,
    Gt32U = 0x14,
    Ge32S = 0x15,
    Ge32U = 0x16,
    Div64S = 0x20,
    Div64U = 0x21,
    Rem64S = 0x22,
    Rem64U = 0x23,
    Eq64 = 0x24,
    Ne64 = 0x25,
    Lt64S = 0x26,
    Lt64U = 0x27,
    Le64S = 0x28,
    Le64U = 0x29,
    Gt64S = 0x2A,
    Gt64U = 0x2B,
    Ge64S = 0x2C,
    Ge64U = 0x2D,
    F32Add = 0x40,
    F32Sub = 0x41,
    F32Mul = 0x42,
    F32Div = 0x43,
    F32Eq = 0x44,
    F32Ne = 0x45,
    F32Lt = 0x46,
    F32Le = 0x47,
    F32Gt = 0x48,
    F32Ge = 0x49,
    F64Max = 0x60,
    F64Eq = 0x61,
    F64Ne = 0x62,
    F64Lt = 0x63,
    F64Le = 0x64,
    F64Gt = 0x65,
    F64Ge = 0x66,
}

impl AluRawOp {
    /// Decode a sub-op byte; `None` for unassigned tags.
    pub fn from_byte(b: u8) -> Option<Self> {
        Some(match b {
            0x00 => Self::Add32,
            0x01 => Self::Sub32,
            0x02 => Self::Mul32,
            0x03 => Self::Div32S,
            0x04 => Self::Div32U,
            0x05 => Self::Rem32S,
            0x06 => Self::Rem32U,
            0x07 => Self::And32,
            0x08 => Self::Or32,
            0x09 => Self::Xor32,
            0x0A => Self::Shl32,
            0x0B => Self::Shr32S,
            0x0C => Self::Shr32U,
            0x0D => Self::Eq32,
            0x0E => Self::Ne32,
            0x0F => Self::Lt32S,
            0x10 => Self::Lt32U,
            0x11 => Self::Le32S,
            0x12 => Self::Le32U,
            0x13 => Self::Gt32S,
            0x14 => Self::Gt32U,
            0x15 => Self::Ge32S,
            0x16 => Self::Ge32U,
            0x20 => Self::Div64S,
            0x21 => Self::Div64U,
            0x22 => Self::Rem64S,
            0x23 => Self::Rem64U,
            0x24 => Self::Eq64,
            0x25 => Self::Ne64,
            0x26 => Self::Lt64S,
            0x27 => Self::Lt64U,
            0x28 => Self::Le64S,
            0x29 => Self::Le64U,
            0x2A => Self::Gt64S,
            0x2B => Self::Gt64U,
            0x2C => Self::Ge64S,
            0x2D => Self::Ge64U,
            0x40 => Self::F32Add,
            0x41 => Self::F32Sub,
            0x42 => Self::F32Mul,
            0x43 => Self::F32Div,
            0x44 => Self::F32Eq,
            0x45 => Self::F32Ne,
            0x46 => Self::F32Lt,
            0x47 => Self::F32Le,
            0x48 => Self::F32Gt,
            0x49 => Self::F32Ge,
            0x60 => Self::F64Max,
            0x61 => Self::F64Eq,
            0x62 => Self::F64Ne,
            0x63 => Self::F64Lt,
            0x64 => Self::F64Le,
            0x65 => Self::F64Gt,
            0x66 => Self::F64Ge,
            _ => return None,
        })
    }
}

/// Sub-op table for [`MiniBc::AluUn`]. Encoding: the sub-op byte follows the
/// two register operands (`opcode src dst sub`). Trapping truncations trap on
/// NaN and out-of-range inputs; saturating truncations follow wasm
/// `trunc_sat`. Tags are stable: never reassign or reuse a retired tag.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, TryFromPrimitive, IntoPrimitive,
)]
#[cfg_attr(
    feature = "rkyv-impl",
    derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)
)]
#[repr(u8)]
pub enum AluUnOp {
    Eqz32 = 0x00,
    Eqz64 = 0x01,
    WrapI64ToI32 = 0x02,
    ExtI32SToI64 = 0x03,
    ExtI32UToI64 = 0x04,
    Ext8SToI32 = 0x05,
    Ext8UToI32 = 0x06,
    Ext16SToI32 = 0x07,
    Ext16UToI32 = 0x08,
    TruncF64ToI32S = 0x10,
    TruncF64ToI32U = 0x11,
    TruncF64ToI64S = 0x12,
    TruncF64ToI64U = 0x13,
    TruncSatF64ToI32S = 0x14,
    TruncSatF64ToI32U = 0x15,
    TruncSatF64ToI64S = 0x16,
    TruncSatF64ToI64U = 0x17,
    F32DemoteF64 = 0x20,
    F64PromoteF32 = 0x21,
    F32Abs = 0x22,
    F64Abs = 0x23,
    F64Ceil = 0x24,
    F64Sqrt = 0x25,
    F64Nearest = 0x26,
    F64Neg = 0x27,
    ConvertI32SToF64 = 0x30,
    ConvertI32UToF64 = 0x31,
    ConvertI64SToF64 = 0x32,
    ConvertI64UToF64 = 0x33,
}

impl AluUnOp {
    /// Decode a sub-op byte; `None` for unassigned tags.
    pub fn from_byte(b: u8) -> Option<Self> {
        Some(match b {
            0x00 => Self::Eqz32,
            0x01 => Self::Eqz64,
            0x02 => Self::WrapI64ToI32,
            0x03 => Self::ExtI32SToI64,
            0x04 => Self::ExtI32UToI64,
            0x05 => Self::Ext8SToI32,
            0x06 => Self::Ext8UToI32,
            0x07 => Self::Ext16SToI32,
            0x08 => Self::Ext16UToI32,
            0x10 => Self::TruncF64ToI32S,
            0x11 => Self::TruncF64ToI32U,
            0x12 => Self::TruncF64ToI64S,
            0x13 => Self::TruncF64ToI64U,
            0x14 => Self::TruncSatF64ToI32S,
            0x15 => Self::TruncSatF64ToI32U,
            0x16 => Self::TruncSatF64ToI64S,
            0x17 => Self::TruncSatF64ToI64U,
            0x20 => Self::F32DemoteF64,
            0x21 => Self::F64PromoteF32,
            0x22 => Self::F32Abs,
            0x23 => Self::F64Abs,
            0x24 => Self::F64Ceil,
            0x25 => Self::F64Sqrt,
            0x26 => Self::F64Nearest,
            0x27 => Self::F64Neg,
            0x30 => Self::ConvertI32SToF64,
            0x31 => Self::ConvertI32UToF64,
            0x32 => Self::ConvertI64SToF64,
            0x33 => Self::ConvertI64UToF64,
            _ => return None,
        })
    }
}

// ── Register form (16-bit-register store model) ───────────────────────────────

/// How many contiguous 16-bit registers a value occupies.
///
/// MiniBC's store is an array of 16-bit registers. A value wider than 16 bits
/// lives in a contiguous run of registers (little-endian: `reg[base]` holds the
/// low 16 bits). Each operation reads and writes its operands as a run of this
/// many registers, starting at the 1-byte base register named by the operand.
#[repr(u8)]
#[derive(
    Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, TryFromPrimitive, IntoPrimitive,
)]
#[cfg_attr(
    feature = "rkyv-impl",
    derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)
)]
pub enum RegForm {
    /// 1 register — a 16-bit value.
    R1 = 0,
    /// 2 contiguous registers — a 32-bit value.
    R2 = 1,
    /// 4 contiguous registers — a 64-bit value (raw i64 or a NaN-boxed `double`).
    R4 = 2,
}

impl RegForm {
    /// Number of contiguous registers in this form (1, 2, or 4).
    #[inline]
    pub fn regs(self) -> usize {
        match self {
            RegForm::R1 => 1,
            RegForm::R2 => 2,
            RegForm::R4 => 4,
        }
    }

    /// Smallest form that holds a `width`-bit value: ≤16 → R1, ≤32 → R2, else R4.
    #[inline]
    pub fn for_width(width: u8) -> RegForm {
        if width <= 16 {
            RegForm::R1
        } else if width <= 32 {
            RegForm::R2
        } else {
            RegForm::R4
        }
    }

    /// Bit-width of this form's value (16, 32, or 64).
    #[inline]
    pub fn width_bits(self) -> u32 {
        match self {
            RegForm::R1 => 16,
            RegForm::R2 => 32,
            RegForm::R4 => 64,
        }
    }
}

// ── Width-bridge conversion kinds ─────────────────────────────────────────────

/// The source→destination register-run conversion performed by [`MiniBc::Convert`].
///
/// `Convert` bridges a *raw integer* value between register-run widths. Widening
/// either zero-extends (unsigned source) or sign-extends (signed source) into the
/// high registers of the destination run; narrowing drops the high registers
/// (low bits preserved). The R4 produced/consumed here is the **raw-i64**
/// representation, not a NaN-boxed `double` — pair with `I64ToF64`/`F64ToI64`
/// (and `BoxI64`/`UnboxI64`) for the float/NaN-box bridges.
#[repr(u8)]
#[derive(
    Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, TryFromPrimitive, IntoPrimitive,
)]
#[cfg_attr(
    feature = "rkyv-impl",
    derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)
)]
pub enum ConvKind {
    /// R1 → R2, zero-extend (unsigned 16-bit source).
    WidenR1ToR2Zero = 0,
    /// R1 → R2, sign-extend (signed 16-bit source).
    WidenR1ToR2Sign = 1,
    /// R2 → R4, zero-extend (unsigned 32-bit source).
    WidenR2ToR4Zero = 2,
    /// R2 → R4, sign-extend (signed 32-bit source).
    WidenR2ToR4Sign = 3,
    /// R1 → R4, zero-extend (unsigned 16-bit source).
    WidenR1ToR4Zero = 4,
    /// R1 → R4, sign-extend (signed 16-bit source).
    WidenR1ToR4Sign = 5,
    /// R2 → R1, truncate to the low 16 bits.
    NarrowR2ToR1 = 6,
    /// R4 → R2, truncate to the low 32 bits.
    NarrowR4ToR2 = 7,
    /// R4 → R1, truncate to the low 16 bits.
    NarrowR4ToR1 = 8,
}

impl ConvKind {
    /// Register-run width gathered at the `src` operand.
    #[inline]
    pub fn src_form(self) -> RegForm {
        use ConvKind::*;
        match self {
            WidenR1ToR2Zero | WidenR1ToR2Sign | WidenR1ToR4Zero | WidenR1ToR4Sign => RegForm::R1,
            WidenR2ToR4Zero | WidenR2ToR4Sign | NarrowR2ToR1 => RegForm::R2,
            NarrowR4ToR2 | NarrowR4ToR1 => RegForm::R4,
        }
    }

    /// Register-run width scattered at the `dst` operand.
    #[inline]
    pub fn dst_form(self) -> RegForm {
        use ConvKind::*;
        match self {
            NarrowR2ToR1 | NarrowR4ToR1 => RegForm::R1,
            WidenR1ToR2Zero | WidenR1ToR2Sign | NarrowR4ToR2 => RegForm::R2,
            WidenR2ToR4Zero | WidenR2ToR4Sign | WidenR1ToR4Zero | WidenR1ToR4Sign => RegForm::R4,
        }
    }

    /// `true` if widening sign-extends; `false` if it zero-extends or this is a
    /// narrowing (truncation, where signedness is irrelevant).
    #[inline]
    pub fn is_signed(self) -> bool {
        use ConvKind::*;
        matches!(self, WidenR1ToR2Sign | WidenR2ToR4Sign | WidenR1ToR4Sign)
    }
}

impl MiniBc {
    /// The register-run width each register operand of this opcode spans.
    ///
    /// `None` for opcodes whose operand width is not fixed by the opcode itself:
    /// `Exit`, `Move`/spills (width is the moved value's, supplied by the
    /// allocator via the width-specific encoding), and the constant loads
    /// (`LoadConst` writes R1, `LoadConst64` writes R4 — handled at emit time).
    pub fn reg_form(self) -> Option<RegForm> {
        use MiniBc::*;
        Some(match self {
            // Fast-path integer ops — 16-bit, one register.
            Add | Subtract | Multiply | ShiftLeft | ShiftRight | ShiftRightUnsigned
            | BitwiseAnd | BitwiseOr | BitwiseXor | BitwiseNot | Increment => RegForm::R1,
            // 32-bit (JS ToInt32/ToUint32) ops — two registers.
            BitwiseOr32 | BitwiseAnd32 | BitwiseXor32 | BitwiseNot32 | ShiftLeft32
            | ShiftRight32 | ShiftRightUnsigned32 | Add32 | Subtract32 | Multiply32 | Eq32 => {
                RegForm::R2
            }
            // 64-bit raw, f64, and NaN-box ops — four registers (a full 64-bit slot).
            FAdd | FSubtract | FMultiply | FDivide | FModulo | FFloor | FTrunc | FMin | Eq
            | Neq | Lt | Lte | Gt | Gte | Add64 | Subtract64 | Multiply64 | BitwiseAnd64
            | BitwiseOr64 | BitwiseXor64 | BitwiseNot64 | ShiftLeft64 | ShiftRight64
            | ShiftRightUnsigned64 | F64ToI64 | I64ToF64 | BoxPtr | UnboxPtr | IsFloat | GetTag
            | BoxI64 | UnboxI64 | AluRaw | AluUn => RegForm::R4,
            Trap => RegForm::R4,
            // Operand width not fixed by the opcode (`Convert`'s src/dst run
            // widths come from its `ConvKind` byte; the rest are operand- or
            // emit-determined).
            Exit | LoadConst | LoadConst64 | Move | Convert | SpillStore | SpillLoad | Push
            | Pop => return None,
        })
    }
}

// ── Instruction enum ──────────────────────────────────────────────────────────

/// A decoded MiniBC instruction.
///
/// Each variant carries its operands by value.  The `[u8; 8]` payload in
/// `LoadConst64` is the little-endian byte representation of a `uint64_t`
/// or a `double` bit pattern — the bytecode level never distinguishes between
/// the two; the distinction is purely in which ops consume the slot.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
#[cfg_attr(
    feature = "rkyv-impl",
    derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)
)]
#[non_exhaustive]
pub enum MiniOp {
    Exit,
    // Constant loads
    LoadConst(Reg, u8),
    LoadConst64(Reg, [u8; 8]),
    /// Move(src, dst, form) — copy the `form`-sized register run from `src` to
    /// `dst`. The form selects how many contiguous 16-bit regs are copied (1/2/4),
    /// so a copy never reads or clobbers a packed neighbour's registers.
    Move(Reg, Reg, RegForm),
    // Fast-path integer ops
    Add(Reg, Reg, Reg),
    Subtract(Reg, Reg, Reg),
    Multiply(Reg, Reg, Reg),
    ShiftLeft(Reg, Reg, Reg),
    ShiftRight(Reg, Reg, Reg),
    ShiftRightUnsigned(Reg, Reg, Reg),
    BitwiseAnd(Reg, Reg, Reg),
    BitwiseOr(Reg, Reg, Reg),
    BitwiseXor(Reg, Reg, Reg),
    BitwiseNot(Reg, Reg),
    Increment(Reg),
    // Generic f64 ops
    FAdd(Reg, Reg, Reg),
    FSubtract(Reg, Reg, Reg),
    FMultiply(Reg, Reg, Reg),
    FDivide(Reg, Reg, Reg),
    FModulo(Reg, Reg, Reg),
    FFloor(Reg, Reg),
    FTrunc(Reg, Reg),
    FMin(Reg, Reg, Reg),
    // Comparison ops (produce a NaN-boxed JS boolean, not raw 0/1)
    Eq(Reg, Reg, Reg),
    Neq(Reg, Reg, Reg),
    Lt(Reg, Reg, Reg),
    Lte(Reg, Reg, Reg),
    Gt(Reg, Reg, Reg),
    Gte(Reg, Reg, Reg),
    // 32-bit integer ops
    BitwiseOr32(Reg, Reg, Reg),
    BitwiseAnd32(Reg, Reg, Reg),
    BitwiseXor32(Reg, Reg, Reg),
    BitwiseNot32(Reg, Reg),
    ShiftLeft32(Reg, Reg, Reg),
    ShiftRight32(Reg, Reg, Reg),
    ShiftRightUnsigned32(Reg, Reg, Reg),
    // 32-bit Fast* ops (assume inputs are already 32-bit integers)
    Add32(Reg, Reg, Reg),
    Subtract32(Reg, Reg, Reg),
    Multiply32(Reg, Reg, Reg),
    Eq32(Reg, Reg, Reg),
    // 64-bit integer ops (raw i64/u64 semantics, no f64 conversion)
    Add64(Reg, Reg, Reg),
    Subtract64(Reg, Reg, Reg),
    Multiply64(Reg, Reg, Reg),
    BitwiseAnd64(Reg, Reg, Reg),
    BitwiseOr64(Reg, Reg, Reg),
    BitwiseXor64(Reg, Reg, Reg),
    BitwiseNot64(Reg, Reg),
    ShiftLeft64(Reg, Reg, Reg),
    ShiftRight64(Reg, Reg, Reg),
    ShiftRightUnsigned64(Reg, Reg, Reg),
    F64ToI64(Reg, Reg),
    I64ToF64(Reg, Reg),
    // NaN-box ops
    /// BoxPtr(src, tag, dst)
    BoxPtr(Reg, u8, Reg),
    UnboxPtr(Reg, Reg),
    IsFloat(Reg, Reg),
    GetTag(Reg, Reg),
    // NaN-boxed i64 ops
    /// BoxI64(src, dst) — box raw i64 via MnHiTable
    BoxI64(Reg, Reg),
    /// UnboxI64(src, dst) — unbox NaN-boxed i64 via MnHiTable
    UnboxI64(Reg, Reg),
    // Width-bridge conversion
    /// Convert(src, dst, kind) — widen/narrow a raw integer between register-run
    /// widths per `kind`. `src` spans `kind.src_form()` regs, `dst` spans
    /// `kind.dst_form()` regs.
    Convert(Reg, Reg, ConvKind),
    // ── Spill ops ─────────────────────────────────────────────────────────────
    /// SpillStore(src, slot, form) — save the `form`-sized run at `src` to
    /// spill_frame[slot].
    SpillStore(Reg, u8, RegForm),
    /// SpillLoad(slot, dst, form) — restore spill_frame[slot] into the
    /// `form`-sized run at `dst`.
    SpillLoad(u8, Reg, RegForm),
    // ── Call stack ops ────────────────────────────────────────────────────────
    /// Push(src, form) — push the `form`-sized run at `src` onto the runtime
    /// call stack.
    Push(Reg, RegForm),
    /// Pop(dst, form) — pop the runtime call stack into the `form`-sized run
    /// at `dst`.
    Pop(Reg, RegForm),
    /// `AluRaw(a, b, dst, sub)` — raw-word three-register ALU op (see
    /// [`AluRawOp`]). All operands are R4 runs.
    AluRaw(Reg, Reg, Reg, AluRawOp),
    /// `AluUn(src, dst, sub)` — raw-word unary op (see [`AluUnOp`]). All
    /// operands are R4 runs.
    AluUn(Reg, Reg, AluUnOp),
    /// Deterministic trap (see [`MiniBc::Trap`]).
    Trap,
}

// ── Encode / Decode primitives ────────────────────────────────────────────────

pub trait Decode {
    fn decode(iter: &mut (dyn Iterator<Item = (u32, u8)> + '_)) -> Option<Self>
    where
        Self: Sized;
}
impl Decode for u8 {
    fn decode(iter: &mut (dyn Iterator<Item = (u32, u8)> + '_)) -> Option<Self> {
        iter.next().map(|(_, b)| b)
    }
}
impl Decode for Reg {
    fn decode(iter: &mut (dyn Iterator<Item = (u32, u8)> + '_)) -> Option<Self> {
        Some(Reg(u8::decode(iter)?))
    }
}
impl Decode for ConvKind {
    fn decode(iter: &mut (dyn Iterator<Item = (u32, u8)> + '_)) -> Option<Self> {
        ConvKind::try_from(u8::decode(iter)?).ok()
    }
}
impl Decode for RegForm {
    fn decode(iter: &mut (dyn Iterator<Item = (u32, u8)> + '_)) -> Option<Self> {
        RegForm::try_from(u8::decode(iter)?).ok()
    }
}
impl Decode for MiniBc {
    fn decode(iter: &mut (dyn Iterator<Item = (u32, u8)> + '_)) -> Option<Self> {
        let (_, b) = iter.next()?;
        MiniBc::try_from(b).ok()
    }
}
impl Decode for [u8; 8] {
    fn decode(iter: &mut (dyn Iterator<Item = (u32, u8)> + '_)) -> Option<Self> {
        let mut buf = [0u8; 8];
        for slot in &mut buf {
            *slot = u8::decode(iter)?;
        }
        Some(buf)
    }
}

pub trait Encode {
    fn encode(&self, pc: u32, out: &mut (dyn FnMut(u8) + '_)) -> u32;
}
impl Encode for u8 {
    fn encode(&self, pc: u32, out: &mut (dyn FnMut(u8) + '_)) -> u32 {
        out(*self);
        pc + 1
    }
}
impl Encode for Reg {
    fn encode(&self, pc: u32, out: &mut (dyn FnMut(u8) + '_)) -> u32 {
        self.0.encode(pc, out)
    }
}
impl Encode for ConvKind {
    fn encode(&self, pc: u32, out: &mut (dyn FnMut(u8) + '_)) -> u32 {
        u8::from(*self).encode(pc, out)
    }
}
impl Encode for RegForm {
    fn encode(&self, pc: u32, out: &mut (dyn FnMut(u8) + '_)) -> u32 {
        u8::from(*self).encode(pc, out)
    }
}
impl Encode for MiniBc {
    fn encode(&self, pc: u32, out: &mut (dyn FnMut(u8) + '_)) -> u32 {
        (*self as u8).encode(pc, out)
    }
}
impl Encode for [u8; 8] {
    fn encode(&self, mut pc: u32, out: &mut (dyn FnMut(u8) + '_)) -> u32 {
        for &b in self {
            pc = b.encode(pc, out);
        }
        pc
    }
}
impl<T: Encode> Encode for [T] {
    fn encode(&self, mut pc: u32, out: &mut (dyn FnMut(u8) + '_)) -> u32 {
        for i in self {
            pc = i.encode(pc, out);
        }
        pc
    }
}
impl<T: Encode + ?Sized> Encode for &'_ T {
    fn encode(&self, pc: u32, out: &mut (dyn FnMut(u8) + '_)) -> u32 {
        (**self).encode(pc, out)
    }
}

// ── MiniOp Decode ─────────────────────────────────────────────────────────────

impl Decode for MiniOp {
    fn decode(iter: &mut (dyn Iterator<Item = (u32, u8)> + '_)) -> Option<Self> {
        let bc = MiniBc::decode(iter)?;
        match bc {
            MiniBc::Exit => Some(MiniOp::Exit),
            MiniBc::LoadConst => Some(MiniOp::LoadConst(Reg::decode(iter)?, u8::decode(iter)?)),
            MiniBc::LoadConst64 => Some(MiniOp::LoadConst64(
                Reg::decode(iter)?,
                <[u8; 8]>::decode(iter)?,
            )),
            MiniBc::Move => Some(MiniOp::Move(
                Reg::decode(iter)?,
                Reg::decode(iter)?,
                RegForm::decode(iter)?,
            )),
            MiniBc::Add => Some(MiniOp::Add(
                Reg::decode(iter)?,
                Reg::decode(iter)?,
                Reg::decode(iter)?,
            )),
            MiniBc::Subtract => Some(MiniOp::Subtract(
                Reg::decode(iter)?,
                Reg::decode(iter)?,
                Reg::decode(iter)?,
            )),
            MiniBc::Multiply => Some(MiniOp::Multiply(
                Reg::decode(iter)?,
                Reg::decode(iter)?,
                Reg::decode(iter)?,
            )),
            MiniBc::ShiftLeft => Some(MiniOp::ShiftLeft(
                Reg::decode(iter)?,
                Reg::decode(iter)?,
                Reg::decode(iter)?,
            )),
            MiniBc::ShiftRight => Some(MiniOp::ShiftRight(
                Reg::decode(iter)?,
                Reg::decode(iter)?,
                Reg::decode(iter)?,
            )),
            MiniBc::ShiftRightUnsigned => Some(MiniOp::ShiftRightUnsigned(
                Reg::decode(iter)?,
                Reg::decode(iter)?,
                Reg::decode(iter)?,
            )),
            MiniBc::BitwiseAnd => Some(MiniOp::BitwiseAnd(
                Reg::decode(iter)?,
                Reg::decode(iter)?,
                Reg::decode(iter)?,
            )),
            MiniBc::BitwiseOr => Some(MiniOp::BitwiseOr(
                Reg::decode(iter)?,
                Reg::decode(iter)?,
                Reg::decode(iter)?,
            )),
            MiniBc::BitwiseXor => Some(MiniOp::BitwiseXor(
                Reg::decode(iter)?,
                Reg::decode(iter)?,
                Reg::decode(iter)?,
            )),
            MiniBc::BitwiseNot => Some(MiniOp::BitwiseNot(Reg::decode(iter)?, Reg::decode(iter)?)),
            MiniBc::Increment => Some(MiniOp::Increment(Reg::decode(iter)?)),
            MiniBc::FAdd => Some(MiniOp::FAdd(
                Reg::decode(iter)?,
                Reg::decode(iter)?,
                Reg::decode(iter)?,
            )),
            MiniBc::FSubtract => Some(MiniOp::FSubtract(
                Reg::decode(iter)?,
                Reg::decode(iter)?,
                Reg::decode(iter)?,
            )),
            MiniBc::FMultiply => Some(MiniOp::FMultiply(
                Reg::decode(iter)?,
                Reg::decode(iter)?,
                Reg::decode(iter)?,
            )),
            MiniBc::FDivide => Some(MiniOp::FDivide(
                Reg::decode(iter)?,
                Reg::decode(iter)?,
                Reg::decode(iter)?,
            )),
            MiniBc::FModulo => Some(MiniOp::FModulo(
                Reg::decode(iter)?,
                Reg::decode(iter)?,
                Reg::decode(iter)?,
            )),
            MiniBc::FFloor => Some(MiniOp::FFloor(Reg::decode(iter)?, Reg::decode(iter)?)),
            MiniBc::FTrunc => Some(MiniOp::FTrunc(Reg::decode(iter)?, Reg::decode(iter)?)),
            MiniBc::FMin => Some(MiniOp::FMin(
                Reg::decode(iter)?,
                Reg::decode(iter)?,
                Reg::decode(iter)?,
            )),
            MiniBc::Eq => Some(MiniOp::Eq(
                Reg::decode(iter)?,
                Reg::decode(iter)?,
                Reg::decode(iter)?,
            )),
            MiniBc::Neq => Some(MiniOp::Neq(
                Reg::decode(iter)?,
                Reg::decode(iter)?,
                Reg::decode(iter)?,
            )),
            MiniBc::Lt => Some(MiniOp::Lt(
                Reg::decode(iter)?,
                Reg::decode(iter)?,
                Reg::decode(iter)?,
            )),
            MiniBc::Lte => Some(MiniOp::Lte(
                Reg::decode(iter)?,
                Reg::decode(iter)?,
                Reg::decode(iter)?,
            )),
            MiniBc::Gt => Some(MiniOp::Gt(
                Reg::decode(iter)?,
                Reg::decode(iter)?,
                Reg::decode(iter)?,
            )),
            MiniBc::Gte => Some(MiniOp::Gte(
                Reg::decode(iter)?,
                Reg::decode(iter)?,
                Reg::decode(iter)?,
            )),
            MiniBc::BitwiseOr32 => Some(MiniOp::BitwiseOr32(
                Reg::decode(iter)?,
                Reg::decode(iter)?,
                Reg::decode(iter)?,
            )),
            MiniBc::BitwiseAnd32 => Some(MiniOp::BitwiseAnd32(
                Reg::decode(iter)?,
                Reg::decode(iter)?,
                Reg::decode(iter)?,
            )),
            MiniBc::BitwiseXor32 => Some(MiniOp::BitwiseXor32(
                Reg::decode(iter)?,
                Reg::decode(iter)?,
                Reg::decode(iter)?,
            )),
            MiniBc::BitwiseNot32 => {
                Some(MiniOp::BitwiseNot32(Reg::decode(iter)?, Reg::decode(iter)?))
            }
            MiniBc::ShiftLeft32 => Some(MiniOp::ShiftLeft32(
                Reg::decode(iter)?,
                Reg::decode(iter)?,
                Reg::decode(iter)?,
            )),
            MiniBc::ShiftRight32 => Some(MiniOp::ShiftRight32(
                Reg::decode(iter)?,
                Reg::decode(iter)?,
                Reg::decode(iter)?,
            )),
            MiniBc::ShiftRightUnsigned32 => Some(MiniOp::ShiftRightUnsigned32(
                Reg::decode(iter)?,
                Reg::decode(iter)?,
                Reg::decode(iter)?,
            )),
            MiniBc::Add32 => Some(MiniOp::Add32(
                Reg::decode(iter)?,
                Reg::decode(iter)?,
                Reg::decode(iter)?,
            )),
            MiniBc::Subtract32 => Some(MiniOp::Subtract32(
                Reg::decode(iter)?,
                Reg::decode(iter)?,
                Reg::decode(iter)?,
            )),
            MiniBc::Multiply32 => Some(MiniOp::Multiply32(
                Reg::decode(iter)?,
                Reg::decode(iter)?,
                Reg::decode(iter)?,
            )),
            MiniBc::Eq32 => Some(MiniOp::Eq32(
                Reg::decode(iter)?,
                Reg::decode(iter)?,
                Reg::decode(iter)?,
            )),
            MiniBc::Add64 => Some(MiniOp::Add64(
                Reg::decode(iter)?,
                Reg::decode(iter)?,
                Reg::decode(iter)?,
            )),
            MiniBc::Subtract64 => Some(MiniOp::Subtract64(
                Reg::decode(iter)?,
                Reg::decode(iter)?,
                Reg::decode(iter)?,
            )),
            MiniBc::Multiply64 => Some(MiniOp::Multiply64(
                Reg::decode(iter)?,
                Reg::decode(iter)?,
                Reg::decode(iter)?,
            )),
            MiniBc::BitwiseAnd64 => Some(MiniOp::BitwiseAnd64(
                Reg::decode(iter)?,
                Reg::decode(iter)?,
                Reg::decode(iter)?,
            )),
            MiniBc::BitwiseOr64 => Some(MiniOp::BitwiseOr64(
                Reg::decode(iter)?,
                Reg::decode(iter)?,
                Reg::decode(iter)?,
            )),
            MiniBc::BitwiseXor64 => Some(MiniOp::BitwiseXor64(
                Reg::decode(iter)?,
                Reg::decode(iter)?,
                Reg::decode(iter)?,
            )),
            MiniBc::BitwiseNot64 => {
                Some(MiniOp::BitwiseNot64(Reg::decode(iter)?, Reg::decode(iter)?))
            }
            MiniBc::ShiftLeft64 => Some(MiniOp::ShiftLeft64(
                Reg::decode(iter)?,
                Reg::decode(iter)?,
                Reg::decode(iter)?,
            )),
            MiniBc::ShiftRight64 => Some(MiniOp::ShiftRight64(
                Reg::decode(iter)?,
                Reg::decode(iter)?,
                Reg::decode(iter)?,
            )),
            MiniBc::ShiftRightUnsigned64 => Some(MiniOp::ShiftRightUnsigned64(
                Reg::decode(iter)?,
                Reg::decode(iter)?,
                Reg::decode(iter)?,
            )),
            MiniBc::F64ToI64 => Some(MiniOp::F64ToI64(Reg::decode(iter)?, Reg::decode(iter)?)),
            MiniBc::I64ToF64 => Some(MiniOp::I64ToF64(Reg::decode(iter)?, Reg::decode(iter)?)),
            MiniBc::BoxPtr => Some(MiniOp::BoxPtr(
                Reg::decode(iter)?,
                u8::decode(iter)?,
                Reg::decode(iter)?,
            )),
            MiniBc::UnboxPtr => Some(MiniOp::UnboxPtr(Reg::decode(iter)?, Reg::decode(iter)?)),
            MiniBc::IsFloat => Some(MiniOp::IsFloat(Reg::decode(iter)?, Reg::decode(iter)?)),
            MiniBc::GetTag => Some(MiniOp::GetTag(Reg::decode(iter)?, Reg::decode(iter)?)),
            MiniBc::BoxI64 => Some(MiniOp::BoxI64(Reg::decode(iter)?, Reg::decode(iter)?)),
            MiniBc::UnboxI64 => Some(MiniOp::UnboxI64(Reg::decode(iter)?, Reg::decode(iter)?)),
            MiniBc::Convert => Some(MiniOp::Convert(
                Reg::decode(iter)?,
                Reg::decode(iter)?,
                ConvKind::decode(iter)?,
            )),
            MiniBc::SpillStore => Some(MiniOp::SpillStore(
                Reg::decode(iter)?,
                u8::decode(iter)?,
                RegForm::decode(iter)?,
            )),
            MiniBc::SpillLoad => Some(MiniOp::SpillLoad(
                u8::decode(iter)?,
                Reg::decode(iter)?,
                RegForm::decode(iter)?,
            )),
            MiniBc::Push => Some(MiniOp::Push(Reg::decode(iter)?, RegForm::decode(iter)?)),
            MiniBc::Pop => Some(MiniOp::Pop(Reg::decode(iter)?, RegForm::decode(iter)?)),
            MiniBc::AluRaw => {
                let a = Reg::decode(iter)?;
                let b = Reg::decode(iter)?;
                let c = Reg::decode(iter)?;
                let sub = u8::decode(iter).and_then(AluRawOp::from_byte)?;
                Some(MiniOp::AluRaw(a, b, c, sub))
            }
            MiniBc::Trap => Some(MiniOp::Trap),
            MiniBc::AluUn => {
                let a = Reg::decode(iter)?;
                let b = Reg::decode(iter)?;
                let sub = u8::decode(iter).and_then(AluUnOp::from_byte)?;
                Some(MiniOp::AluUn(a, b, sub))
            }
        }
    }
}

// ── MiniOp Encode ─────────────────────────────────────────────────────────────

impl Encode for MiniOp {
    fn encode(&self, pc: u32, out: &mut (dyn FnMut(u8) + '_)) -> u32 {
        macro_rules! op3 {
            ($bc:expr, $a:expr, $b:expr, $c:expr) => {{
                let pc = $bc.encode(pc, out);
                let pc = $a.encode(pc, out);
                let pc = $b.encode(pc, out);
                $c.encode(pc, out)
            }};
        }
        macro_rules! op2 {
            ($bc:expr, $a:expr, $b:expr) => {{
                let pc = $bc.encode(pc, out);
                let pc = $a.encode(pc, out);
                $b.encode(pc, out)
            }};
        }
        match self {
            MiniOp::Exit => MiniBc::Exit.encode(pc, out),
            MiniOp::LoadConst(a, b) => op2!(MiniBc::LoadConst, a, b),
            MiniOp::LoadConst64(a, bs) => {
                let pc = MiniBc::LoadConst64.encode(pc, out);
                let pc = a.encode(pc, out);
                bs.encode(pc, out)
            }
            MiniOp::Move(a, b, form) => op3!(MiniBc::Move, a, b, form),
            MiniOp::Add(a, b, c) => op3!(MiniBc::Add, a, b, c),
            MiniOp::Subtract(a, b, c) => op3!(MiniBc::Subtract, a, b, c),
            MiniOp::Multiply(a, b, c) => op3!(MiniBc::Multiply, a, b, c),
            MiniOp::ShiftLeft(a, b, c) => op3!(MiniBc::ShiftLeft, a, b, c),
            MiniOp::ShiftRight(a, b, c) => op3!(MiniBc::ShiftRight, a, b, c),
            MiniOp::ShiftRightUnsigned(a, b, c) => op3!(MiniBc::ShiftRightUnsigned, a, b, c),
            MiniOp::BitwiseAnd(a, b, c) => op3!(MiniBc::BitwiseAnd, a, b, c),
            MiniOp::BitwiseOr(a, b, c) => op3!(MiniBc::BitwiseOr, a, b, c),
            MiniOp::BitwiseXor(a, b, c) => op3!(MiniBc::BitwiseXor, a, b, c),
            MiniOp::BitwiseNot(a, b) => op2!(MiniBc::BitwiseNot, a, b),
            MiniOp::Increment(a) => {
                let pc = MiniBc::Increment.encode(pc, out);
                a.encode(pc, out)
            }
            MiniOp::FAdd(a, b, c) => op3!(MiniBc::FAdd, a, b, c),
            MiniOp::FSubtract(a, b, c) => op3!(MiniBc::FSubtract, a, b, c),
            MiniOp::FMultiply(a, b, c) => op3!(MiniBc::FMultiply, a, b, c),
            MiniOp::FDivide(a, b, c) => op3!(MiniBc::FDivide, a, b, c),
            MiniOp::FModulo(a, b, c) => op3!(MiniBc::FModulo, a, b, c),
            MiniOp::FFloor(a, b) => op2!(MiniBc::FFloor, a, b),
            MiniOp::FTrunc(a, b) => op2!(MiniBc::FTrunc, a, b),
            MiniOp::FMin(a, b, c) => op3!(MiniBc::FMin, a, b, c),
            MiniOp::Eq(a, b, c) => op3!(MiniBc::Eq, a, b, c),
            MiniOp::Neq(a, b, c) => op3!(MiniBc::Neq, a, b, c),
            MiniOp::Lt(a, b, c) => op3!(MiniBc::Lt, a, b, c),
            MiniOp::Lte(a, b, c) => op3!(MiniBc::Lte, a, b, c),
            MiniOp::Gt(a, b, c) => op3!(MiniBc::Gt, a, b, c),
            MiniOp::Gte(a, b, c) => op3!(MiniBc::Gte, a, b, c),
            MiniOp::BitwiseOr32(a, b, c) => op3!(MiniBc::BitwiseOr32, a, b, c),
            MiniOp::BitwiseAnd32(a, b, c) => op3!(MiniBc::BitwiseAnd32, a, b, c),
            MiniOp::BitwiseXor32(a, b, c) => op3!(MiniBc::BitwiseXor32, a, b, c),
            MiniOp::BitwiseNot32(a, b) => op2!(MiniBc::BitwiseNot32, a, b),
            MiniOp::ShiftLeft32(a, b, c) => op3!(MiniBc::ShiftLeft32, a, b, c),
            MiniOp::ShiftRight32(a, b, c) => op3!(MiniBc::ShiftRight32, a, b, c),
            MiniOp::ShiftRightUnsigned32(a, b, c) => op3!(MiniBc::ShiftRightUnsigned32, a, b, c),
            MiniOp::Add32(a, b, c) => op3!(MiniBc::Add32, a, b, c),
            MiniOp::Subtract32(a, b, c) => op3!(MiniBc::Subtract32, a, b, c),
            MiniOp::Multiply32(a, b, c) => op3!(MiniBc::Multiply32, a, b, c),
            MiniOp::Eq32(a, b, c) => op3!(MiniBc::Eq32, a, b, c),
            MiniOp::Add64(a, b, c) => op3!(MiniBc::Add64, a, b, c),
            MiniOp::Subtract64(a, b, c) => op3!(MiniBc::Subtract64, a, b, c),
            MiniOp::Multiply64(a, b, c) => op3!(MiniBc::Multiply64, a, b, c),
            MiniOp::BitwiseAnd64(a, b, c) => op3!(MiniBc::BitwiseAnd64, a, b, c),
            MiniOp::BitwiseOr64(a, b, c) => op3!(MiniBc::BitwiseOr64, a, b, c),
            MiniOp::BitwiseXor64(a, b, c) => op3!(MiniBc::BitwiseXor64, a, b, c),
            MiniOp::BitwiseNot64(a, b) => op2!(MiniBc::BitwiseNot64, a, b),
            MiniOp::ShiftLeft64(a, b, c) => op3!(MiniBc::ShiftLeft64, a, b, c),
            MiniOp::ShiftRight64(a, b, c) => op3!(MiniBc::ShiftRight64, a, b, c),
            MiniOp::ShiftRightUnsigned64(a, b, c) => op3!(MiniBc::ShiftRightUnsigned64, a, b, c),
            MiniOp::F64ToI64(a, b) => op2!(MiniBc::F64ToI64, a, b),
            MiniOp::I64ToF64(a, b) => op2!(MiniBc::I64ToF64, a, b),
            MiniOp::BoxPtr(a, tag, b) => op3!(MiniBc::BoxPtr, a, tag, b),
            MiniOp::UnboxPtr(a, b) => op2!(MiniBc::UnboxPtr, a, b),
            MiniOp::IsFloat(a, b) => op2!(MiniBc::IsFloat, a, b),
            MiniOp::GetTag(a, b) => op2!(MiniBc::GetTag, a, b),
            MiniOp::BoxI64(a, b) => op2!(MiniBc::BoxI64, a, b),
            MiniOp::UnboxI64(a, b) => op2!(MiniBc::UnboxI64, a, b),
            MiniOp::Convert(a, b, kind) => op3!(MiniBc::Convert, a, b, kind),
            MiniOp::SpillStore(a, slot, form) => op3!(MiniBc::SpillStore, a, slot, form),
            MiniOp::SpillLoad(slot, b, form) => op3!(MiniBc::SpillLoad, slot, b, form),
            MiniOp::Push(a, form) => op2!(MiniBc::Push, a, form),
            MiniOp::Pop(a, form) => op2!(MiniBc::Pop, a, form),
            MiniOp::AluRaw(a, b, c, sub) => {
                let pc = MiniBc::AluRaw.encode(pc, out);
                let pc = a.encode(pc, out);
                let pc = b.encode(pc, out);
                let pc = c.encode(pc, out);
                (*sub as u8).encode(pc, out)
            }
            MiniOp::AluUn(a, b, sub) => {
                let pc = MiniBc::AluUn.encode(pc, out);
                let pc = a.encode(pc, out);
                let pc = b.encode(pc, out);
                (*sub as u8).encode(pc, out)
            }
            MiniOp::Trap => MiniBc::Trap.encode(pc, out),
        }
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;

    /// Round-trip a single `MiniOp` through encode → decode and assert equality.
    fn roundtrip(op: MiniOp) -> MiniOp {
        let mut bytes: std::vec::Vec<u8> = std::vec::Vec::new();
        op.encode(0, &mut |b| bytes.push(b));
        let mut iter = bytes
            .iter()
            .copied()
            .enumerate()
            .map(|(i, b)| (i as u32, b));
        MiniOp::decode(&mut iter).expect("decode failed")
    }

    #[test]
    fn alu_ops_encode_and_roundtrip() {
        // Byte shapes: AluRaw = 5 bytes (opcode + 3 regs + sub), AluUn = 4.
        let raw = MiniOp::AluRaw(Reg(0), Reg(4), Reg(8), AluRawOp::Div32S);
        let mut bytes: std::vec::Vec<u8> = std::vec::Vec::new();
        raw.encode(0, &mut |b| bytes.push(b));
        assert_eq!(bytes, [0x74, 0, 4, 8, 0x03]);
        let un = MiniOp::AluUn(Reg(4), Reg(8), AluUnOp::TruncF64ToI64S);
        let mut bytes: std::vec::Vec<u8> = std::vec::Vec::new();
        un.encode(0, &mut |b| bytes.push(b));
        assert_eq!(bytes, [0x75, 4, 8, 0x12]);
        assert_eq!(roundtrip(raw), raw);
        assert_eq!(roundtrip(un), un);
        assert_eq!(MiniBc::AluRaw.reg_form(), Some(RegForm::R4));
        assert_eq!(MiniBc::AluUn.reg_form(), Some(RegForm::R4));
        for b in [0x00u8, 0x16, 0x2D, 0x40, 0x49, 0x60, 0x66] {
            assert!(AluRawOp::from_byte(b).is_some());
        }
        assert!(AluRawOp::from_byte(0x17).is_none());
        assert!(AluUnOp::from_byte(0x27).is_some());
        assert!(AluUnOp::from_byte(0x28).is_none());
    }

    // ── Register-form taxonomy ────────────────────────────────────────────────

    #[test]
    fn reg_form_classification() {
        assert_eq!(MiniBc::Add.reg_form(), Some(RegForm::R1));
        assert_eq!(MiniBc::BitwiseNot.reg_form(), Some(RegForm::R1));
        // New R1 raw-int ops.
        assert_eq!(MiniBc::ShiftRight.reg_form(), Some(RegForm::R1));
        assert_eq!(MiniBc::ShiftRightUnsigned.reg_form(), Some(RegForm::R1));
        assert_eq!(MiniBc::BitwiseOr.reg_form(), Some(RegForm::R1));
        assert_eq!(MiniBc::BitwiseXor.reg_form(), Some(RegForm::R1));
        assert_eq!(MiniBc::Add32.reg_form(), Some(RegForm::R2));
        assert_eq!(MiniBc::ShiftRightUnsigned32.reg_form(), Some(RegForm::R2));
        assert_eq!(MiniBc::Add64.reg_form(), Some(RegForm::R4));
        assert_eq!(MiniBc::FAdd.reg_form(), Some(RegForm::R4));
        assert_eq!(MiniBc::BoxI64.reg_form(), Some(RegForm::R4));
        // Operand width not fixed by the opcode.
        assert_eq!(MiniBc::Move.reg_form(), None);
        assert_eq!(MiniBc::LoadConst64.reg_form(), None);
        assert_eq!(MiniBc::Exit.reg_form(), None);
        // Convert's run widths come from its ConvKind byte, not the opcode.
        assert_eq!(MiniBc::Convert.reg_form(), None);
    }

    // ── New R1 raw-int ops + Convert round-trip / ConvKind taxonomy ───────────

    #[test]
    fn roundtrip_r1_shifts_and_logic() {
        for op in [
            MiniOp::ShiftRight(Reg(0), Reg(1), Reg(2)),
            MiniOp::ShiftRightUnsigned(Reg(3), Reg(4), Reg(5)),
            MiniOp::BitwiseOr(Reg(6), Reg(7), Reg(8)),
            MiniOp::BitwiseXor(Reg(9), Reg(10), Reg(11)),
        ] {
            assert_eq!(roundtrip(op), op);
        }
    }

    #[test]
    fn roundtrip_convert_all_kinds() {
        use ConvKind::*;
        for kind in [
            WidenR1ToR2Zero,
            WidenR1ToR2Sign,
            WidenR2ToR4Zero,
            WidenR2ToR4Sign,
            WidenR1ToR4Zero,
            WidenR1ToR4Sign,
            NarrowR2ToR1,
            NarrowR4ToR2,
            NarrowR4ToR1,
        ] {
            let op = MiniOp::Convert(Reg(1), Reg(2), kind);
            assert_eq!(roundtrip(op), op);
            // ConvKind also round-trips through its u8 representation.
            assert_eq!(ConvKind::try_from(u8::from(kind)), Ok(kind));
        }
    }

    /// `Convert` encodes to exactly 4 bytes (1 opcode + src + dst + kind).
    #[test]
    fn convert_encodes_to_4_bytes() {
        let mut bytes = std::vec::Vec::new();
        MiniOp::Convert(Reg(0), Reg(1), ConvKind::WidenR2ToR4Sign)
            .encode(0, &mut |b| bytes.push(b));
        assert_eq!(bytes.len(), 4);
    }

    #[test]
    fn conv_kind_forms_and_sign() {
        use ConvKind::*;
        // src_form / dst_form agree with the name.
        assert_eq!(WidenR1ToR2Zero.src_form(), RegForm::R1);
        assert_eq!(WidenR1ToR2Zero.dst_form(), RegForm::R2);
        assert_eq!(WidenR2ToR4Sign.src_form(), RegForm::R2);
        assert_eq!(WidenR2ToR4Sign.dst_form(), RegForm::R4);
        assert_eq!(WidenR1ToR4Zero.src_form(), RegForm::R1);
        assert_eq!(WidenR1ToR4Zero.dst_form(), RegForm::R4);
        assert_eq!(NarrowR2ToR1.src_form(), RegForm::R2);
        assert_eq!(NarrowR2ToR1.dst_form(), RegForm::R1);
        assert_eq!(NarrowR4ToR2.src_form(), RegForm::R4);
        assert_eq!(NarrowR4ToR2.dst_form(), RegForm::R2);
        assert_eq!(NarrowR4ToR1.src_form(), RegForm::R4);
        assert_eq!(NarrowR4ToR1.dst_form(), RegForm::R1);
        // Only the *Sign widens are signed; narrows are never signed.
        assert!(WidenR1ToR2Sign.is_signed());
        assert!(WidenR2ToR4Sign.is_signed());
        assert!(WidenR1ToR4Sign.is_signed());
        assert!(!WidenR1ToR2Zero.is_signed());
        assert!(!NarrowR2ToR1.is_signed());
        assert!(!NarrowR4ToR2.is_signed());
    }

    #[test]
    fn reg_form_regs_and_for_width() {
        assert_eq!(RegForm::R1.regs(), 1);
        assert_eq!(RegForm::R2.regs(), 2);
        assert_eq!(RegForm::R4.regs(), 4);
        assert_eq!(RegForm::for_width(1), RegForm::R1);
        assert_eq!(RegForm::for_width(16), RegForm::R1);
        assert_eq!(RegForm::for_width(17), RegForm::R2);
        assert_eq!(RegForm::for_width(32), RegForm::R2);
        assert_eq!(RegForm::for_width(33), RegForm::R4);
        assert_eq!(RegForm::for_width(64), RegForm::R4);
    }

    // ── Existing fast-path ops round-trip ─────────────────────────────────────

    #[test]
    fn roundtrip_load_const() {
        assert_eq!(
            roundtrip(MiniOp::LoadConst(Reg(3), 42)),
            MiniOp::LoadConst(Reg(3), 42)
        );
    }

    #[test]
    fn roundtrip_add() {
        assert_eq!(
            roundtrip(MiniOp::Add(Reg(0), Reg(1), Reg(2))),
            MiniOp::Add(Reg(0), Reg(1), Reg(2))
        );
    }

    #[test]
    fn roundtrip_subtract() {
        assert_eq!(
            roundtrip(MiniOp::Subtract(Reg(1), Reg(2), Reg(3))),
            MiniOp::Subtract(Reg(1), Reg(2), Reg(3))
        );
    }

    #[test]
    fn roundtrip_multiply() {
        assert_eq!(
            roundtrip(MiniOp::Multiply(Reg(0), Reg(1), Reg(2))),
            MiniOp::Multiply(Reg(0), Reg(1), Reg(2))
        );
    }

    #[test]
    fn roundtrip_shift_left() {
        assert_eq!(
            roundtrip(MiniOp::ShiftLeft(Reg(0), Reg(1), Reg(2))),
            MiniOp::ShiftLeft(Reg(0), Reg(1), Reg(2))
        );
    }

    #[test]
    fn roundtrip_bitwise_and() {
        assert_eq!(
            roundtrip(MiniOp::BitwiseAnd(Reg(0), Reg(1), Reg(2))),
            MiniOp::BitwiseAnd(Reg(0), Reg(1), Reg(2))
        );
    }

    #[test]
    fn roundtrip_bitwise_not() {
        assert_eq!(
            roundtrip(MiniOp::BitwiseNot(Reg(4), Reg(5))),
            MiniOp::BitwiseNot(Reg(4), Reg(5))
        );
    }

    #[test]
    fn roundtrip_increment() {
        assert_eq!(
            roundtrip(MiniOp::Increment(Reg(7))),
            MiniOp::Increment(Reg(7))
        );
    }

    #[test]
    fn roundtrip_exit() {
        assert_eq!(roundtrip(MiniOp::Exit), MiniOp::Exit);
    }

    // ── LoadConst64 round-trips ────────────────────────────────────────────────

    /// Encode/decode LoadConst64 preserves the exact bit pattern.
    ///
    /// TODO: replace with proptest arbitrary [u8; 8].
    #[test]
    fn roundtrip_load_const64_pi() {
        let bits = core::f64::consts::PI.to_le_bytes();
        assert_eq!(
            roundtrip(MiniOp::LoadConst64(Reg(5), bits)),
            MiniOp::LoadConst64(Reg(5), bits)
        );
    }

    #[test]
    fn roundtrip_load_const64_neg_inf() {
        let bits = f64::NEG_INFINITY.to_le_bytes();
        assert_eq!(
            roundtrip(MiniOp::LoadConst64(Reg(0), bits)),
            MiniOp::LoadConst64(Reg(0), bits)
        );
    }

    /// LoadConst64 preserves arbitrary NaN payloads at the bytecode level.
    /// NaN canonicalisation only happens in the C runtime at `mn_double_to_slot`.
    ///
    /// TODO: replace with proptest arbitrary u64.
    #[test]
    fn roundtrip_load_const64_nan_payload() {
        let bits: u64 = 0x7FF8_0000_DEAD_BEEF;
        assert_eq!(
            roundtrip(MiniOp::LoadConst64(Reg(2), bits.to_le_bytes())),
            MiniOp::LoadConst64(Reg(2), bits.to_le_bytes())
        );
    }

    #[test]
    fn roundtrip_load_const64_large_int() {
        // A plain large uint64 that is not a float at all.
        let bits: u64 = 0xDEAD_BEEF_CAFE_BABE;
        assert_eq!(
            roundtrip(MiniOp::LoadConst64(Reg(1), bits.to_le_bytes())),
            MiniOp::LoadConst64(Reg(1), bits.to_le_bytes())
        );
    }

    /// `Move` round-trips through encode → decode for every form.
    #[test]
    fn roundtrip_move() {
        for form in [RegForm::R1, RegForm::R2, RegForm::R4] {
            let op = MiniOp::Move(Reg(3), Reg(7), form);
            assert_eq!(roundtrip(op), op);
        }
    }

    /// `Move` encodes to exactly 4 bytes (1 opcode + src + dst + form).
    #[test]
    fn move_encodes_to_4_bytes() {
        let mut bytes = std::vec::Vec::new();
        MiniOp::Move(Reg(0), Reg(1), RegForm::R4).encode(0, &mut |b| bytes.push(b));
        assert_eq!(bytes.len(), 4);
    }

    /// Spill ops round-trip through encode → decode for every form.
    #[test]
    fn roundtrip_spill() {
        for form in [RegForm::R1, RegForm::R2, RegForm::R4] {
            let st = MiniOp::SpillStore(Reg(2), 5, form);
            let ld = MiniOp::SpillLoad(5, Reg(2), form);
            assert_eq!(roundtrip(st), st);
            assert_eq!(roundtrip(ld), ld);
        }
    }

    /// `RegForm` round-trips through its u8 representation.
    #[test]
    fn reg_form_u8_roundtrip() {
        for form in [RegForm::R1, RegForm::R2, RegForm::R4] {
            assert_eq!(RegForm::try_from(u8::from(form)), Ok(form));
        }
        assert_eq!(RegForm::R1.width_bits(), 16);
        assert_eq!(RegForm::R2.width_bits(), 32);
        assert_eq!(RegForm::R4.width_bits(), 64);
    }

    // ── f64 ops round-trip ────────────────────────────────────────────────────

    #[test]
    fn roundtrip_fadd() {
        assert_eq!(
            roundtrip(MiniOp::FAdd(Reg(0), Reg(1), Reg(2))),
            MiniOp::FAdd(Reg(0), Reg(1), Reg(2))
        );
    }

    #[test]
    fn roundtrip_fsubtract() {
        assert_eq!(
            roundtrip(MiniOp::FSubtract(Reg(1), Reg(2), Reg(3))),
            MiniOp::FSubtract(Reg(1), Reg(2), Reg(3))
        );
    }

    #[test]
    fn roundtrip_fmultiply() {
        assert_eq!(
            roundtrip(MiniOp::FMultiply(Reg(4), Reg(5), Reg(6))),
            MiniOp::FMultiply(Reg(4), Reg(5), Reg(6))
        );
    }

    #[test]
    fn roundtrip_fdivide() {
        assert_eq!(
            roundtrip(MiniOp::FDivide(Reg(0), Reg(1), Reg(2))),
            MiniOp::FDivide(Reg(0), Reg(1), Reg(2))
        );
    }

    #[test]
    fn roundtrip_fmodulo() {
        assert_eq!(
            roundtrip(MiniOp::FModulo(Reg(0), Reg(1), Reg(2))),
            MiniOp::FModulo(Reg(0), Reg(1), Reg(2))
        );
    }

    #[test]
    fn roundtrip_ffloor() {
        assert_eq!(
            roundtrip(MiniOp::FFloor(Reg(0), Reg(1))),
            MiniOp::FFloor(Reg(0), Reg(1))
        );
    }

    #[test]
    fn roundtrip_ftrunc() {
        assert_eq!(
            roundtrip(MiniOp::FTrunc(Reg(0), Reg(1))),
            MiniOp::FTrunc(Reg(0), Reg(1))
        );
    }

    #[test]
    fn roundtrip_fmin() {
        assert_eq!(
            roundtrip(MiniOp::FMin(Reg(0), Reg(1), Reg(2))),
            MiniOp::FMin(Reg(0), Reg(1), Reg(2))
        );
    }

    // ── NaN-box ops round-trip ────────────────────────────────────────────────

    #[test]
    fn roundtrip_box_ptr_with_tag() {
        assert_eq!(
            roundtrip(MiniOp::BoxPtr(Reg(0), 3, Reg(1))),
            MiniOp::BoxPtr(Reg(0), 3, Reg(1))
        );
    }

    #[test]
    fn roundtrip_unbox_ptr() {
        assert_eq!(
            roundtrip(MiniOp::UnboxPtr(Reg(5), Reg(6))),
            MiniOp::UnboxPtr(Reg(5), Reg(6))
        );
    }

    #[test]
    fn roundtrip_is_float() {
        assert_eq!(
            roundtrip(MiniOp::IsFloat(Reg(0), Reg(1))),
            MiniOp::IsFloat(Reg(0), Reg(1))
        );
    }

    #[test]
    fn roundtrip_get_tag() {
        assert_eq!(
            roundtrip(MiniOp::GetTag(Reg(7), Reg(0))),
            MiniOp::GetTag(Reg(7), Reg(0))
        );
    }

    // ── Byte-length contracts ─────────────────────────────────────────────────

    /// `LoadConst` encodes to exactly 3 bytes (1 opcode + 1 reg + 1 val).
    #[test]
    fn load_const_encodes_to_3_bytes() {
        let mut bytes = std::vec::Vec::new();
        MiniOp::LoadConst(Reg(0), 42).encode(0, &mut |b| bytes.push(b));
        assert_eq!(bytes.len(), 3);
    }

    /// `LoadConst64` encodes to exactly 10 bytes (1 opcode + 1 reg + 8 payload).
    ///
    /// TODO: replace with proptest arbitrary [u8; 8].
    #[test]
    fn load_const64_encodes_to_10_bytes() {
        let mut bytes = std::vec::Vec::new();
        MiniOp::LoadConst64(Reg(0), 1.0f64.to_le_bytes()).encode(0, &mut |b| bytes.push(b));
        assert_eq!(bytes.len(), 10);
    }

    // ── NaN-boxed i64 op round-trips ─────────────────────────────────────────

    #[test]
    fn roundtrip_box_i64() {
        assert_eq!(
            roundtrip(MiniOp::BoxI64(Reg(1), Reg(2))),
            MiniOp::BoxI64(Reg(1), Reg(2))
        );
    }

    #[test]
    fn roundtrip_unbox_i64() {
        assert_eq!(
            roundtrip(MiniOp::UnboxI64(Reg(5), Reg(6))),
            MiniOp::UnboxI64(Reg(5), Reg(6))
        );
    }

    /// `BoxI64` and `UnboxI64` each encode to 3 bytes (1 opcode + 2 regs).
    #[test]
    fn box_i64_encodes_to_3_bytes() {
        let mut bytes = std::vec::Vec::new();
        MiniOp::BoxI64(Reg(0), Reg(1)).encode(0, &mut |b| bytes.push(b));
        assert_eq!(bytes.len(), 3);
    }

    #[test]
    fn unbox_i64_encodes_to_3_bytes() {
        let mut bytes = std::vec::Vec::new();
        MiniOp::UnboxI64(Reg(0), Reg(1)).encode(0, &mut |b| bytes.push(b));
        assert_eq!(bytes.len(), 3);
    }

    /// `BoxPtr` encodes to exactly 4 bytes (1 opcode + 1 src + 1 tag + 1 dst).
    #[test]
    fn box_ptr_encodes_to_4_bytes() {
        let mut bytes = std::vec::Vec::new();
        MiniOp::BoxPtr(Reg(0), 1, Reg(2)).encode(0, &mut |b| bytes.push(b));
        assert_eq!(bytes.len(), 4);
    }

    /// `FAdd` encodes to exactly 4 bytes (1 opcode + 3 regs).
    #[test]
    fn fadd_encodes_to_4_bytes() {
        let mut bytes = std::vec::Vec::new();
        MiniOp::FAdd(Reg(0), Reg(1), Reg(2)).encode(0, &mut |b| bytes.push(b));
        assert_eq!(bytes.len(), 4);
    }

    // ── NaN-boxing semantics (pure Rust mirror of C helpers) ──────────────────
    //
    // These tests verify the scheme described in the module doc.  Each has a
    // TODO noting where a proptest could replace the hand-chosen values.

    /// Sentinel mask for the negative quiet-NaN space used for tagged values.
    const NAN_MASK: u64 = 0xFFF8_0000_0000_0000u64;
    const TAG_SHIFT: u64 = 48;
    const TAG_MASK: u64 = 0x0007_0000_0000_0000u64;

    fn is_float(v: u64) -> bool {
        (v & NAN_MASK) != NAN_MASK
    }
    fn get_tag(v: u64) -> u8 {
        if is_float(v) {
            0
        } else {
            ((v & TAG_MASK) >> TAG_SHIFT) as u8
        }
    }
    /// Mirror of `mn_double_to_slot`: canonicalise NaN → MN_FLOAT_NAN.
    fn double_to_slot(d: f64) -> u64 {
        if d.is_nan() {
            0x7FF8_0000_0000_0000u64
        } else {
            d.to_bits()
        }
    }
    fn box_ptr_32(idx: u32, tag: u8) -> u64 {
        NAN_MASK | ((tag as u64 & 7) << TAG_SHIFT) | idx as u64
    }
    fn unbox_ptr_32(v: u64) -> u32 {
        (v & 0xFFFF_FFFFu64) as u32
    }

    /// Finite floats, infinities — all stored as-is and identified as floats.
    ///
    /// TODO: replace with proptest arbitrary finite/infinite f64.
    #[test]
    fn plain_float_is_float() {
        assert!(is_float(double_to_slot(3.14)));
        assert!(is_float(double_to_slot(0.0)));
        assert!(is_float(double_to_slot(-0.0)));
        assert!(is_float(double_to_slot(f64::INFINITY)));
        assert!(is_float(double_to_slot(f64::NEG_INFINITY)));
    }

    /// Any NaN is canonicalised to MN_FLOAT_NAN and still identified as float.
    ///
    /// TODO: replace with proptest arbitrary NaN bit pattern.
    #[test]
    fn nan_canonicalised_to_float_nan() {
        let slot = double_to_slot(f64::NAN);
        assert_eq!(slot, 0x7FF8_0000_0000_0000u64);
        assert!(is_float(slot), "canonical NaN sentinel must be a float");
        assert_eq!(get_tag(slot), 0);
    }

    /// A tagged pointer is NOT identified as a float.
    ///
    /// TODO: replace with proptest arbitrary (u32, tag in 1..=7).
    #[test]
    fn tagged_ptr_is_not_float() {
        for tag in 1u8..=7 {
            let v = box_ptr_32(0xDEAD_BEEF, tag);
            assert!(!is_float(v), "tag {tag} should not be a float");
        }
    }

    /// Tag round-trips through boxing.
    ///
    /// TODO: replace with proptest arbitrary tag in 1..=7.
    #[test]
    fn tag_roundtrip() {
        for tag in 1u8..=7 {
            let v = box_ptr_32(42, tag);
            assert_eq!(get_tag(v), tag);
        }
    }

    /// A plain float always has tag 0 (not a tagged value).
    ///
    /// TODO: replace with proptest arbitrary f64.
    #[test]
    fn float_has_tag_zero() {
        assert_eq!(get_tag(double_to_slot(1.5)), 0);
        assert_eq!(get_tag(double_to_slot(-0.0)), 0);
    }

    /// Pointer payload round-trips through a 32-bit-style box/unbox.
    ///
    /// TODO: replace with proptest arbitrary u32 payload.
    #[test]
    fn ptr_payload_roundtrip_32() {
        let idx = 0xCAFE_BABEu32;
        let v = box_ptr_32(idx, 1);
        assert_eq!(unbox_ptr_32(v), idx);
    }

    /// Two distinct finite floats produce distinct slot values.
    ///
    /// TODO: replace with proptest arbitrary distinct-f64 pair.
    #[test]
    fn distinct_floats_distinct_slots() {
        assert_ne!(double_to_slot(1.0), double_to_slot(2.0));
    }

    /// `LoadConst` zero-extends: a small integer stored as `LoadConst` then
    /// used by a fast-path op is the same as having been loaded directly.
    ///
    /// This test mirrors what the C interpreter would compute.
    #[test]
    fn load_const_zero_extends() {
        // Simulate: store[0] = 7  (LoadConst)
        //           store[1] = 3  (LoadConst)
        //           store[2] = (u8)store[0] + (u8)store[1]  (Add)
        let s0: u64 = 7;
        let s1: u64 = 3;
        let s2: u64 = ((s0 as u8) + (s1 as u8)) as u64;
        assert_eq!(s2, 10u64);
    }

    // ── 32-bit integer ops round-trip ─────────────────────────────────────────

    #[test]
    fn roundtrip_bitwise_or32() {
        assert_eq!(
            roundtrip(MiniOp::BitwiseOr32(Reg(0), Reg(1), Reg(2))),
            MiniOp::BitwiseOr32(Reg(0), Reg(1), Reg(2))
        );
    }

    #[test]
    fn roundtrip_bitwise_and32() {
        assert_eq!(
            roundtrip(MiniOp::BitwiseAnd32(Reg(0), Reg(1), Reg(2))),
            MiniOp::BitwiseAnd32(Reg(0), Reg(1), Reg(2))
        );
    }

    #[test]
    fn roundtrip_bitwise_xor32() {
        assert_eq!(
            roundtrip(MiniOp::BitwiseXor32(Reg(0), Reg(1), Reg(2))),
            MiniOp::BitwiseXor32(Reg(0), Reg(1), Reg(2))
        );
    }

    #[test]
    fn roundtrip_bitwise_not32() {
        assert_eq!(
            roundtrip(MiniOp::BitwiseNot32(Reg(3), Reg(4))),
            MiniOp::BitwiseNot32(Reg(3), Reg(4))
        );
    }

    #[test]
    fn roundtrip_shift_left32() {
        assert_eq!(
            roundtrip(MiniOp::ShiftLeft32(Reg(0), Reg(1), Reg(2))),
            MiniOp::ShiftLeft32(Reg(0), Reg(1), Reg(2))
        );
    }

    #[test]
    fn roundtrip_shift_right32() {
        assert_eq!(
            roundtrip(MiniOp::ShiftRight32(Reg(0), Reg(1), Reg(2))),
            MiniOp::ShiftRight32(Reg(0), Reg(1), Reg(2))
        );
    }

    #[test]
    fn roundtrip_shift_right_unsigned32() {
        assert_eq!(
            roundtrip(MiniOp::ShiftRightUnsigned32(Reg(0), Reg(1), Reg(2))),
            MiniOp::ShiftRightUnsigned32(Reg(0), Reg(1), Reg(2))
        );
    }

    // ── 32-bit semantics (pure Rust mirror of what the C interpreter does) ────

    /// Rust mirror of the C read-back: double → i32 (JS ToInt32 truncation).
    ///
    /// C's `(int32_t)(double)d` truncates toward zero and reinterprets the
    /// low 32 bits as a signed integer.  Rust's `d as i32` saturates on
    /// out-of-range values, so we must go through i64 first.
    fn slot_to_i32(slot: u64) -> i32 {
        let d: f64 = f64::from_bits(slot);
        // Truncate toward zero, then keep low 32 bits as signed.
        (d as i64) as i32
    }
    /// Rust mirror of `(uint32_t)(double)d` (JS ToUint32).
    fn slot_to_u32(slot: u64) -> u32 {
        let d: f64 = f64::from_bits(slot);
        // Truncate toward zero, then keep low 32 bits as unsigned.
        (d as i64) as u32
    }

    #[test]
    fn bitwise_or32_semantics() {
        // 0xFFFF_0000 | 0x0000_FFFF = 0xFFFF_FFFF = -1 as i32
        let a = double_to_slot(0xFFFF_0000u32 as f64);
        let b = double_to_slot(0x0000_FFFFu32 as f64);
        let r = (slot_to_i32(a) | slot_to_i32(b)) as i32;
        assert_eq!(r, -1i32);
        assert_eq!(double_to_slot(r as f64), double_to_slot(-1.0f64));
    }

    #[test]
    fn bitwise_and32_semantics() {
        let a = double_to_slot(0b1100_1100_u32 as f64);
        let b = double_to_slot(0b1010_1010_u32 as f64);
        let r = slot_to_i32(a) & slot_to_i32(b);
        assert_eq!(r, 0b1000_1000i32);
    }

    #[test]
    fn bitwise_xor32_semantics() {
        let a = double_to_slot(0xFF00u32 as f64);
        let b = double_to_slot(0x0FF0u32 as f64);
        let r = slot_to_i32(a) ^ slot_to_i32(b);
        assert_eq!(r, 0xF0F0i32);
    }

    #[test]
    fn bitwise_not32_semantics() {
        let a = double_to_slot(0u32 as f64);
        let r = !slot_to_i32(a);
        assert_eq!(r, -1i32);
        // ~42 = -43
        let a2 = double_to_slot(42.0f64);
        assert_eq!(!slot_to_i32(a2), -43i32);
    }

    #[test]
    fn shift_left32_semantics() {
        // 1 << 16 = 65536
        let a = double_to_slot(1.0f64);
        let b = double_to_slot(16.0f64);
        let r = slot_to_i32(a) << (slot_to_u32(b) & 31);
        assert_eq!(r, 65536i32);
    }

    #[test]
    fn shift_right32_signed_semantics() {
        // -4 >> 1 = -2  (arithmetic, sign-extending)
        let a = double_to_slot(-4.0f64);
        let b = double_to_slot(1.0f64);
        let r = slot_to_i32(a) >> (slot_to_u32(b) & 31);
        assert_eq!(r, -2i32);
    }

    #[test]
    fn shift_right32_unsigned_semantics() {
        // -1u32 >>> 1 = 0x7FFF_FFFF (2147483647), not sign-extended
        let a = double_to_slot(-1.0f64);
        let b = double_to_slot(1.0f64);
        let r = slot_to_u32(a) >> (slot_to_u32(b) & 31);
        assert_eq!(r, 0x7FFF_FFFFu32);
    }

    #[test]
    fn shift_mask_31_semantics() {
        // Shift amount is masked to low 5 bits: 1 << 32 ≡ 1 << 0 = 1
        let a = double_to_slot(1.0f64);
        let b = double_to_slot(32.0f64);
        let r = slot_to_i32(a) << (slot_to_u32(b) & 31);
        assert_eq!(r, 1i32);
    }
}

// ── nanbox module tests ───────────────────────────────────────────────────────

#[cfg(test)]
mod nanbox_tests {
    use super::nanbox::*;

    /// The four singleton constants have the expected bit patterns.
    #[test]
    fn singleton_bit_patterns() {
        assert_eq!(
            NANBOX_FALSE, 0xFFF8_0000_0000_0000,
            "false = NAN_MASK | tag=0 | payload=0"
        );
        assert_eq!(
            NANBOX_TRUE, 0xFFF8_0000_0000_0001,
            "true  = NAN_MASK | tag=0 | payload=1"
        );
        assert_eq!(
            NANBOX_NULL, 0xFFF9_0000_0000_0000,
            "null  = NAN_MASK | tag=1 | payload=0"
        );
        assert_eq!(
            NANBOX_UNDEF, 0xFFFA_0000_0000_0000,
            "undef = NAN_MASK | tag=2 | payload=0"
        );
    }

    /// All four singletons are in the NaN-box space (top 13 bits match NAN_MASK).
    #[test]
    fn singletons_are_tagged_values() {
        for &v in &[NANBOX_FALSE, NANBOX_TRUE, NANBOX_NULL, NANBOX_UNDEF] {
            assert_eq!(
                v & NAN_MASK,
                NAN_MASK,
                "singleton 0x{v:016X} must have NAN_MASK bits set"
            );
        }
    }

    /// FLOAT_NAN is a plain float (does NOT match NAN_MASK).
    #[test]
    fn float_nan_is_not_tagged() {
        assert_ne!(
            FLOAT_NAN & NAN_MASK,
            NAN_MASK,
            "FLOAT_NAN must not match NAN_MASK"
        );
    }

    /// The bottom bit discriminates true from false/null/undefined.
    #[test]
    fn bottom_bit_truth_discriminant() {
        assert_eq!(NANBOX_TRUE & 1, 1, "true has bottom bit set");
        assert_eq!(NANBOX_FALSE & 1, 0, "false has bottom bit clear");
        assert_eq!(NANBOX_NULL & 1, 0, "null has bottom bit clear");
        assert_eq!(NANBOX_UNDEF & 1, 0, "undefined has bottom bit clear");
    }

    /// is_truthy: the four singletons are correctly classified.
    #[test]
    fn is_truthy_singletons() {
        assert!(is_truthy(NANBOX_TRUE), "true must be truthy");
        assert!(!is_truthy(NANBOX_FALSE), "false must be falsy");
        assert!(!is_truthy(NANBOX_NULL), "null must be falsy");
        assert!(!is_truthy(NANBOX_UNDEF), "undefined must be falsy");
    }

    /// is_truthy: 0.0 is falsy; typical non-zero doubles are truthy.
    #[test]
    fn is_truthy_floats() {
        let zero = 0.0f64.to_bits();
        let one = 1.0f64.to_bits();
        let neg = (-1.0f64).to_bits();
        assert!(!is_truthy(zero), "0.0 must be falsy");
        assert!(is_truthy(one), "1.0 must be truthy");
        assert!(is_truthy(neg), "-1.0 must be truthy");
        assert!(
            is_truthy(FLOAT_NAN),
            "canonical float NaN must be truthy (non-zero float)"
        );
    }

    // ── NaN-boxed i64 semantics ───────────────────────────────────────────────

    /// TAG_I64 must fit in 3 bits and sit in the "application-defined" range (4–7).
    #[test]
    fn tag_i64_in_range() {
        assert!(TAG_I64 >= 4 && TAG_I64 <= 7, "TAG_I64 must be 4..=7");
        assert!(TAG_I64 < 8, "TAG_I64 must fit in 3 bits");
    }

    /// BoxI64 bit-packing: the resulting slot has NAN_MASK, the correct tag,
    /// lo16 in bits 15..0, and idx in bits 47..16.
    ///
    /// This is the Rust mirror of what the C interpreter's BoxI64 op does.
    #[test]
    fn box_i64_bit_layout() {
        let lo16: u64 = 0xBEEF;
        let idx: u64 = 0x0001_2345;
        let tag = TAG_I64 as u64;
        let boxed: u64 = NAN_MASK | (tag << 48) | (idx << 16) | lo16;

        // Tag field
        assert_eq!((boxed >> 48) & 7, tag);
        // lo16 field
        assert_eq!(boxed & 0xFFFF, lo16);
        // idx field
        assert_eq!((boxed >> 16) & 0xFFFF_FFFF, idx);
        // NAN_MASK bits set
        assert_eq!(boxed & NAN_MASK, NAN_MASK);
        // IsFloat: (v & NAN_MASK) != NAN_MASK must be false
        assert!(
            (boxed & NAN_MASK) == NAN_MASK,
            "boxed i64 must be in NaN-tag space"
        );
    }

    /// UnboxI64 extraction round-trips: lo16 and idx can be recovered from the box.
    ///
    /// TODO: replace with proptest arbitrary (lo16, idx) pair.
    #[test]
    fn unbox_i64_roundtrip() {
        let lo16: u16 = 0xABCD;
        let idx: u32 = 0x0012_3456;
        let tag = TAG_I64 as u64;
        let boxed: u64 = NAN_MASK | (tag << 48) | ((idx as u64) << 16) | (lo16 as u64);

        // lo16
        assert_eq!((boxed & 0xFFFF) as u16, lo16);
        // idx
        assert_eq!(((boxed >> 16) & 0xFFFF_FFFF) as u32, idx);
    }

    /// A NaN-boxed i64 is NOT a float; its tag field equals TAG_I64.
    #[test]
    fn boxed_i64_is_not_float() {
        let boxed: u64 = NAN_MASK | ((TAG_I64 as u64) << 48) | (0x0001u64 << 16) | 42u64;
        // Not a plain float (matches NAN_MASK)
        assert_eq!(
            boxed & NAN_MASK,
            NAN_MASK,
            "boxed i64 must be in NaN-tag space"
        );
        // Tag field equals TAG_I64
        assert_eq!(((boxed >> 48) & 7) as u8, TAG_I64);
    }
}
