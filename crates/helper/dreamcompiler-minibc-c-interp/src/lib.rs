//! C interpreter code generator for MiniBC bytecode.
//!
//! Generates a complete `static inline` C interpreter header (`minii.h`) from
//! a list of [`COpcodeGen`] opcode implementations.
//!
//! # Quick start
//!
//! ```rust,ignore
//! use dreamcompiler_minibc_c_interp::{CInterpreterCompiler, CCodegenConfig};
//! use dreamcompiler_minibc::MiniBc;
//!
//! let mut compiler = CInterpreterCompiler::with_config(CCodegenConfig::default());
//! compiler.add_opcode_enum::<MiniBc>();
//! println!("{}", compiler.generate());
//! ```
//!
//! See `src/bin/generate_minii.rs` for a complete runnable example.

use log::{debug, info};
use std::collections::BTreeSet;

pub use dreamcompiler_minibc::MiniBc;

// ── NaN-boxing C helper block ─────────────────────────────────────────────────

/// The shared NaN-boxing and arithmetic helper block, emitted once per
/// generated C file.
///
/// This constant is shared between:
/// - [`dreamcompiler_minibc_c_interp::CInterpreterCompiler`] — the MiniBC
///   bytecode interpreter generator
/// - [`dreamcompiler_cps_c_backend::CpsCBackend`] — the direct CPS → C
///   code generator
///
/// Any C file that uses `mn_double_to_slot`, `mn_slot_to_f64`, `mn_is_truthy`,
/// or any of the NaN-box helpers must include this block.  It is freestanding
/// (only `<stdint.h>` and `<string.h>` required).
pub const NANBOX_HELPERS: &str = r#"
/* ── NaN-boxing helpers ─────────────────────────────────────────────────────
 *
 * Every store slot is a flat run of 16-bit registers.  Plain IEEE-754 doubles
 * occupy 4 contiguous registers (R4).  Tagged values use the *negative* quiet-NaN
 * space:
 *
 *   bits 63..51  0xFFF8_0000_0000_0000  (sign=1, exp=all-ones, quiet=1)
 *   bits 50..48  tag  (3 bits)
 *   bits 47.. 0  payload  (48 bits)
 *
 * Tag table:
 *   tag 0 = boolean  (payload 0 = false, payload 1 = true)
 *   tag 1 = null
 *   tag 2 = undefined
 *   tag 3 = pointer / object reference
 *   tag 4-7 = application-defined
 *
 * Singleton constants:
 *   MN_FALSE = 0xFFF8_0000_0000_0000  (tag=0, payload=0)  falsy
 *   MN_TRUE  = 0xFFF8_0000_0000_0001  (tag=0, payload=1)  truthy (bottom bit set)
 *   MN_NULL  = 0xFFF9_0000_0000_0000  (tag=1, payload=0)  falsy
 *   MN_UNDEF = 0xFFFA_0000_0000_0000  (tag=2, payload=0)  falsy
 *
 * Truthiness: a value is truthy iff it is non-zero AND either it is a plain
 * float or it has the bottom payload bit set.  See mn_is_truthy() below.
 *
 * Float NaN canonicalisation: any NaN produced by arithmetic is normalised to
 * the positive quiet NaN 0x7FF8_0000_0000_0000 before storage.  This value
 * does NOT match the sentinel mask and is therefore a plain float.
 *
 * Register file model: the store is a flat array of uint16_t (16-bit) registers.
 * Each operand byte names a *physical base*; the opcode's RegForm determines
 * how many contiguous registers to gather/scatter:
 *   R1 = 1 register  (16-bit raw integer)
 *   R2 = 2 registers (32-bit raw integer, little-endian)
 *   R4 = 4 registers (64-bit f64 / raw-i64 / NaN-box, little-endian)
 *
 * Gather/scatter helpers:
 *   mn_g1(store, b)        — gather 1 reg at base b → uint16_t
 *   mn_g2(store, b)        — gather 2 regs at base b → uint32_t
 *   mn_g4(store, b)        — gather 4 regs at base b → uint64_t
 *   mn_s1(store, b, v)     — scatter uint16_t into 1 reg at base b
 *   mn_s2(store, b, v)     — scatter uint32_t into 2 regs at base b
 *   mn_s4(store, b, v)     — scatter uint64_t into 4 regs at base b
 *   mn_gf(store, b, form)  — form-dispatched gather (0=R1, 1=R2, 2=R4)
 *   mn_sf(store, b, form, v) — form-dispatched scatter
 */
#define MN_NAN_MASK   UINT64_C(0xFFF8000000000000)
#define MN_FLOAT_NAN  UINT64_C(0x7FF8000000000000)
#define MN_TAG_SHIFT  48
#define MN_TAG_MASK   UINT64_C(0x0007000000000000)

/* Singleton constants */
#define MN_FALSE  UINT64_C(0xFFF8000000000000)  /* NAN_MASK | tag=0 | payload=0 */
#define MN_TRUE   UINT64_C(0xFFF8000000000001)  /* NAN_MASK | tag=0 | payload=1 */
#define MN_NULL   UINT64_C(0xFFF9000000000000)  /* NAN_MASK | tag=1 | payload=0 */
#define MN_UNDEF  UINT64_C(0xFFFA000000000000)  /* NAN_MASK | tag=2 | payload=0 */

static inline int mn_is_float(uint64_t v) {
    return (v & MN_NAN_MASK) != MN_NAN_MASK;
}
static inline uint8_t mn_get_tag(uint64_t v) {
    if (mn_is_float(v)) return 0;
    return (uint8_t)((v & MN_TAG_MASK) >> MN_TAG_SHIFT);
}
/* Truthiness check used by conditional branch ext-ops.
 * Falsy: 0.0 (v==0), false (MN_FALSE), null (MN_NULL), undefined (MN_UNDEF).
 * Truthy: true (MN_TRUE), any non-zero float, any object reference (tag 3 —
 *         its payload is a heap byte offset, not a truthiness signal, so an
 *         object landing at an even offset must not read as falsy), any
 *         other tagged value (tag 4-7) with payload bit 0 set. */
static inline int mn_is_truthy(uint64_t v) {
    if (mn_is_float(v)) return v != 0;
    uint8_t tag = mn_get_tag(v);
    if (tag == 1 || tag == 2) return 0; /* null, undefined */
    if (tag == 3) return 1; /* object reference */
    return (v & 1) != 0; /* boolean (tag 0), and any other application tag */
}
/* mn_assume(cond) — zero-cost compiler hint that `cond` is non-zero.
 *
 * On GCC ≥ 13 and Clang, expands to __builtin_assume(cond) which lets the
 * optimiser treat the condition as an axiom.  On all other compilers the
 * macro is a no-op (the condition is not evaluated at runtime). */
#if defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 13)
#  define mn_assume(cond) __builtin_assume(!!(cond))
#else
#  define mn_assume(cond) ((void)0)
#endif
static inline uint64_t mn_slot_to_double(uint64_t v) {
    /* No-op: the bit pattern IS the double; returned for documentation. */
    return v;
}
static inline double mn_slot_to_f64(uint64_t v) {
    double d; memcpy(&d, &v, 8); return d;
}
static inline uint8_t mn_slot_to_u8(uint64_t v) {
    /* Read a slot written by a fast-path integer op or LoadConst.
     * The slot holds mn_double_to_slot((double)n), so we recover n by
     * reading the double back and truncating to uint8_t. */
    double d; memcpy(&d, &v, 8); return (uint8_t)(uint64_t)d;
}
/* JS ToUint32 / ToInt32 via int64_t.
 * (int64_t) truncation is defined for all finite doubles in [-2^63, 2^63).
 * Doubles can represent integers exactly up to 2^53, which covers all values
 * that arrive from sane bytecode.  The low 32 bits match the JS spec result. */
static inline uint32_t mn_to_uint32(double d) {
    return (uint32_t)(int64_t)d;
}
static inline int32_t mn_to_int32(double d) {
    return (int32_t)(uint32_t)(int64_t)d;
}
static inline uint64_t mn_double_to_slot(double d) {
    uint64_t bits;
    memcpy(&bits, &d, 8);
    /* Canonicalise any NaN to MN_FLOAT_NAN so it never collides with tags. */
    if ((bits & MN_NAN_MASK) == MN_NAN_MASK) bits = MN_FLOAT_NAN;
    return bits;
}
#if defined(__LP64__) || defined(_WIN64)
/* 64-bit: payload = 32-bit index into caller-managed ptr_table. */
static inline uint64_t mn_box_ptr(uint32_t idx, uint8_t tag) {
    return MN_NAN_MASK | ((uint64_t)(tag & 7) << MN_TAG_SHIFT) | (uint64_t)idx;
}
static inline uint32_t mn_unbox_ptr(uint64_t v) {
    return (uint32_t)(v & UINT64_C(0xFFFFFFFF));
}
#else
/* 32-bit: payload = raw pointer (fits in 32 bits). */
static inline uint64_t mn_box_ptr(void *ptr, uint8_t tag) {
    return MN_NAN_MASK
         | ((uint64_t)(tag & 7) << MN_TAG_SHIFT)
         | (uint64_t)(uintptr_t)ptr;
}
static inline void *mn_unbox_ptr(uint64_t v) {
    return (void *)(uintptr_t)(uint32_t)(v & UINT64_C(0xFFFFFFFF));
}
#endif
/* NaN-boxed i64 — MnHiTable and helpers.
 *
 * NaN-boxed i64 slot layout (tag = MN_TAG_I64 = 4):
 *   bits 63..51  MN_NAN_MASK
 *   bits 50..48  tag (3 bits)
 *   bits 47..16  32-bit index into MnHiTable
 *   bits 15.. 0  lower 16 bits of the i64 (lo16), stored inline
 *
 * MnHiTable entry [idx] holds (i64 >> 16) — the upper 48 bits.
 * The caller pre-allocates `data` with at least `cap` uint64_t slots.
 * Boxing always appends; the caller is responsible for sufficient capacity.
 */
#define MN_TAG_I64  4
typedef struct MnHiTable {
    uint64_t *data; /* caller-allocated array; must have room for at least cap entries */
    uint32_t  len;  /* next free index */
    uint32_t  cap;  /* number of uint64_t slots in data */
} MnHiTable;
static inline uint32_t mn_hi_table_intern(MnHiTable *t, uint64_t hi48) {
    uint32_t idx = t->len++;
    t->data[idx] = hi48;
    return idx;
}
static inline uint64_t mn_hi_table_get(const MnHiTable *t, uint32_t idx) {
    return t->data[idx];
}
static inline uint64_t mn_box_i64(MnHiTable *t, int64_t v) {
    uint16_t lo16 = (uint16_t)((uint64_t)v & UINT64_C(0xFFFF));
    uint64_t hi48 = (uint64_t)v >> 16;
    uint32_t idx  = mn_hi_table_intern(t, hi48);
    return MN_NAN_MASK
         | ((uint64_t)MN_TAG_I64 << MN_TAG_SHIFT)
         | ((uint64_t)idx << 16)
         | lo16;
}
static inline int64_t mn_unbox_i64(const MnHiTable *t, uint64_t boxed) {
    uint16_t lo16 = (uint16_t)(boxed & UINT64_C(0xFFFF));
    uint32_t idx  = (uint32_t)((boxed >> 16) & UINT64_C(0xFFFFFFFF));
    uint64_t hi48 = mn_hi_table_get(t, idx);
    return (int64_t)((hi48 << 16) | lo16);
}
/* ── Flat 16-bit physical register file ──────────────────────────────────────
 *
 * The store is a flat array of uint16_t (16-bit) registers.  Each MiniBC
 * operand byte names a *physical base* register; the opcode's RegForm
 * determines how many contiguous 16-bit registers to gather/scatter.
 *
 *   R1: 1 register  — 16-bit raw integer
 *   R2: 2 registers — 32-bit raw integer (little-endian)
 *   R4: 4 registers — 64-bit value (f64 / raw-i64 / NaN-box, little-endian)
 *
 * The caller's register allocator is responsible for non-overlapping base
 * assignment: two R4 values must be ≥ 4 bases apart, two R2 values ≥ 2 apart.
 */

/* R1: gather/scatter a single 16-bit register at physical base b. */
static inline uint16_t mn_g1(const uint16_t *store, uint32_t b) {
    return store[b];
}
static inline void mn_s1(uint16_t *store, uint32_t b, uint16_t v) {
    store[b] = v;
}

/* R2: gather/scatter 2 contiguous 16-bit registers (little-endian) at base b. */
static inline uint32_t mn_g2(const uint16_t *store, uint32_t b) {
    return (uint32_t)store[b] | ((uint32_t)store[b + 1] << 16);
}
static inline void mn_s2(uint16_t *store, uint32_t b, uint32_t v) {
    store[b]     = (uint16_t)v;
    store[b + 1] = (uint16_t)(v >> 16);
}

/* R4: gather/scatter 4 contiguous 16-bit registers (little-endian) at base b. */
static inline uint64_t mn_g4(const uint16_t *store, uint32_t b) {
    return (uint64_t)store[b]
         | ((uint64_t)store[b + 1] << 16)
         | ((uint64_t)store[b + 2] << 32)
         | ((uint64_t)store[b + 3] << 48);
}
static inline void mn_s4(uint16_t *store, uint32_t b, uint64_t v) {
    store[b]     = (uint16_t)v;
    store[b + 1] = (uint16_t)(v >> 16);
    store[b + 2] = (uint16_t)(v >> 32);
    store[b + 3] = (uint16_t)(v >> 48);
}

/* Form-dispatched gather: form 0=R1, 1=R2, 2=R4. Returns value in low bits. */
static inline uint64_t mn_gf(const uint16_t *store, uint32_t b, uint8_t form) {
    switch (form) {
        case 0: return (uint64_t)mn_g1(store, b);
        case 1: return (uint64_t)mn_g2(store, b);
        default: return mn_g4(store, b);
    }
}
/* Form-dispatched scatter: writes low form-width bits; leaves neighbours untouched. */
static inline void mn_sf(uint16_t *store, uint32_t b, uint8_t form, uint64_t v) {
    switch (form) {
        case 0: mn_s1(store, b, (uint16_t)v); break;
        case 1: mn_s2(store, b, (uint32_t)v); break;
        default: mn_s4(store, b, v); break;
    }
}

/* Spill-frame backing for `SpillStore`/`SpillLoad`: file-scope (like
 * `mn_call_stack`), NOT a dispatch-function local — a value spilled in one
 * segment may be reloaded in a later segment, and the generated dispatch
 * function returns to the caller at every segment boundary. Zero-initialised
 * once per process (BSS). */
static uint64_t mn_spill[64];
/* ─────────────────────────────────────────────────────────────────────────── */
"#;

/// C helpers for the raw-ALU sub-op opcodes (`AluRaw`/`AluUn`): self-contained
/// (guarded) register gather/scatter, raw float reinterpretation with NO
/// NaN canonicalization (jsaw's model is bit-exact), and the trap entry
/// point embedders may override.
pub const ALU_HELPERS: &str = r#"
#ifndef MN_ALU_HELPERS
#define MN_ALU_HELPERS
#include <stdlib.h>
#ifndef mn_alu_trap
static void mn_alu_trap(const char *msg) { (void)msg; abort(); }
#endif
static inline uint64_t mn_alu_g4(const uint16_t *store, uint32_t b) {
    return (uint64_t)store[b]
         | ((uint64_t)store[b + 1] << 16)
         | ((uint64_t)store[b + 2] << 32)
         | ((uint64_t)store[b + 3] << 48);
}
static inline void mn_alu_s4(uint16_t *store, uint32_t b, uint64_t v) {
    store[b] = (uint16_t)v;
    store[b + 1] = (uint16_t)(v >> 16);
    store[b + 2] = (uint16_t)(v >> 32);
    store[b + 3] = (uint16_t)(v >> 48);
}
static inline double mn_alu_f64(uint64_t v) { double d; memcpy(&d, &v, 8); return d; }
static inline uint64_t mn_alu_slot_f64(double d) { uint64_t v; memcpy(&v, &d, 8); return v; }
static inline float mn_alu_f32(uint64_t v) { float f; uint32_t b = (uint32_t)v; memcpy(&f, &b, 4); return f; }
static inline uint64_t mn_alu_slot_f32(float f) { uint32_t b; memcpy(&b, &f, 4); return (uint64_t)b; }
#endif
"#;

// ── Global object-heap runtime ────────────────────────────────────────────────

/// The global object-heap C runtime, emitted once per generated C file that
/// uses `HeapAlloc`/`HeapFree`/heap-`Read`/heap-`Write`.
///
/// Implements the four `__dreamcomp_obj_*` ABI functions from
/// `docs/object-model.md` over a single global `uint64_t __dreamcomp_heap[]`
/// bump arena with size-class free lists.
///
/// An **objref** is a NaN-boxed value (tag 3) whose 48-bit payload is the
/// **byte offset** of the object's slot-0 (header) within `__dreamcomp_heap`.
/// The byte-offset representation is identical on 32- and 64-bit hosts (parity),
/// unlike `mn_box_ptr`, whose payload meaning differs per word size — so this
/// runtime boxes/unboxes the offset directly with `mn_box_objref`/
/// `mn_unbox_objref` rather than reusing `mn_box_ptr`.
///
/// Depends on `NANBOX_HELPERS` (`MN_NAN_MASK`, `MN_TAG_SHIFT`) being emitted
/// first.
pub const DREAMCOMP_HEAP_RT: &str = r#"
/* ── Global object heap ─────────────────────────────────────────────────────
 *
 * Single bump arena with size-class free lists.  See docs/object-model.md.
 *
 * objref = NaN-box tag 3, payload = byte offset of slot 0 into __dreamcomp_heap.
 * Slot 0 of every live object is its header word (raw bits).
 * Slot 0 of every *freed* block holds the free-list "next" link (a byte offset,
 * or 0 for end-of-list — offset 0 is the reserved heap-top word, never an
 * object, so it is a safe NULL sentinel).
 */
#ifndef DREAMCOMP_HEAP_WORDS
#define DREAMCOMP_HEAP_WORDS (1u << 16)   /* 64K words = 512 KiB */
#endif

static uint64_t __dreamcomp_heap[DREAMCOMP_HEAP_WORDS];
/* Word 0 is reserved as the heap-top cursor (in words). 0 also doubles as the
 * free-list NULL sentinel since no real object can start at byte offset 0. */
#define DREAMCOMP_HEAP_TOP (__dreamcomp_heap[0])

/* Size classes, in *slots* (including the header). The 9-slot class matches the
 * base-8 growable tree node; the rest cover small/medium flat objects. Anything
 * larger than the biggest class is bump-allocated and never recycled. */
#define DREAMCOMP_NCLASSES 5
static const uint32_t __dreamcomp_class_slots[DREAMCOMP_NCLASSES] =
    { 2u, 4u, 9u, 16u, 32u };
/* Free-list heads (byte offsets, 0 = empty), one per size class. */
static uint64_t __dreamcomp_freelist[DREAMCOMP_NCLASSES];

static inline uint64_t mn_box_objref(uint64_t byte_off) {
    return MN_NAN_MASK | ((uint64_t)3 << MN_TAG_SHIFT)
         | (byte_off & UINT64_C(0x0000FFFFFFFFFFFF));
}
static inline uint64_t mn_unbox_objref(uint64_t v) {
    return v & UINT64_C(0x0000FFFFFFFFFFFF);
}

/* Pick the smallest size class that fits n_slots; returns DREAMCOMP_NCLASSES
 * when the request is oversize (bump-only, no recycling). */
static inline int __dreamcomp_class_of(uint32_t n_slots) {
    int i;
    for (i = 0; i < DREAMCOMP_NCLASSES; i++) {
        if (n_slots <= __dreamcomp_class_slots[i]) return i;
    }
    return DREAMCOMP_NCLASSES;
}

/* Allocate n_slots words; returns a tag-3 objref. Header (slot 0) is zeroed. */
static uint64_t __dreamcomp_obj_alloc(uint32_t n_slots) {
    if (n_slots == 0) n_slots = 1;
    int cls = __dreamcomp_class_of(n_slots);
    uint32_t want = (cls < DREAMCOMP_NCLASSES)
                  ? __dreamcomp_class_slots[cls] : n_slots;

    uint64_t byte_off;
    if (cls < DREAMCOMP_NCLASSES && __dreamcomp_freelist[cls] != 0) {
        /* Pop a recycled block of this size class. */
        byte_off = __dreamcomp_freelist[cls];
        uint64_t word_idx = byte_off >> 3;
        __dreamcomp_freelist[cls] = __dreamcomp_heap[word_idx];  /* next link */
    } else {
        /* Bump-allocate from the arena. */
        uint64_t top = DREAMCOMP_HEAP_TOP;
        if (top == 0) top = 1;                 /* word 0 reserved */
        if (top + want > DREAMCOMP_HEAP_WORDS) {
            return MN_UNDEF;                    /* out of heap */
        }
        byte_off = top << 3;
        DREAMCOMP_HEAP_TOP = top + want;
    }
    __dreamcomp_heap[byte_off >> 3] = 0;       /* zero header */
    return mn_box_objref(byte_off);
}

/* Return a block to its size-class free list. Oversize blocks leak (no class). */
static void __dreamcomp_obj_free(uint64_t objref) {
    uint64_t byte_off = mn_unbox_objref(objref);
    if (byte_off == 0) return;
    uint64_t word_idx = byte_off >> 3;
    uint64_t header = __dreamcomp_heap[word_idx];
    /* Recover the slot count from the header (bits 47..32); fall back to the
     * smallest class when unknown so recycling is always sound. */
    uint32_t n_slots = (uint32_t)((header >> 32) & 0xFFFFu);
    int cls = (n_slots == 0) ? 0 : __dreamcomp_class_of(n_slots);
    if (cls >= DREAMCOMP_NCLASSES) return;     /* oversize: leak */
    __dreamcomp_heap[word_idx] = __dreamcomp_freelist[cls];  /* next link */
    __dreamcomp_freelist[cls] = byte_off;
}

static uint64_t __dreamcomp_obj_read(uint64_t objref, uint64_t slot) {
    uint64_t byte_off = mn_unbox_objref(objref);
    return __dreamcomp_heap[(byte_off >> 3) + slot];
}

static void __dreamcomp_obj_write(uint64_t objref, uint64_t slot, uint64_t val) {
    uint64_t byte_off = mn_unbox_objref(objref);
    __dreamcomp_heap[(byte_off >> 3) + slot] = val;
}
/* ─────────────────────────────────────────────────────────────────────────── */
"#;

// ── Configuration ─────────────────────────────────────────────────────────────

/// Configuration for the C interpreter code generator.
#[derive(Clone, Debug)]
#[cfg_attr(
    feature = "rkyv-impl",
    derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)
)]
pub struct CCodegenConfig {
    /// Name of the generated interpreter function.
    pub function_name: String,
    /// Name of the result structure.
    pub result_struct_name: String,
    /// Number of `uint64_t` slots in the store array (default 256).
    pub store_size: usize,
    /// Number of pointer registers in `regs` (default 256).
    pub num_registers: usize,
    /// Opcode byte that terminates the interpreter loop (default `0xFF`).
    pub exit_opcode: u8,
}

impl Default for CCodegenConfig {
    fn default() -> Self {
        Self {
            function_name: "mn_interpret".into(),
            result_struct_name: "MnResult".into(),
            store_size: 256,
            num_registers: 256,
            exit_opcode: 0xFF,
        }
    }
}

// ── COpcodeGen trait ──────────────────────────────────────────────────────────

/// Trait for generating C code for a single opcode.
///
/// Implementors define how each opcode reads its operands and what C statement
/// (or block) it executes.  [`CInterpreterCompiler`] wraps these in the
/// interpreter loop, operand reads, and switch dispatch.
///
/// # Available C names inside `execution_code`
///
/// | Name | Type | Description |
/// |------|------|-------------|
/// | `store` | `uint16_t *` | Flat 16-bit register file |
/// | `regs`  | `void **` | Pointer register array |
/// | `pc`    | `uint8_t *` | Program counter (already past this opcode byte) |
/// | `a`, `b`, `c`, … | `uint32_t` | Decoded operand bytes |
/// | `imm64` | `uint64_t` | 8-byte immediate (only when `operand_reads` returns `"u8[8]"`) |
pub trait COpcodeGen {
    /// The opcode byte used in the switch-case dispatch.
    fn opcode_value(&self) -> u8;

    /// Total bytes this instruction reads after the opcode byte (for docs).
    fn operand_count(&self) -> usize;

    /// Operands this instruction reads from the bytecode stream.
    ///
    /// Each entry is `(variable_name, type_hint)`.  The compiler emits
    /// `variable_name = *pc++;` for every entry **unless** `type_hint` is
    /// `"u8[8]"`, in which case it emits:
    ///
    /// ```c
    /// uint64_t imm64; memcpy(&imm64, pc, 8); pc += 8;
    /// ```
    fn operand_reads(&self) -> Vec<(String, String)>;

    /// The C statement(s) to execute for this opcode.
    ///
    /// Multi-line strings are supported; each non-empty line is indented and
    /// emitted verbatim.  May include `#if`/`#else`/`#endif` directives.
    fn execution_code(&self, operands: &[(String, String)]) -> String;

    /// Optional C helper code emitted once before the function definition.
    ///
    /// The compiler deduplicates identical helper blocks.
    fn helper_code(&self) -> String {
        String::new()
    }
}

// ── COpcodeGen for MiniBc ─────────────────────────────────────────────────────

impl COpcodeGen for MiniBc {
    fn opcode_value(&self) -> u8 {
        (*self).into()
    }

    fn operand_count(&self) -> usize {
        match self {
            MiniBc::Exit => 0,
            MiniBc::Increment => 1,
            // 2-byte ops: dst + val byte
            MiniBc::LoadConst => 2,
            // 2-byte ops: src + dst (no form byte for R1/R4 fixed-width ops)
            MiniBc::BitwiseNot
            | MiniBc::BitwiseNot32
            | MiniBc::BitwiseNot64
            | MiniBc::UnboxPtr
            | MiniBc::IsFloat
            | MiniBc::GetTag
            | MiniBc::F64ToI64
            | MiniBc::I64ToF64
            | MiniBc::BoxI64
            | MiniBc::UnboxI64
            | MiniBc::FFloor
            | MiniBc::FTrunc => 2,
            // 3-byte ops: src + dst + form (Move/SpillStore/SpillLoad need form)
            MiniBc::Move => 3,
            // 2-byte ops: dst + 8-byte immediate (counted as 9 total)
            MiniBc::LoadConst64 => 2,
            // 3-byte ops: a + b + c (fixed-width arithmetic)
            MiniBc::Add
            | MiniBc::Subtract
            | MiniBc::Multiply
            | MiniBc::ShiftLeft
            | MiniBc::ShiftRight
            | MiniBc::ShiftRightUnsigned
            | MiniBc::BitwiseAnd
            | MiniBc::BitwiseOr
            | MiniBc::BitwiseXor
            | MiniBc::FAdd
            | MiniBc::FSubtract
            | MiniBc::FMultiply
            | MiniBc::FDivide
            | MiniBc::FModulo
            | MiniBc::FMin
            | MiniBc::Eq
            | MiniBc::Neq
            | MiniBc::Lt
            | MiniBc::Lte
            | MiniBc::Gt
            | MiniBc::Gte
            | MiniBc::BitwiseOr32
            | MiniBc::BitwiseAnd32
            | MiniBc::BitwiseXor32
            | MiniBc::ShiftLeft32
            | MiniBc::ShiftRight32
            | MiniBc::ShiftRightUnsigned32
            | MiniBc::Add32
            | MiniBc::Subtract32
            | MiniBc::Multiply32
            | MiniBc::Eq32
            | MiniBc::Add64
            | MiniBc::Subtract64
            | MiniBc::Multiply64
            | MiniBc::BitwiseAnd64
            | MiniBc::BitwiseOr64
            | MiniBc::BitwiseXor64
            | MiniBc::ShiftLeft64
            | MiniBc::ShiftRight64
            | MiniBc::ShiftRightUnsigned64 => 3,
            // BoxPtr: src + tag + dst
            MiniBc::BoxPtr => 3,
            // Convert: src + dst + kind
            MiniBc::Convert => 3,
            // SpillStore: src + slot + form
            // SpillLoad: slot + dst + form
            MiniBc::SpillStore | MiniBc::SpillLoad => 3,
            // Push: src + form. Pop: dst + form.
            MiniBc::Push | MiniBc::Pop => 2,
            // AluRaw: a + b + dst + sub. AluUn: src + dst + sub.
            MiniBc::AluRaw => 4,
            MiniBc::AluUn => 3,
            MiniBc::Trap => 0,
            _ => unreachable!("unknown MiniBc variant"),
        }
    }

    fn operand_reads(&self) -> Vec<(String, String)> {
        macro_rules! ops {
            ($( $n:expr => $t:expr ),* $(,)?) => {
                vec![ $( ($n.to_string(), $t.to_string()) ),* ]
            };
        }
        match self {
            MiniBc::Exit => vec![],
            MiniBc::LoadConst => ops!["a" => "u8", "b" => "u8"],
            MiniBc::LoadConst64 => ops!["a" => "u8", "imm64" => "u8[8]"],
            // Move: src, dst, form (form byte selects R1/R2/R4)
            MiniBc::Move => ops!["a" => "u8", "b" => "u8", "form" => "u8"],
            // R1 raw-int 3-operand ops
            MiniBc::Add
            | MiniBc::Subtract
            | MiniBc::Multiply
            | MiniBc::ShiftLeft
            | MiniBc::ShiftRight
            | MiniBc::ShiftRightUnsigned
            | MiniBc::BitwiseAnd
            | MiniBc::BitwiseOr
            | MiniBc::BitwiseXor => ops!["a" => "u8", "b" => "u8", "c" => "u8"],
            // R1 raw-int 2-operand ops
            MiniBc::BitwiseNot => ops!["a" => "u8", "b" => "u8"],
            MiniBc::Increment => ops!["a" => "u8"],
            // R4 f64 ops
            MiniBc::FAdd
            | MiniBc::FSubtract
            | MiniBc::FMultiply
            | MiniBc::FDivide
            | MiniBc::FModulo
            | MiniBc::FMin => {
                ops!["a" => "u8", "b" => "u8", "c" => "u8"]
            }
            MiniBc::FFloor | MiniBc::FTrunc => ops!["a" => "u8", "b" => "u8"],
            // R4 comparison ops
            MiniBc::Eq | MiniBc::Neq | MiniBc::Lt | MiniBc::Lte | MiniBc::Gt | MiniBc::Gte => {
                ops!["a" => "u8", "b" => "u8", "c" => "u8"]
            }
            // NaN-box ops
            MiniBc::BoxPtr => ops!["a" => "u8", "tag" => "u8", "b" => "u8"],
            MiniBc::UnboxPtr | MiniBc::IsFloat | MiniBc::GetTag => {
                ops!["a" => "u8", "b" => "u8"]
            }
            // R2 raw-int ops
            MiniBc::BitwiseOr32
            | MiniBc::BitwiseAnd32
            | MiniBc::BitwiseXor32
            | MiniBc::ShiftLeft32
            | MiniBc::ShiftRight32
            | MiniBc::ShiftRightUnsigned32
            | MiniBc::Add32
            | MiniBc::Subtract32
            | MiniBc::Multiply32
            | MiniBc::Eq32 => ops!["a" => "u8", "b" => "u8", "c" => "u8"],
            MiniBc::BitwiseNot32 => ops!["a" => "u8", "b" => "u8"],
            // R4 raw-int 64-bit ops
            MiniBc::Add64
            | MiniBc::Subtract64
            | MiniBc::Multiply64
            | MiniBc::BitwiseAnd64
            | MiniBc::BitwiseOr64
            | MiniBc::BitwiseXor64
            | MiniBc::ShiftLeft64
            | MiniBc::ShiftRight64
            | MiniBc::ShiftRightUnsigned64 => ops!["a" => "u8", "b" => "u8", "c" => "u8"],
            MiniBc::BitwiseNot64 | MiniBc::F64ToI64 | MiniBc::I64ToF64 => {
                ops!["a" => "u8", "b" => "u8"]
            }
            // NaN-boxed i64 ops (R4)
            MiniBc::BoxI64 | MiniBc::UnboxI64 => ops!["a" => "u8", "b" => "u8"],
            // Convert: src, dst, kind-byte
            MiniBc::Convert => ops!["a" => "u8", "b" => "u8", "kind" => "u8"],
            // AluRaw: a, b, dst, sub-op byte (reuses the declared `tag` var)
            MiniBc::AluRaw => ops!["a" => "u8", "b" => "u8", "c" => "u8", "tag" => "u8"],
            // AluUn: src, dst, sub-op byte
            MiniBc::AluUn => ops!["a" => "u8", "b" => "u8", "tag" => "u8"],
            MiniBc::Trap => vec![],
            // SpillStore: src, slot, form
            MiniBc::SpillStore => ops!["a" => "u8", "slot" => "u8", "form" => "u8"],
            // SpillLoad: slot, dst, form
            MiniBc::SpillLoad => ops!["slot" => "u8", "b" => "u8", "form" => "u8"],
            // Push: src, form. Pop: dst, form.
            MiniBc::Push => ops!["a" => "u8", "form" => "u8"],
            MiniBc::Pop => ops!["a" => "u8", "form" => "u8"],
            _ => unreachable!("unknown MiniBc variant"),
        }
    }

    fn execution_code(&self, _operands: &[(String, String)]) -> String {
        match self {
            MiniBc::Exit => "".to_string(),

            // ── LoadConst: write R1 (raw 16-bit, 0..255) ─────────────────────
            // `b` is the immediate byte; store it as a raw uint16_t in 1 register.
            MiniBc::LoadConst => "mn_s1(store, a, (uint16_t)b);".to_string(),

            // ── LoadConst64: write R4 (raw 64-bit, 4 registers) ──────────────
            MiniBc::LoadConst64 => "mn_s4(store, a, imm64);".to_string(),

            // ── Move: form-dispatched copy (R1/R2/R4 per form byte) ───────────
            MiniBc::Move => "mn_sf(store, b, (uint8_t)form, mn_gf(store, a, (uint8_t)form));".to_string(),

            // ── R1 raw 16-bit integer ops ─────────────────────────────────────
            // All read/write via mn_g1/mn_s1 (1 register, raw uint16_t).
            // Arithmetic is wrapping (C unsigned overflow is well-defined).
            MiniBc::Add => {
                "mn_s1(store, c, (uint16_t)(mn_g1(store, a) + mn_g1(store, b)));".to_string()
            }
            MiniBc::Subtract => {
                "mn_s1(store, c, (uint16_t)(mn_g1(store, a) - mn_g1(store, b)));".to_string()
            }
            MiniBc::Multiply => {
                "mn_s1(store, c, (uint16_t)(mn_g1(store, a) * mn_g1(store, b)));".to_string()
            }
            MiniBc::ShiftLeft => {
                "mn_s1(store, c, (uint16_t)(mn_g1(store, a) << (mn_g1(store, b) & 15u)));".to_string()
            }
            MiniBc::ShiftRight => {
                // Arithmetic (signed) right shift within 16 bits.
                "mn_s1(store, c, (uint16_t)((int16_t)mn_g1(store, a) >> (mn_g1(store, b) & 15u)));".to_string()
            }
            MiniBc::ShiftRightUnsigned => {
                "mn_s1(store, c, (uint16_t)(mn_g1(store, a) >> (mn_g1(store, b) & 15u)));".to_string()
            }
            MiniBc::BitwiseAnd => {
                "mn_s1(store, c, (uint16_t)(mn_g1(store, a) & mn_g1(store, b)));".to_string()
            }
            MiniBc::BitwiseOr => {
                "mn_s1(store, c, (uint16_t)(mn_g1(store, a) | mn_g1(store, b)));".to_string()
            }
            MiniBc::BitwiseXor => {
                "mn_s1(store, c, (uint16_t)(mn_g1(store, a) ^ mn_g1(store, b)));".to_string()
            }
            MiniBc::BitwiseNot => {
                "mn_s1(store, b, (uint16_t)~mn_g1(store, a));".to_string()
            }
            MiniBc::Increment => {
                "mn_s1(store, a, (uint16_t)(mn_g1(store, a) + 1u));".to_string()
            }

            // ── R4 f64 generic ops ────────────────────────────────────────────
            MiniBc::FAdd => {
                "{ double _a = mn_slot_to_f64(mn_g4(store, a)), _b = mn_slot_to_f64(mn_g4(store, b)); \
                   mn_s4(store, c, mn_double_to_slot(_a + _b)); }"
                    .to_string()
            }
            MiniBc::FSubtract => {
                "{ double _a = mn_slot_to_f64(mn_g4(store, a)), _b = mn_slot_to_f64(mn_g4(store, b)); \
                   mn_s4(store, c, mn_double_to_slot(_a - _b)); }"
                    .to_string()
            }
            MiniBc::FMultiply => {
                "{ double _a = mn_slot_to_f64(mn_g4(store, a)), _b = mn_slot_to_f64(mn_g4(store, b)); \
                   mn_s4(store, c, mn_double_to_slot(_a * _b)); }"
                    .to_string()
            }
            MiniBc::FDivide => {
                "{ double _a = mn_slot_to_f64(mn_g4(store, a)), _b = mn_slot_to_f64(mn_g4(store, b)); \
                   mn_s4(store, c, mn_double_to_slot(_a / _b)); }"
                    .to_string()
            }
            MiniBc::FModulo => {
                "{ double _a = mn_slot_to_f64(mn_g4(store, a)), _b = mn_slot_to_f64(mn_g4(store, b)); \
                   mn_s4(store, c, mn_double_to_slot(fmod(_a, _b))); }"
                    .to_string()
            }
            MiniBc::FFloor => {
                "mn_s4(store, b, mn_double_to_slot(floor(mn_slot_to_f64(mn_g4(store, a)))));"
                    .to_string()
            }
            MiniBc::FTrunc => {
                "mn_s4(store, b, mn_double_to_slot(trunc(mn_slot_to_f64(mn_g4(store, a)))));"
                    .to_string()
            }
            MiniBc::FMin => {
                "{ double _a = mn_slot_to_f64(mn_g4(store, a)), _b = mn_slot_to_f64(mn_g4(store, b)); \
                   mn_s4(store, c, mn_double_to_slot(fmin(_a, _b))); }"
                    .to_string()
            }

            // ── R4 comparison ops (produce MN_TRUE/MN_FALSE, not raw 0/1) ─────
            //
            // Eq/Neq compare the raw 64-bit slot bits directly; Lt/Lte/Gt/Gte
            // reinterpret both operands as `double` first (bitwise ordering of
            // two doubles does not match numeric ordering).
            MiniBc::Eq => {
                "mn_s4(store, c, mn_g4(store, a) == mn_g4(store, b) ? MN_TRUE : MN_FALSE);".to_string()
            }
            MiniBc::Neq => {
                "mn_s4(store, c, mn_g4(store, a) != mn_g4(store, b) ? MN_TRUE : MN_FALSE);".to_string()
            }
            MiniBc::Lt => {
                "mn_s4(store, c, mn_slot_to_f64(mn_g4(store, a)) < mn_slot_to_f64(mn_g4(store, b)) ? MN_TRUE : MN_FALSE);".to_string()
            }
            MiniBc::Lte => {
                "mn_s4(store, c, mn_slot_to_f64(mn_g4(store, a)) <= mn_slot_to_f64(mn_g4(store, b)) ? MN_TRUE : MN_FALSE);".to_string()
            }
            MiniBc::Gt => {
                "mn_s4(store, c, mn_slot_to_f64(mn_g4(store, a)) > mn_slot_to_f64(mn_g4(store, b)) ? MN_TRUE : MN_FALSE);".to_string()
            }
            MiniBc::Gte => {
                "mn_s4(store, c, mn_slot_to_f64(mn_g4(store, a)) >= mn_slot_to_f64(mn_g4(store, b)) ? MN_TRUE : MN_FALSE);".to_string()
            }

            // ── R4 NaN-box ops ────────────────────────────────────────────────
            MiniBc::BoxPtr => {
                // Source is R4: read 4 regs as uint64_t, interpret as f64 index.
                "#if defined(__LP64__) || defined(_WIN64)\n\
                   mn_s4(store, b, mn_box_ptr((uint32_t)(uint64_t)mn_slot_to_f64(mn_g4(store, a)), (uint8_t)tag));\n\
                 #else\n\
                   mn_s4(store, b, mn_box_ptr((void *)(uintptr_t)(uint32_t)(uint64_t)mn_slot_to_f64(mn_g4(store, a)), (uint8_t)tag));\n\
                 #endif"
                    .to_string()
            }
            MiniBc::UnboxPtr => {
                // Result stored as f64 in R4.
                "#if defined(__LP64__) || defined(_WIN64)\n\
                   mn_s4(store, b, mn_double_to_slot((double)mn_unbox_ptr(mn_g4(store, a))));\n\
                 #else\n\
                   mn_s4(store, b, mn_double_to_slot((double)(uintptr_t)mn_unbox_ptr(mn_g4(store, a))));\n\
                 #endif"
                    .to_string()
            }
            MiniBc::IsFloat => {
                "mn_s4(store, b, mn_double_to_slot(mn_is_float(mn_g4(store, a)) ? 1.0 : 0.0));".to_string()
            }
            MiniBc::GetTag => {
                "mn_s4(store, b, mn_double_to_slot((double)mn_get_tag(mn_g4(store, a))));".to_string()
            }

            // ── R2 raw 32-bit integer ops ─────────────────────────────────────
            // Operands are already raw 32-bit integers in 2 registers.
            // NO f64 conversion — pure raw integer arithmetic.
            MiniBc::BitwiseOr32 => {
                "mn_s2(store, c, mn_g2(store, a) | mn_g2(store, b));".to_string()
            }
            MiniBc::BitwiseAnd32 => {
                "mn_s2(store, c, mn_g2(store, a) & mn_g2(store, b));".to_string()
            }
            MiniBc::BitwiseXor32 => {
                "mn_s2(store, c, mn_g2(store, a) ^ mn_g2(store, b));".to_string()
            }
            MiniBc::BitwiseNot32 => {
                "mn_s2(store, b, ~mn_g2(store, a));".to_string()
            }
            MiniBc::ShiftLeft32 => {
                "mn_s2(store, c, (uint32_t)(mn_g2(store, a) << (mn_g2(store, b) & 31u)));".to_string()
            }
            MiniBc::ShiftRight32 => {
                // Arithmetic (signed) right shift.
                "mn_s2(store, c, (uint32_t)((int32_t)mn_g2(store, a) >> (mn_g2(store, b) & 31u)));".to_string()
            }
            MiniBc::ShiftRightUnsigned32 => {
                "mn_s2(store, c, mn_g2(store, a) >> (mn_g2(store, b) & 31u));".to_string()
            }
            MiniBc::Add32 => {
                "mn_s2(store, c, (uint32_t)(mn_g2(store, a) + mn_g2(store, b)));".to_string()
            }
            MiniBc::Subtract32 => {
                "mn_s2(store, c, (uint32_t)(mn_g2(store, a) - mn_g2(store, b)));".to_string()
            }
            MiniBc::Multiply32 => {
                "mn_s2(store, c, (uint32_t)(mn_g2(store, a) * mn_g2(store, b)));".to_string()
            }
            MiniBc::Eq32 => {
                "mn_s2(store, c, (uint32_t)(mn_g2(store, a) == mn_g2(store, b)));".to_string()
            }

            // ── R4 raw 64-bit integer ops ─────────────────────────────────────
            MiniBc::Add64 => {
                "mn_s4(store, c, (uint64_t)((int64_t)mn_g4(store, a) + (int64_t)mn_g4(store, b)));".to_string()
            }
            MiniBc::Subtract64 => {
                "mn_s4(store, c, (uint64_t)((int64_t)mn_g4(store, a) - (int64_t)mn_g4(store, b)));".to_string()
            }
            MiniBc::Multiply64 => {
                "mn_s4(store, c, (uint64_t)((int64_t)mn_g4(store, a) * (int64_t)mn_g4(store, b)));".to_string()
            }
            MiniBc::BitwiseAnd64 => {
                "mn_s4(store, c, mn_g4(store, a) & mn_g4(store, b));".to_string()
            }
            MiniBc::BitwiseOr64 => {
                "mn_s4(store, c, mn_g4(store, a) | mn_g4(store, b));".to_string()
            }
            MiniBc::BitwiseXor64 => {
                "mn_s4(store, c, mn_g4(store, a) ^ mn_g4(store, b));".to_string()
            }
            MiniBc::BitwiseNot64 => {
                "mn_s4(store, b, ~mn_g4(store, a));".to_string()
            }
            MiniBc::ShiftLeft64 => {
                "mn_s4(store, c, (uint64_t)((int64_t)mn_g4(store, a) << (mn_g4(store, b) & 63u)));".to_string()
            }
            MiniBc::ShiftRight64 => {
                "mn_s4(store, c, (uint64_t)((int64_t)mn_g4(store, a) >> (mn_g4(store, b) & 63u)));".to_string()
            }
            MiniBc::ShiftRightUnsigned64 => {
                "mn_s4(store, c, mn_g4(store, a) >> (mn_g4(store, b) & 63u));".to_string()
            }
            MiniBc::F64ToI64 => {
                "mn_s4(store, b, (uint64_t)(int64_t)mn_slot_to_f64(mn_g4(store, a)));".to_string()
            }
            MiniBc::I64ToF64 => {
                "mn_s4(store, b, mn_double_to_slot((double)(int64_t)mn_g4(store, a)));".to_string()
            }

            // ── NaN-boxed i64 ops (R4) ────────────────────────────────────────
            MiniBc::BoxI64 => {
                "mn_s4(store, b, mn_box_i64(hi_table, (int64_t)mn_g4(store, a)));".to_string()
            }
            MiniBc::UnboxI64 => {
                "mn_s4(store, b, (uint64_t)mn_unbox_i64(hi_table, mn_g4(store, a)));".to_string()
            }

            // ── Width-bridge Convert ──────────────────────────────────────────
            // Gathers src_form regs, sign/zero-extends per kind, scatters dst_form regs.
            // ConvKind encoding (matches ConvKind repr):
            //   0=WidenR1ToR2Zero  1=WidenR1ToR2Sign  2=WidenR2ToR4Zero  3=WidenR2ToR4Sign
            //   4=WidenR1ToR4Zero  5=WidenR1ToR4Sign  6=NarrowR2ToR1  7=NarrowR4ToR2  8=NarrowR4ToR1
            MiniBc::Convert => {
                r#"{ uint64_t _v;
  switch (kind) {
    case 0: _v = (uint64_t)mn_g1(store, a); break; /* R1→R2 zero */
    case 1: _v = (uint64_t)(int64_t)(int16_t)mn_g1(store, a); break; /* R1→R2 sign */
    case 2: _v = (uint64_t)mn_g2(store, a); break; /* R2→R4 zero */
    case 3: _v = (uint64_t)(int64_t)(int32_t)mn_g2(store, a); break; /* R2→R4 sign */
    case 4: _v = (uint64_t)mn_g1(store, a); break; /* R1→R4 zero */
    case 5: _v = (uint64_t)(int64_t)(int16_t)mn_g1(store, a); break; /* R1→R4 sign */
    case 6: _v = (uint64_t)mn_g2(store, a); break; /* R2→R1 (truncate) */
    case 7: _v = (uint64_t)mn_g4(store, a); break; /* R4→R2 (truncate) */
    default: _v = (uint64_t)mn_g4(store, a); break; /* R4→R1 (truncate, case 8) */
  }
  switch (kind) {
    case 0: case 1: mn_s2(store, b, (uint32_t)_v); break; /* dst=R2 */
    case 2: case 3: case 4: case 5: mn_s4(store, b, _v); break; /* dst=R4 */
    case 6: case 8: mn_s1(store, b, (uint16_t)_v); break; /* dst=R1 */
    default: mn_s2(store, b, (uint32_t)_v); break; /* case 7: dst=R2 */
  }
}"#.to_string()
            }

            // ── Spill ops (form-dispatched) ───────────────────────────────────
            MiniBc::SpillStore => "mn_spill[slot] = mn_gf(store, a, (uint8_t)form);".to_string(),
            MiniBc::SpillLoad => "mn_sf(store, b, (uint8_t)form, mn_spill[slot]);".to_string(),

            // ── Call stack ops (form-dispatched) ──────────────────────────────
            // `mn_call_stack`/`mn_call_sp` are file-scope globals (declared by
            // `helper_code` below), *not* locals like `mn_spill` — they must
            // survive across `mn_interpret` invocations, since a `Push`
            // (before a `Call` ext-op) and its matching `Pop` (at the start
            // of the continuation segment) run in *separate* calls to this
            // function from the harness's outer ext-op dispatch loop.
            MiniBc::Push => {
                "mn_call_stack[mn_call_sp++] = mn_gf(store, a, (uint8_t)form);".to_string()
            }
            MiniBc::Pop => {
                "mn_sf(store, a, (uint8_t)form, mn_call_stack[--mn_call_sp]);".to_string()
            }

            MiniBc::AluRaw => r#"switch (tag) {
      case 0x00: mn_alu_s4(store, c, (uint64_t)((uint32_t)mn_alu_g4(store, a) + (uint32_t)mn_alu_g4(store, b))); break;
      case 0x01: mn_alu_s4(store, c, (uint64_t)((uint32_t)mn_alu_g4(store, a) - (uint32_t)mn_alu_g4(store, b))); break;
      case 0x02: mn_alu_s4(store, c, (uint64_t)((uint32_t)mn_alu_g4(store, a) * (uint32_t)mn_alu_g4(store, b))); break;
      case 0x03: { int32_t _a = (int32_t)(uint32_t)mn_alu_g4(store, a), _b = (int32_t)(uint32_t)mn_alu_g4(store, b);
        if (_b == 0 || (_a == INT32_MIN && _b == -1)) mn_alu_trap("i32 div");
        mn_alu_s4(store, c, (uint64_t)(uint32_t)(_a / _b)); } break;
      case 0x04: { uint32_t _a = (uint32_t)mn_alu_g4(store, a), _b = (uint32_t)mn_alu_g4(store, b);
        if (_b == 0) mn_alu_trap("u32 div");
        mn_alu_s4(store, c, (uint64_t)(_a / _b)); } break;
      case 0x05: { int32_t _a = (int32_t)(uint32_t)mn_alu_g4(store, a), _b = (int32_t)(uint32_t)mn_alu_g4(store, b);
        if (_b == 0) mn_alu_trap("i32 rem");
        mn_alu_s4(store, c, (uint64_t)(uint32_t)((_a == INT32_MIN && _b == -1) ? 0 : _a % _b)); } break;
      case 0x06: { uint32_t _a = (uint32_t)mn_alu_g4(store, a), _b = (uint32_t)mn_alu_g4(store, b);
        if (_b == 0) mn_alu_trap("u32 rem");
        mn_alu_s4(store, c, (uint64_t)(_a % _b)); } break;
      case 0x07: mn_alu_s4(store, c, (uint64_t)((uint32_t)mn_alu_g4(store, a) & (uint32_t)mn_alu_g4(store, b))); break;
      case 0x08: mn_alu_s4(store, c, (uint64_t)((uint32_t)mn_alu_g4(store, a) | (uint32_t)mn_alu_g4(store, b))); break;
      case 0x09: mn_alu_s4(store, c, (uint64_t)((uint32_t)mn_alu_g4(store, a) ^ (uint32_t)mn_alu_g4(store, b))); break;
      case 0x0A: mn_alu_s4(store, c, (uint64_t)((uint32_t)mn_alu_g4(store, a) << ((uint32_t)mn_alu_g4(store, b) & 31u))); break;
      case 0x0B: mn_alu_s4(store, c, (uint64_t)(uint32_t)((int32_t)(uint32_t)mn_alu_g4(store, a) >> ((uint32_t)mn_alu_g4(store, b) & 31u))); break;
      case 0x0C: mn_alu_s4(store, c, (uint64_t)((uint32_t)mn_alu_g4(store, a) >> ((uint32_t)mn_alu_g4(store, b) & 31u))); break;
      case 0x0D: mn_alu_s4(store, c, (uint64_t)((uint32_t)mn_alu_g4(store, a) == (uint32_t)mn_alu_g4(store, b))); break;
      case 0x0E: mn_alu_s4(store, c, (uint64_t)((uint32_t)mn_alu_g4(store, a) != (uint32_t)mn_alu_g4(store, b))); break;
      case 0x0F: mn_alu_s4(store, c, (uint64_t)((int32_t)(uint32_t)mn_alu_g4(store, a) < (int32_t)(uint32_t)mn_alu_g4(store, b))); break;
      case 0x10: mn_alu_s4(store, c, (uint64_t)((uint32_t)mn_alu_g4(store, a) < (uint32_t)mn_alu_g4(store, b))); break;
      case 0x11: mn_alu_s4(store, c, (uint64_t)((int32_t)(uint32_t)mn_alu_g4(store, a) <= (int32_t)(uint32_t)mn_alu_g4(store, b))); break;
      case 0x12: mn_alu_s4(store, c, (uint64_t)((uint32_t)mn_alu_g4(store, a) <= (uint32_t)mn_alu_g4(store, b))); break;
      case 0x13: mn_alu_s4(store, c, (uint64_t)((int32_t)(uint32_t)mn_alu_g4(store, a) > (int32_t)(uint32_t)mn_alu_g4(store, b))); break;
      case 0x14: mn_alu_s4(store, c, (uint64_t)((uint32_t)mn_alu_g4(store, a) > (uint32_t)mn_alu_g4(store, b))); break;
      case 0x15: mn_alu_s4(store, c, (uint64_t)((int32_t)(uint32_t)mn_alu_g4(store, a) >= (int32_t)(uint32_t)mn_alu_g4(store, b))); break;
      case 0x16: mn_alu_s4(store, c, (uint64_t)((uint32_t)mn_alu_g4(store, a) >= (uint32_t)mn_alu_g4(store, b))); break;
      case 0x20: { int64_t _a = (int64_t)mn_alu_g4(store, a), _b = (int64_t)mn_alu_g4(store, b);
        if (_b == 0 || (_a == INT64_MIN && _b == -1)) mn_alu_trap("i64 div");
        mn_alu_s4(store, c, (uint64_t)(_a / _b)); } break;
      case 0x21: { uint64_t _a = mn_alu_g4(store, a), _b = mn_alu_g4(store, b);
        if (_b == 0) mn_alu_trap("u64 div");
        mn_alu_s4(store, c, _a / _b); } break;
      case 0x22: { int64_t _a = (int64_t)mn_alu_g4(store, a), _b = (int64_t)mn_alu_g4(store, b);
        if (_b == 0) mn_alu_trap("i64 rem");
        mn_alu_s4(store, c, (uint64_t)((_a == INT64_MIN && _b == -1) ? 0 : _a % _b)); } break;
      case 0x23: { uint64_t _a = mn_alu_g4(store, a), _b = mn_alu_g4(store, b);
        if (_b == 0) mn_alu_trap("u64 rem");
        mn_alu_s4(store, c, _a % _b); } break;
      case 0x24: mn_alu_s4(store, c, (uint64_t)(mn_alu_g4(store, a) == mn_alu_g4(store, b))); break;
      case 0x25: mn_alu_s4(store, c, (uint64_t)(mn_alu_g4(store, a) != mn_alu_g4(store, b))); break;
      case 0x26: mn_alu_s4(store, c, (uint64_t)((int64_t)mn_alu_g4(store, a) < (int64_t)mn_alu_g4(store, b))); break;
      case 0x27: mn_alu_s4(store, c, (uint64_t)(mn_alu_g4(store, a) < mn_alu_g4(store, b))); break;
      case 0x28: mn_alu_s4(store, c, (uint64_t)((int64_t)mn_alu_g4(store, a) <= (int64_t)mn_alu_g4(store, b))); break;
      case 0x29: mn_alu_s4(store, c, (uint64_t)(mn_alu_g4(store, a) <= mn_alu_g4(store, b))); break;
      case 0x2A: mn_alu_s4(store, c, (uint64_t)((int64_t)mn_alu_g4(store, a) > (int64_t)mn_alu_g4(store, b))); break;
      case 0x2B: mn_alu_s4(store, c, (uint64_t)(mn_alu_g4(store, a) > mn_alu_g4(store, b))); break;
      case 0x2C: mn_alu_s4(store, c, (uint64_t)((int64_t)mn_alu_g4(store, a) >= (int64_t)mn_alu_g4(store, b))); break;
      case 0x2D: mn_alu_s4(store, c, (uint64_t)(mn_alu_g4(store, a) >= mn_alu_g4(store, b))); break;
      case 0x40: mn_alu_s4(store, c, mn_alu_slot_f32(mn_alu_f32(mn_alu_g4(store, a)) + mn_alu_f32(mn_alu_g4(store, b)))); break;
      case 0x41: mn_alu_s4(store, c, mn_alu_slot_f32(mn_alu_f32(mn_alu_g4(store, a)) - mn_alu_f32(mn_alu_g4(store, b)))); break;
      case 0x42: mn_alu_s4(store, c, mn_alu_slot_f32(mn_alu_f32(mn_alu_g4(store, a)) * mn_alu_f32(mn_alu_g4(store, b)))); break;
      case 0x43: mn_alu_s4(store, c, mn_alu_slot_f32(mn_alu_f32(mn_alu_g4(store, a)) / mn_alu_f32(mn_alu_g4(store, b)))); break;
      case 0x44: mn_alu_s4(store, c, (uint64_t)(mn_alu_f32(mn_alu_g4(store, a)) == mn_alu_f32(mn_alu_g4(store, b)))); break;
      case 0x45: mn_alu_s4(store, c, (uint64_t)(mn_alu_f32(mn_alu_g4(store, a)) != mn_alu_f32(mn_alu_g4(store, b)))); break;
      case 0x46: mn_alu_s4(store, c, (uint64_t)(mn_alu_f32(mn_alu_g4(store, a)) < mn_alu_f32(mn_alu_g4(store, b)))); break;
      case 0x47: mn_alu_s4(store, c, (uint64_t)(mn_alu_f32(mn_alu_g4(store, a)) <= mn_alu_f32(mn_alu_g4(store, b)))); break;
      case 0x48: mn_alu_s4(store, c, (uint64_t)(mn_alu_f32(mn_alu_g4(store, a)) > mn_alu_f32(mn_alu_g4(store, b)))); break;
      case 0x49: mn_alu_s4(store, c, (uint64_t)(mn_alu_f32(mn_alu_g4(store, a)) >= mn_alu_f32(mn_alu_g4(store, b)))); break;
      case 0x60: { double _a = mn_alu_f64(mn_alu_g4(store, a)), _b = mn_alu_f64(mn_alu_g4(store, b));
        mn_alu_s4(store, c, mn_alu_slot_f64(isnan(_a) || isnan(_b) ? mn_alu_f64(UINT64_C(0x7ff8000000000000)) : (_a == _b ? (signbit(_a) ? _b : _a) : (_a > _b ? _a : _b)))); } break;
      case 0x61: mn_alu_s4(store, c, (uint64_t)(mn_alu_f64(mn_alu_g4(store, a)) == mn_alu_f64(mn_alu_g4(store, b)))); break;
      case 0x62: mn_alu_s4(store, c, (uint64_t)(mn_alu_f64(mn_alu_g4(store, a)) != mn_alu_f64(mn_alu_g4(store, b)))); break;
      case 0x63: mn_alu_s4(store, c, (uint64_t)(mn_alu_f64(mn_alu_g4(store, a)) < mn_alu_f64(mn_alu_g4(store, b)))); break;
      case 0x64: mn_alu_s4(store, c, (uint64_t)(mn_alu_f64(mn_alu_g4(store, a)) <= mn_alu_f64(mn_alu_g4(store, b)))); break;
      case 0x65: mn_alu_s4(store, c, (uint64_t)(mn_alu_f64(mn_alu_g4(store, a)) > mn_alu_f64(mn_alu_g4(store, b)))); break;
      case 0x66: mn_alu_s4(store, c, (uint64_t)(mn_alu_f64(mn_alu_g4(store, a)) >= mn_alu_f64(mn_alu_g4(store, b)))); break;
      default: mn_alu_trap("AluRaw: unassigned sub-op");
    }"#.to_string(),
            MiniBc::Trap => "mn_alu_trap(\"trap opcode\");".to_string(),
            MiniBc::AluUn => r#"switch (tag) {
      case 0x00: mn_alu_s4(store, b, (uint64_t)((uint32_t)mn_alu_g4(store, a) == 0)); break;
      case 0x01: mn_alu_s4(store, b, (uint64_t)(mn_alu_g4(store, a) == 0)); break;
      case 0x02: mn_alu_s4(store, b, (uint64_t)(uint32_t)mn_alu_g4(store, a)); break;
      case 0x03: mn_alu_s4(store, b, (uint64_t)(int64_t)(int32_t)(uint32_t)mn_alu_g4(store, a)); break;
      case 0x04: mn_alu_s4(store, b, (uint64_t)(uint32_t)mn_alu_g4(store, a)); break;
      case 0x05: mn_alu_s4(store, b, (uint64_t)(uint32_t)(int32_t)(int8_t)(uint8_t)mn_alu_g4(store, a)); break;
      case 0x06: mn_alu_s4(store, b, (uint64_t)(uint8_t)mn_alu_g4(store, a)); break;
      case 0x07: mn_alu_s4(store, b, (uint64_t)(uint32_t)(int32_t)(int16_t)(uint16_t)mn_alu_g4(store, a)); break;
      case 0x08: mn_alu_s4(store, b, (uint64_t)(uint16_t)mn_alu_g4(store, a)); break;
      case 0x10: { double _t = trunc(mn_alu_f64(mn_alu_g4(store, a)));
        if (isnan(_t) || _t < -2147483648.0 || _t > 2147483647.0) mn_alu_trap("trunc i32s");
        mn_alu_s4(store, b, (uint64_t)(uint32_t)(int32_t)_t); } break;
      case 0x11: { double _t = trunc(mn_alu_f64(mn_alu_g4(store, a)));
        if (isnan(_t) || _t <= -1.0 || _t > 4294967295.0) mn_alu_trap("trunc i32u");
        mn_alu_s4(store, b, (uint64_t)(uint32_t)_t); } break;
      case 0x12: { double _t = trunc(mn_alu_f64(mn_alu_g4(store, a)));
        if (isnan(_t) || _t < -9223372036854775808.0 || _t >= 9223372036854775808.0) mn_alu_trap("trunc i64s");
        mn_alu_s4(store, b, (uint64_t)(int64_t)_t); } break;
      case 0x13: { double _t = trunc(mn_alu_f64(mn_alu_g4(store, a)));
        if (isnan(_t) || _t <= -1.0 || _t >= 18446744073709551616.0) mn_alu_trap("trunc i64u");
        mn_alu_s4(store, b, (uint64_t)_t); } break;
      case 0x14: { double _t = trunc(mn_alu_f64(mn_alu_g4(store, a)));
        mn_alu_s4(store, b, (uint64_t)(uint32_t)(isnan(_t) ? 0 : _t >= 2147483648.0 ? INT32_MAX : _t < -2147483648.0 ? INT32_MIN : (int32_t)_t)); } break;
      case 0x15: { double _t = trunc(mn_alu_f64(mn_alu_g4(store, a)));
        mn_alu_s4(store, b, (uint64_t)(uint32_t)(isnan(_t) || _t <= 0.0 ? 0 : _t >= 4294967296.0 ? UINT32_MAX : (uint32_t)_t)); } break;
      case 0x16: { double _t = trunc(mn_alu_f64(mn_alu_g4(store, a)));
        mn_alu_s4(store, b, (uint64_t)(isnan(_t) ? 0 : _t >= 9223372036854775808.0 ? INT64_MAX : _t < -9223372036854775808.0 ? INT64_MIN : (int64_t)_t)); } break;
      case 0x17: { double _t = trunc(mn_alu_f64(mn_alu_g4(store, a)));
        mn_alu_s4(store, b, (uint64_t)(isnan(_t) || _t <= 0.0 ? 0 : _t >= 18446744073709551616.0 ? UINT64_MAX : _t)); } break;
      case 0x20: mn_alu_s4(store, b, mn_alu_slot_f32((float)mn_alu_f64(mn_alu_g4(store, a)))); break;
      case 0x21: mn_alu_s4(store, b, mn_alu_slot_f64((double)mn_alu_f32(mn_alu_g4(store, a)))); break;
      case 0x22: mn_alu_s4(store, b, mn_alu_slot_f32(fabsf(mn_alu_f32(mn_alu_g4(store, a))))); break;
      case 0x23: mn_alu_s4(store, b, mn_alu_slot_f64(fabs(mn_alu_f64(mn_alu_g4(store, a))))); break;
      case 0x24: mn_alu_s4(store, b, mn_alu_slot_f64(ceil(mn_alu_f64(mn_alu_g4(store, a))))); break;
      case 0x25: mn_alu_s4(store, b, mn_alu_slot_f64(sqrt(mn_alu_f64(mn_alu_g4(store, a))))); break;
      case 0x26: mn_alu_s4(store, b, mn_alu_slot_f64(rint(mn_alu_f64(mn_alu_g4(store, a))))); break;
      case 0x27: mn_alu_s4(store, b, mn_alu_slot_f64(-mn_alu_f64(mn_alu_g4(store, a)))); break;
      case 0x30: mn_alu_s4(store, b, mn_alu_slot_f64((double)(int32_t)(uint32_t)mn_alu_g4(store, a))); break;
      case 0x31: mn_alu_s4(store, b, mn_alu_slot_f64((double)(uint32_t)mn_alu_g4(store, a))); break;
      case 0x32: mn_alu_s4(store, b, mn_alu_slot_f64((double)(int64_t)mn_alu_g4(store, a))); break;
      case 0x33: mn_alu_s4(store, b, mn_alu_slot_f64((double)mn_alu_g4(store, a))); break;
      default: mn_alu_trap("AluUn: unassigned sub-op");
    }"#.to_string(),

            _ => unreachable!("unknown MiniBc variant"),
        }
    }

    fn helper_code(&self) -> String {
        match self {
            // All ops need the NANBOX_HELPERS (which now includes mn_g1..mn_s4 helpers).
            MiniBc::FAdd
            | MiniBc::FSubtract
            | MiniBc::FMultiply
            | MiniBc::FDivide
            | MiniBc::FModulo
            | MiniBc::FFloor
            | MiniBc::FTrunc
            | MiniBc::FMin
            | MiniBc::Eq
            | MiniBc::Neq
            | MiniBc::Lt
            | MiniBc::Lte
            | MiniBc::Gt
            | MiniBc::Gte
            | MiniBc::BoxPtr
            | MiniBc::UnboxPtr
            | MiniBc::IsFloat
            | MiniBc::GetTag => NANBOX_HELPERS.into(),
            MiniBc::AluRaw | MiniBc::AluUn | MiniBc::Trap => ALU_HELPERS.into(),
            MiniBc::LoadConst
            | MiniBc::LoadConst64
            | MiniBc::Move
            | MiniBc::Add
            | MiniBc::Subtract
            | MiniBc::Multiply
            | MiniBc::ShiftLeft
            | MiniBc::ShiftRight
            | MiniBc::ShiftRightUnsigned
            | MiniBc::BitwiseAnd
            | MiniBc::BitwiseOr
            | MiniBc::BitwiseXor
            | MiniBc::BitwiseNot
            | MiniBc::Increment => NANBOX_HELPERS.into(),
            MiniBc::BitwiseOr32
            | MiniBc::BitwiseAnd32
            | MiniBc::BitwiseXor32
            | MiniBc::BitwiseNot32
            | MiniBc::ShiftLeft32
            | MiniBc::ShiftRight32
            | MiniBc::ShiftRightUnsigned32
            | MiniBc::Add32
            | MiniBc::Subtract32
            | MiniBc::Multiply32
            | MiniBc::Eq32 => NANBOX_HELPERS.into(),
            MiniBc::F64ToI64 | MiniBc::I64ToF64 => NANBOX_HELPERS.into(),
            MiniBc::BoxI64 | MiniBc::UnboxI64 => NANBOX_HELPERS.into(),
            MiniBc::Convert => NANBOX_HELPERS.into(),
            MiniBc::SpillStore | MiniBc::SpillLoad => NANBOX_HELPERS.into(),
            // Global (not `mn_spill`-style local) call stack backing
            // `Push`/`Pop` — see their `execution_code` doc comment for why
            // it must be file-scope. `mn_call_sp` starts at 0 once per
            // process (the harness's outer loop makes one `main()`-scoped
            // C program per test, so this is never reused across tests).
            MiniBc::Push | MiniBc::Pop => {
                "static uint64_t mn_call_stack[1024];\nstatic int mn_call_sp = 0;\n".into()
            }
            MiniBc::Add64
            | MiniBc::Subtract64
            | MiniBc::Multiply64
            | MiniBc::BitwiseAnd64
            | MiniBc::BitwiseOr64
            | MiniBc::BitwiseXor64
            | MiniBc::BitwiseNot64
            | MiniBc::ShiftLeft64
            | MiniBc::ShiftRight64
            | MiniBc::ShiftRightUnsigned64 => NANBOX_HELPERS.into(),
            _ => String::new(),
        }
    }
}

// ── CInterpreterCompiler ──────────────────────────────────────────────────────

/// Generates a complete C interpreter header from [`COpcodeGen`] implementations.
pub struct CInterpreterCompiler {
    config: CCodegenConfig,
    opcodes: Vec<Box<dyn COpcodeGen>>,
}

impl CInterpreterCompiler {
    /// Create a compiler with default configuration.
    pub fn new() -> Self {
        Self {
            config: CCodegenConfig::default(),
            opcodes: Vec::new(),
        }
    }

    /// Create a compiler with custom configuration.
    pub fn with_config(config: CCodegenConfig) -> Self {
        Self {
            config,
            opcodes: Vec::new(),
        }
    }

    /// Register a single opcode.
    pub fn add_opcode(&mut self, opcode: Box<dyn COpcodeGen>) -> &mut Self {
        self.opcodes.push(opcode);
        self
    }

    /// Register every variant of an opcode enum that implements `TryFrom<u8>`.
    pub fn add_opcode_enum<T: COpcodeGen + TryFrom<u8> + 'static>(&mut self) -> &mut Self {
        for n in 0u8..=255 {
            if let Ok(opcode) = T::try_from(n) {
                self.opcodes.push(Box::new(opcode));
            }
        }
        self
    }

    fn result_struct(&self) -> String {
        format!(
            "typedef struct {name} {{ uint8_t *pc; }} {name};",
            name = self.config.result_struct_name
        )
    }

    fn function_header(&self) -> String {
        let name = &self.config.function_name;
        let ret = &self.config.result_struct_name;
        format!(
            "static inline {ret} {name}(uint16_t *store, void **regs, uint8_t *pc, MnHiTable *hi_table) {{"
        )
    }

    fn generate_switch_case(&self, opcode: &dyn COpcodeGen) -> String {
        let mut s = format!("    case 0x{:X}:\n", opcode.opcode_value());
        let operands = opcode.operand_reads();
        for (var, ty) in &operands {
            if ty == "u8[8]" {
                s.push_str(&format!(
                    "      uint64_t {var}; memcpy(&{var}, pc, 8); pc += 8;\n"
                ));
            } else {
                s.push_str(&format!("      {var} = *pc++;\n"));
            }
        }
        let exec = opcode.execution_code(&operands);
        for line in exec.lines() {
            if !line.trim().is_empty() {
                s.push_str(&format!("      {line}\n"));
            }
        }
        s.push_str("      break;\n");
        s
    }

    /// Generate the complete C interpreter header as a `String`.
    pub fn generate(&self) -> String {
        let mut out = String::new();
        out.push_str("#include <stdint.h>\n");
        out.push_str("#include <string.h>\n");
        out.push_str("#include <math.h>\n");
        out.push('\n');
        out.push_str(&self.result_struct());
        out.push_str("\n\n");

        let mut seen: BTreeSet<String> = BTreeSet::new();
        for op in &self.opcodes {
            let h = op.helper_code();
            if !h.is_empty() && seen.insert(h.clone()) {
                out.push_str(&h);
                out.push('\n');
            }
        }

        out.push_str(&self.function_header());
        out.push('\n');
        // Declare all operand variables used across all switch cases.
        // `kind`, `form`, `slot` are used by Convert and Move/SpillStore/SpillLoad.
        out.push_str("  uint32_t a, b, c, tag, form, slot, kind;\n");
        // `mn_spill` is a file-scope global (declared in NANBOX_HELPERS) —
        // see the comment there for why it must survive across dispatches.
        out.push_str(&format!(
            "  while (*pc != 0x{:X}) {{\n",
            self.config.exit_opcode
        ));
        out.push_str("    switch (*pc++) {\n");
        for op in &self.opcodes {
            out.push_str(&self.generate_switch_case(op.as_ref()));
        }
        out.push_str("    }\n");
        out.push_str("  }\n");
        out.push_str(&format!(
            "  return ({}){{ .pc = pc + 1 }};\n",
            self.config.result_struct_name
        ));
        out.push_str("}\n");
        out
    }
}

impl Default for CInterpreterCompiler {
    fn default() -> Self {
        Self::new()
    }
}

// ── SimpleOpcodeGen ───────────────────────────────────────────────────────────

/// Convenience builder for quick one-off [`COpcodeGen`] implementations.
///
/// ```rust,ignore
/// use dreamcompiler_minibc_c_interp::SimpleOpcodeGen;
///
/// let op = SimpleOpcodeGen::new(0x10)
///     .operand("a", "u8").operand("b", "u8").operand("c", "u8")
///     .code("mn_s1(store, c, (uint16_t)(mn_g1(store, a) + mn_g1(store, b)));");
/// ```
pub struct SimpleOpcodeGen {
    opcode: u8,
    operands: Vec<(String, String)>,
    code: String,
}

impl SimpleOpcodeGen {
    pub fn new(opcode: u8) -> Self {
        Self {
            opcode,
            operands: Vec::new(),
            code: String::new(),
        }
    }
    pub fn operand(mut self, name: impl Into<String>, ty: impl Into<String>) -> Self {
        self.operands.push((name.into(), ty.into()));
        self
    }
    pub fn code(mut self, code: impl Into<String>) -> Self {
        self.code = code.into();
        self
    }
}

impl COpcodeGen for SimpleOpcodeGen {
    fn opcode_value(&self) -> u8 {
        self.opcode
    }
    fn operand_count(&self) -> usize {
        self.operands
            .iter()
            .map(|(_, t)| if t == "u8[8]" { 8 } else { 1 })
            .sum()
    }
    fn operand_reads(&self) -> Vec<(String, String)> {
        self.operands.clone()
    }
    fn execution_code(&self, _: &[(String, String)]) -> String {
        self.code.clone()
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simple_codegen_contains_case_and_body() {
        let mut compiler = CInterpreterCompiler::new();
        compiler.add_opcode(Box::new(
            SimpleOpcodeGen::new(0x10)
                .operand("a", "u8")
                .operand("b", "u8")
                .operand("c", "u8")
                .code("mn_s1(store, c, (uint16_t)(mn_g1(store, a) + mn_g1(store, b)));"),
        ));
        let code = compiler.generate();
        assert!(code.contains("case 0x10:"), "missing switch case");
        assert!(
            code.contains("mn_s1(store, c, (uint16_t)(mn_g1(store, a) + mn_g1(store, b)));"),
            "missing body"
        );
    }

    #[test]
    fn generated_code_has_uint16_store_param() {
        let mut compiler = CInterpreterCompiler::new();
        compiler.add_opcode(Box::new(SimpleOpcodeGen::new(0x00).code("")));
        let code = compiler.generate();
        assert!(
            code.contains("uint16_t *store"),
            "store must be a uint16_t* parameter (16-bit register file)"
        );
        assert!(
            !code.contains("MN_STORE_PARAM"),
            "must not contain MN_STORE_PARAM"
        );
    }

    #[test]
    fn result_struct_has_only_pc() {
        let compiler = CInterpreterCompiler::new();
        let s = compiler.result_struct();
        assert!(s.contains("uint8_t *pc"), "result must carry pc");
        assert!(
            !s.contains("init_store"),
            "result must not carry init_store"
        );
    }

    #[test]
    fn helpers_deduplicated() {
        let mut compiler = CInterpreterCompiler::new();
        compiler.add_opcode(Box::new(MiniBc::BoxPtr));
        compiler.add_opcode(Box::new(MiniBc::UnboxPtr));
        let code = compiler.generate();
        let define_count = code.matches("#define MN_NAN_MASK").count();
        assert_eq!(define_count, 1, "helper block duplicated");
    }

    #[test]
    fn imm64_operand_uses_memcpy() {
        let mut compiler = CInterpreterCompiler::new();
        compiler.add_opcode(Box::new(MiniBc::LoadConst64));
        let code = compiler.generate();
        assert!(
            code.contains("memcpy(&imm64"),
            "LoadConst64 must use memcpy for 8-byte immediate"
        );
        assert!(code.contains("pc += 8"), "LoadConst64 must advance pc by 8");
        assert!(
            code.contains("uint64_t imm64;"),
            "imm64 must be declared at case scope"
        );
    }
}
