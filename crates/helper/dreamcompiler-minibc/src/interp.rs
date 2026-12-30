//! The stock MiniBC interpreter (`MiniInterp`) and the standard ext-op wire
//! format (`StdExtOp`), moved here from `dreamcompiler-minibc-interp` (which
//! re-exports them) so lightweight embedders (jsaw) can run MiniBC artifacts
//! without pulling in the DreamComp compiler pipeline.

use alloc::boxed::Box;
use alloc::vec::Vec;

use portal_pc_asm_common::types::reg::Reg;

use crate::nanbox::{self, FLOAT_NAN, NAN_MASK};
use alloc::vec;

use crate::ext_op::EncodeExtOp;
use crate::{AluRawOp, AluUnOp, ConvKind, Encode, MiniBc, MiniOp, RegForm};

#[derive(Debug, Clone, PartialEq)]
pub enum InterpError {
    /// The bytecode contained an opcode byte that is not a valid [`MiniBc`]
    /// variant.
    UnknownOpcode { opcode: u8, pc: usize },
    /// A decoded opcode is not yet implemented by this interpreter.
    UnimplementedOpcode(MiniBc),
    /// The bytecode is malformed (e.g. truncated immediate operand).
    MalformedBytecode { pc: usize, details: &'static str },
    /// A deterministic trap from a trapping operator (e.g. `AluRaw` division
    /// by zero or a trapping float→int conversion out of range). Unlike
    /// [`InterpError::MalformedBytecode`], this is the compiled program's own
    /// legitimate abnormal exit.
    Trapped { pc: usize, details: &'static str },
    /// The compiled program executed an uncaught `throw` with no enclosing
    /// handler anywhere in the (finite, fully-inlined) call chain. Unlike
    /// the other three variants, this is not a bug in the bytecode or
    /// interpreter -- it's the compiled program's own, legitimate abnormal
    /// exit. `value` is the raw register contents at the point of the
    /// throw (Phase 1: uninterpreted; no `Error`-shaped payload decoding
    /// exists until a later phase).
    Uncaught { value: u64 },
}

// ── StdExtOp ─────────────────────────────────────────────────────────────────

/// Standard ext-op set: unconditional and conditional absolute jumps.
///
/// Implements [`EncodeExtOp`] directly (as a self-type marker) — pass
/// `StdExtOp` as the `E` type parameter to `serialise_segments`.
///
/// Tags are chosen from the MiniBC **reserved** opcode range (`0x47–0xFE`)
/// so they never collide with any current or planned MiniBC opcode:
///
/// | Tag | Variant | Extra bytes |
/// |-----|---------|-------------|
/// | `0x80` | `Jump` | u32 LE target |
/// | `0x81` | `Cond` | reg u8, u32 LE target |
/// | `0x82` | `Table` | index_reg u8, n_arms u8, \[key:u32le arm_offset:u32le\]\*n, default:u32le |
/// | `0x83` | `TailCall` | func_reg u8 |
/// | `0x84` | `Call` | func_reg u8 |
#[derive(Debug, Clone, PartialEq)]
pub enum StdExtOp {
    /// Unconditional jump to `target` (u32 LE absolute byte offset).
    Jump { target: u32 },
    /// Conditional jump: if `store[cond_reg]` as f64 is non-zero go to
    /// `target`; otherwise fall through to the bytes immediately after this
    /// ext-op (the start of the next segment in the buffer).
    Cond { cond_reg: u8, target: u32 },
    /// Jump table: compare `store[index_reg]` (as u32) against each `key`;
    /// jump to the matching `arm_offset`, or `default_offset` if no match.
    /// `arms` is `[(key, arm_offset)]` in order; all offsets are absolute
    /// byte positions in the flat output buffer.
    Table {
        index_reg: u8,
        arms: Vec<(u32, u32)>,
        default_offset: u32,
    },
    /// Dynamic tail call: `store[func_reg]` is the byte offset of the
    /// callee entry point (a double encoding a small integer).  The
    /// interpreter jumps to that offset; `Reg(0..n)` hold the args.
    TailCall { func_reg: u8 },
    /// Dynamic non-tail call: like `TailCall`, but first pushes the byte
    /// offset immediately after this ext-op's own encoding (i.e. the start
    /// of the compiled continuation segment) onto the runtime call stack.
    /// The callee's own `Return`/halt then pops that address and resumes
    /// there instead of stopping — see `MiniInterp::run`'s halt handling.
    /// Any caller register still live after the call must be saved with
    /// `MiniOp::Push` before this ext-op and restored with `MiniOp::Pop`
    /// at the start of the continuation segment (the compiler's job, not
    /// this op's — it only manages control flow and the return address).
    Call { func_reg: u8 },
    /// Exceptions, Phase 1: a `CpsTerm::Throw` genuinely uncaught anywhere
    /// in the (finite, fully-inlined) activation chain. `store[val_reg]` is
    /// whatever value was thrown. The interpreter halts execution and
    /// returns `Err(InterpError::Uncaught{..})` instead of `Ok(())`.
    Throw { val_reg: u8 },
}

impl EncodeExtOp for StdExtOp {
    type ExtOp = StdExtOp;

    fn encode_ext_op(op: &StdExtOp, pc: u32, out: &mut dyn FnMut(u8)) -> u32 {
        match op {
            StdExtOp::Jump { target } => {
                out(0x80);
                for b in target.to_le_bytes() {
                    out(b);
                }
                pc + 5 // tag(1) + u32(4)
            }
            StdExtOp::Cond { cond_reg, target } => {
                out(0x81);
                out(*cond_reg);
                for b in target.to_le_bytes() {
                    out(b);
                }
                pc + 6 // tag(1) + reg(1) + u32(4)
            }
            StdExtOp::Table {
                index_reg,
                arms,
                default_offset,
            } => {
                // Encoding: tag(1) + index_reg(1) + n_arms(1) + [key:u32 offset:u32]*n + default:u32
                out(0x82);
                out(*index_reg);
                out(arms.len() as u8);
                for (key, offset) in arms {
                    for b in key.to_le_bytes() {
                        out(b);
                    }
                    for b in offset.to_le_bytes() {
                        out(b);
                    }
                }
                for b in default_offset.to_le_bytes() {
                    out(b);
                }
                pc + 3 + (arms.len() as u32 * 8) + 4
            }
            StdExtOp::TailCall { func_reg } => {
                out(0x83);
                out(*func_reg);
                pc + 2
            }
            StdExtOp::Call { func_reg } => {
                out(0x84);
                out(*func_reg);
                pc + 2
            }
            StdExtOp::Throw { val_reg } => {
                out(0x85);
                out(*val_reg);
                pc + 2
            }
        }
    }
}

impl StdExtOp {
    /// Byte offset of the `u32` target field within the ext-op's serialised
    /// bytes (i.e. relative to `SegmentInfo::ext_pc`).
    ///
    /// - `Jump`:  1 (after the `0x80` tag byte)
    /// - `Cond`:  2 (after the `0x81` tag byte + `cond_reg` byte)
    pub fn target_field_offset(&self) -> u32 {
        match self {
            StdExtOp::Jump { .. } => 1,
            StdExtOp::Cond { .. } => 2,
            StdExtOp::Table { .. } => 3, // not used for Table; arm offsets patched separately
            StdExtOp::TailCall { .. } => 0, // no target field
            StdExtOp::Call { .. } => 0,  // no target field
            StdExtOp::Throw { .. } => 0, // no target field
        }
    }

    /// Whether this ext-op contains a forward-reference sentinel (`u32::MAX`).
    pub fn is_forward_ref(&self) -> bool {
        match self {
            StdExtOp::Jump { target } => *target == u32::MAX,
            StdExtOp::Cond { target, .. } => *target == u32::MAX,
            StdExtOp::Table {
                arms,
                default_offset,
                ..
            } => arms.iter().any(|(_, o)| *o == u32::MAX) || *default_offset == u32::MAX,
            StdExtOp::TailCall { .. } => false,
            StdExtOp::Call { .. } => false,
            StdExtOp::Throw { .. } => false,
        }
    }
}

/// Pure-Rust MiniBC interpreter.
///
/// Owns a **flat 16-bit physical register file** (`Vec<u16>`) and a `hi_table`
/// for NaN-boxed i64 values. Register operands name a *physical base*; each
/// instruction gathers/scatters exactly its opcode's [`RegForm`] run of
/// contiguous 16-bit registers at that base (R1 = 1 reg / 16-bit raw int,
/// R2 = 2 regs / 32-bit raw int, R4 = 4 regs / 64-bit f64·raw-i64·NaN-box).
/// Non-overlapping base assignment is the caller's responsibility (the register
/// allocator, or a test author): two R4 values must be ≥ 4 bases apart.
///
/// Call [`MiniInterp::run`] with a byte slice (produced by [`StdEnv`]) and the
/// byte offset of the entry point.
///
/// Enable instruction-level tracing with [`MiniInterp::with_trace`] — each
/// opcode and control-flow decision is printed to `stderr`.
pub struct MiniInterp {
    /// Flat 16-bit physical register file: `store[base + k]` is the `k`-th
    /// register of a run based at `base`, little-endian. Accessed through the
    /// width-typed gather/scatter helpers (`g1`/`g2`/`g4`, `s1`/`s2`/`s4`) and
    /// the form-dispatched [`MiniInterp::gf`] / [`MiniInterp::sf`].
    store: Vec<u16>,
    /// High-bits table for NaN-boxed i64 values.
    ///
    /// Each entry holds `(i64 >> 16)` — the upper 48 bits of the i64.  The
    /// NaN-box payload carries a 32-bit index into this table (bits 47..16)
    /// plus the lower 16 bits of the i64 inline (bits 15..0).
    hi_table: Vec<u64>,
    /// Spill frame: backing storage for register-spill ops (`SpillStore` /
    /// `SpillLoad`).  Up to 64 slots; indexed by the `slot` operand byte.
    spill_frame: [u64; 64],
    /// Runtime call stack: backing storage for `MiniOp::Push`/`Pop` (register
    /// save/restore around a non-tail call) and `StdExtOp::Call`'s
    /// return-address pushes. Shared between the two so a call site's
    /// save/call/restore sequence and the eventual return-address pop stay
    /// correctly LIFO-nested with each other and with any calls nested
    /// inside the callee. Growable (unlike the fixed-size `spill_frame`)
    /// since call depth isn't bounded at compile time.
    call_stack: Vec<u64>,
    /// When `true`, each instruction and control-flow decision is printed
    /// to `stderr` before execution.
    trace: bool,
    /// The pc of the ext-op currently being handled by a host-op callback
    /// (0 outside one). For embedder diagnostics.
    pub current_ext_pc: usize,
    /// Hardware callback table for `0x90` ext-ops (GPIO and embedder overrides).
    pub hw_callbacks: Vec<fn(&[u64]) -> u64>,
    /// Stateful host ext-op table for `0x9B` ext-ops: unlike `hw_callbacks`
    /// (pure `fn(&[u64]) -> u64`), handlers receive `&mut MiniInterp` and may
    /// touch interpreter state (`virtual_memory`, `heap`, registers) — the
    /// extension point for embedder runtime surfaces such as jsaw's lanes.
    /// The op index selects the handler.
    pub host_ops: Vec<Box<dyn FnMut(&mut MiniInterp, &[u64]) -> u64>>,
    /// Flat virtual address space for static arrays.
    pub virtual_memory: Vec<u8>,
    /// Per-array virtual base addresses (byte offset into `virtual_memory`).
    pub array_bases: Vec<u64>,
    /// Global object heap (word-addressed), mirroring the C runtime's
    /// `__dreamcomp_heap[]`.  Word 0 is the heap-top cursor (in words),
    /// initialised to 1 so the first object's slot 0 is at byte offset 8.
    /// An objref is a NaN-box tag-3 value whose payload is the **byte offset**
    /// of slot 0; `Read`/`Write` index `heap[(byte_off >> 3) + slot]`.
    /// See docs/object-model.md (MiniBC heap-region design).
    pub heap: Vec<u64>,
}

impl MiniInterp {
    /// Write a 64-bit word into the R4 run at register base `base`
    /// (embedder ABI; jsaw uses it for the call window).
    pub fn set_r4(&mut self, base: usize, v: u64) {
        self.s4(base, v);
    }

    /// Read the 64-bit word in the R4 run at register base `base`.
    pub fn get_r4(&self, base: usize) -> u64 {
        self.g4(base)
    }

    /// Create an interpreter with `store_size` **physical 16-bit registers**,
    /// all zero-initialised. A 64-bit (R4) value needs 4 registers, so the
    /// largest usable R4 base is `store_size - 4`.
    pub fn new(store_size: usize) -> Self {
        Self {
            store: vec![0u16; store_size],
            hi_table: Vec::new(),
            spill_frame: [0u64; 64],
            call_stack: Vec::new(),
            current_ext_pc: 0,
            trace: false,
            hw_callbacks: Vec::new(),
            host_ops: Vec::new(),
            virtual_memory: Vec::new(),
            array_bases: Vec::new(),
            // Heap-top cursor at word 0, initialised to 1 (first object at byte
            // offset 8). Grows on demand in the HeapAlloc ext-op dispatch.
            heap: vec![1u64],
        }
    }

    /// Unbox a NaN-boxed objref (tag 3) to its heap **byte offset** payload.
    /// Mirrors the C runtime's `mn_unbox_objref` and the `UnboxPtr` opcode
    /// (low 48 bits of the slot).
    #[inline]
    fn unbox_objref(v: u64) -> u64 {
        v & 0x0000_FFFF_FFFF_FFFF
    }

    /// Box a heap byte offset into a NaN-boxed objref (tag 3). Mirrors the C
    /// runtime's `mn_box_objref` and the `BoxPtr(_, 3, _)` opcode.
    #[inline]
    fn box_objref(byte_off: u64) -> u64 {
        NAN_MASK | (3u64 << 48) | (byte_off & 0x0000_FFFF_FFFF_FFFF)
    }

    /// Register a static array: appends `data` to `virtual_memory` and records
    /// the base address. Call once per array, in `FastArrayId` order, before `run`.
    pub fn register_array(&mut self, data: &[u8]) -> u64 {
        let base = self.virtual_memory.len() as u64;
        self.array_bases.push(base);
        self.virtual_memory.extend_from_slice(data);
        base
    }

    /// Enable per-instruction trace output to `stderr`.
    ///
    /// Each opcode, its pc, and any control-flow outcome is printed before
    /// execution.  Useful for diagnosing wrong-block or wrong-halt behaviour.
    pub fn with_trace(mut self) -> Self {
        self.trace = true;
        self
    }

    /// Enable or disable tracing on an already-constructed interpreter.
    pub fn set_trace(&mut self, on: bool) {
        self.trace = on;
    }

    // ── width-typed gather/scatter ────────────────────────────────────────────
    /// Gather the 16-bit (R1) register at `b`.
    #[inline]
    fn g1(&self, b: usize) -> u16 {
        self.store[b]
    }
    /// Gather the 32-bit (R2) run at `b` (little-endian).
    #[inline]
    fn g2(&self, b: usize) -> u32 {
        (self.store[b] as u32) | ((self.store[b + 1] as u32) << 16)
    }
    /// Gather the 64-bit (R4) run at `b` (little-endian).
    #[inline]
    fn g4(&self, b: usize) -> u64 {
        (self.store[b] as u64)
            | ((self.store[b + 1] as u64) << 16)
            | ((self.store[b + 2] as u64) << 32)
            | ((self.store[b + 3] as u64) << 48)
    }
    /// Scatter a 16-bit value into the R1 register at `b`.
    #[inline]
    fn s1(&mut self, b: usize, v: u16) {
        self.store[b] = v;
    }
    /// Scatter a 32-bit value into the R2 run at `b`.
    #[inline]
    fn s2(&mut self, b: usize, v: u32) {
        self.store[b] = v as u16;
        self.store[b + 1] = (v >> 16) as u16;
    }
    /// Scatter a 64-bit value into the R4 run at `b`.
    #[inline]
    fn s4(&mut self, b: usize, v: u64) {
        self.store[b] = v as u16;
        self.store[b + 1] = (v >> 16) as u16;
        self.store[b + 2] = (v >> 32) as u16;
        self.store[b + 3] = (v >> 48) as u16;
    }

    /// Form-dispatched gather: read the `form`-sized run at `b` into the low
    /// bits of a u64 (high bits zero).
    #[inline]
    fn gf(&self, b: usize, form: RegForm) -> u64 {
        match form {
            RegForm::R1 => self.g1(b) as u64,
            RegForm::R2 => self.g2(b) as u64,
            RegForm::R4 => self.g4(b),
        }
    }
    /// Form-dispatched scatter: write the low `form`-width bits of `v` into the
    /// `form`-sized run at `b` (registers beyond the form are untouched).
    #[inline]
    fn sf(&mut self, b: usize, form: RegForm, v: u64) {
        match form {
            RegForm::R1 => self.s1(b, v as u16),
            RegForm::R2 => self.s2(b, v as u32),
            RegForm::R4 => self.s4(b, v),
        }
    }

    /// Read the R4 run at base `i` as IEEE-754 f64.
    pub fn f64(&self, i: usize) -> f64 {
        f64::from_bits(self.g4(i))
    }

    /// Write the R4 run at base `i` from IEEE-754 f64.
    pub fn set_f64(&mut self, i: usize, v: f64) {
        self.s4(i, v.to_bits());
    }

    /// Read the R4 run at base `i` as raw u64.
    pub fn u64(&self, i: usize) -> u64 {
        self.g4(i)
    }

    /// Write the R4 run at base `i` as raw u64.
    pub fn set_u64(&mut self, i: usize, v: u64) {
        self.s4(i, v);
    }

    /// Gather the `form`-sized run at physical base `base` into the low bits of
    /// a u64 (high bits zero). Public accessor for harnesses and tests.
    pub fn gather(&self, base: usize, form: RegForm) -> u64 {
        self.gf(base, form)
    }

    /// Scatter the low `form`-width bits of `v` into the `form`-sized run at
    /// `base`. Public accessor for harnesses and tests.
    pub fn scatter(&mut self, base: usize, form: RegForm, v: u64) {
        self.sf(base, form, v);
    }

    /// Execute from `entry` until halt.
    ///
    /// Halt is signalled by `0xFF` followed by any byte that is **not** a
    /// recognised [`StdExtOp`] tag, or by `0xFF` at end of stream.
    ///
    /// [`StdExtOp`] tags (chosen from the MiniBC reserved opcode range so
    /// they never collide with real MiniBC opcodes):
    ///
    /// | Tag | Meaning |
    /// |-----|---------|
    /// | `0x80` | `Jump` — unconditional, 4-byte LE target follows |
    /// | `0x81` | `Cond` — conditional, reg byte then 4-byte LE target follow |
    /// | other | Halt — byte is NOT consumed; it is the first byte of the next block |
    ///
    /// Enable instruction-level tracing with [`MiniInterp::with_trace`] before
    /// calling `run` to print every opcode, pc, and branch decision to `stderr`.
    pub fn run(&mut self, code: &[u8], entry: usize) -> Result<(), InterpError> {
        if self.trace {
            log::trace!("MiniInterp::run  entry={entry}  code_len={}", code.len());
            log::trace!("  bytes: {:02X?}", code);
        }
        let mut pc = entry;
        loop {
            let opcode = code[pc];
            pc += 1;

            if self.trace {
                log::trace!("  pc={:4}  opcode=0x{opcode:02X}", pc - 1);
            }

            if opcode == 0xFF {
                // ── segment exit ──────────────────────────────────────────────
                if pc >= code.len() {
                    // A non-empty call stack means we're returning from a
                    // non-tail `Call` (see `StdExtOp::Call`'s `0x84` handler
                    // below): resume at the saved return address instead of
                    // actually halting. Only a genuine top-level return (or
                    // the entry function itself returning) sees an empty
                    // stack here.
                    if let Some(return_pc) = self.call_stack.pop() {
                        pc = return_pc as usize;
                        if self.trace {
                            log::trace!("  → Return (resuming caller at pc={pc})");
                        }
                        continue;
                    }
                    if self.trace {
                        log::trace!("  → Exit (end-of-stream halt)");
                    }
                    return Ok(());
                }
                let tag = code[pc];
                if self.trace {
                    log::trace!("  tag=0x{tag:02X}");
                }
                match tag {
                    // 0x80 = StdExtOp::Jump
                    0x80 => {
                        pc += 1;
                        let target = code
                            .get(pc..pc + 4)
                            .and_then(|s| s.try_into().ok())
                            .map(u32::from_le_bytes)
                            .ok_or(InterpError::MalformedBytecode {
                                pc,
                                details: "Jump: expected 4-byte LE target",
                            })? as usize;
                        pc = target;
                        if self.trace {
                            log::trace!("  → Jump → pc={target}");
                        }
                    }
                    // 0x81 = StdExtOp::Cond
                    0x81 => {
                        pc += 1;
                        let reg = code[pc] as usize;
                        pc += 1;
                        let target = code
                            .get(pc..pc + 4)
                            .and_then(|s| s.try_into().ok())
                            .map(u32::from_le_bytes)
                            .ok_or(InterpError::MalformedBytecode {
                                pc,
                                details: "Cond: expected 4-byte LE target",
                            })? as usize;
                        pc += 4;
                        // Control-flow operands are canonical R4 (boundary invariant).
                        let taken = nanbox::is_truthy(self.g4(reg));
                        if self.trace {
                            log::trace!(
                                "  → Cond reg={reg} val=0x{:016X} {} → pc={}",
                                self.g4(reg),
                                if taken { "TAKEN" } else { "NOT TAKEN" },
                                if taken { target } else { pc },
                            );
                        }
                        if taken {
                            pc = target;
                        }
                        // else fall through: pc already points past ext-op bytes
                    }
                    // 0x82 = StdExtOp::Table
                    0x82 => {
                        pc += 1; // skip tag
                        let index_reg = code[pc] as usize;
                        pc += 1;
                        let n_arms = code[pc] as usize;
                        pc += 1;
                        // `index_reg` holds a plain JS number (R4 f64 slot,
                        // e.g. a switch discriminant) — reinterpret as f64
                        // and apply ToUint32 (mirrors `Lt`/`Gt`/etc.'s own
                        // `f64::from_bits(self.g4(..))` pattern just above).
                        // A raw `as u32` truncation of the *bit pattern*
                        // instead would be wrong for any non-zero value
                        // (e.g. `1.0`'s bits are `0x3FF0...0`, whose low 32
                        // bits are `0`, not `1`).
                        let index_val = f64::from_bits(self.g4(index_reg)) as u32;
                        // `pc` is also this loop's own read cursor (walking
                        // every arm's key/offset pair, regardless of which
                        // one — if any — matches) — a match must NOT
                        // overwrite `pc` mid-loop, or the remaining
                        // iterations read arm entries starting from the
                        // *target* address instead of the next table
                        // entry, corrupting the cursor and leaving `pc`
                        // pointing at garbage once the loop ends. Record
                        // the match in a separate variable and only apply
                        // it to `pc` after every entry has been walked.
                        let mut matched_target: Option<usize> = None;
                        for _ in 0..n_arms {
                            let key =
                                u32::from_le_bytes(code[pc..pc + 4].try_into().map_err(|_| {
                                    InterpError::MalformedBytecode {
                                        pc,
                                        details: "Table: expected 4-byte key",
                                    }
                                })?);
                            pc += 4;
                            let target =
                                u32::from_le_bytes(code[pc..pc + 4].try_into().map_err(|_| {
                                    InterpError::MalformedBytecode {
                                        pc,
                                        details: "Table: expected 4-byte arm offset",
                                    }
                                })?) as usize;
                            pc += 4;
                            if matched_target.is_none() && index_val == key {
                                matched_target = Some(target);
                            }
                        }
                        let default_target =
                            u32::from_le_bytes(code[pc..pc + 4].try_into().map_err(|_| {
                                InterpError::MalformedBytecode {
                                    pc,
                                    details: "Table: expected 4-byte default offset",
                                }
                            })?) as usize;
                        pc += 4;
                        pc = matched_target.unwrap_or(default_target);
                        if self.trace {
                            log::trace!(
                                "  → Table reg={index_reg} val=0x{index_val:08X} → pc={pc}",
                            );
                        }
                    }
                    // 0x83 = StdExtOp::TailCall
                    0x83 => {
                        pc += 1; // skip tag
                        let func_reg = code[pc] as usize;
                        pc += 1;
                        // store[func_reg] holds the callee entry offset as a double (R4).
                        let offset_f64 = f64::from_bits(self.g4(func_reg));
                        pc = offset_f64 as usize;
                        if self.trace {
                            log::trace!("  → TailCall func_reg={func_reg} → pc={pc}");
                        }
                    }
                    // 0x84 = StdExtOp::Call (non-tail): push the return
                    // address (pc right after this ext-op's own bytes — the
                    // start of the compiled continuation segment) before
                    // jumping, so the callee's eventual Halt resumes here
                    // instead of stopping (see the two `call_stack.pop()`
                    // sites below).
                    0x84 => {
                        pc += 1; // skip tag
                        let func_reg = code[pc] as usize;
                        pc += 1;
                        let return_pc = pc as u64;
                        let offset_f64 = f64::from_bits(self.g4(func_reg));
                        pc = offset_f64 as usize;
                        self.call_stack.push(return_pc);
                        if self.trace {
                            log::trace!(
                                "  → Call func_reg={func_reg} → pc={pc}  (return_pc={return_pc})"
                            );
                        }
                    }
                    // 0x85 = StdExtOp::Throw (Phase 1: exceptions) — an
                    // exception genuinely uncaught anywhere in the (finite,
                    // fully-inlined) activation chain. Unlike every other
                    // ext-op, this ends `run()` with `Err`, not `Ok(())`.
                    0x85 => {
                        pc += 1; // skip tag
                        let val_reg = code[pc] as usize;
                        pc += 1;
                        let value = self.g4(val_reg);
                        if self.trace {
                            log::trace!("  → Throw val_reg={val_reg} value={value:#018x}");
                        }
                        return Err(InterpError::Uncaught { value });
                    }
                    // 0x90 = hardware callback (HwExtOp)
                    0x90 => {
                        pc += 1;
                        let table_idx = code[pc] as u8;
                        pc += 1;
                        let has_out = code[pc] != 0;
                        pc += 1;
                        let n_args = code[pc] as usize;
                        pc += 1;
                        let mut arg_regs = Vec::with_capacity(n_args);
                        for _ in 0..n_args {
                            arg_regs.push(code[pc] as usize);
                            pc += 1;
                        }
                        let out_reg = code[pc] as usize;
                        pc += 1;
                        let args: Vec<u64> = arg_regs.iter().map(|&r| self.g4(r)).collect();
                        let result = self
                            .hw_callbacks
                            .get(table_idx as usize)
                            .map(|cb| cb(&args))
                            .unwrap_or(0);
                        if has_out {
                            self.s4(out_reg, result);
                        }
                        self.current_ext_pc = 0;
                        if self.trace {
                            log::trace!(
                                "  → HwCall idx={table_idx:#04x} has_out={has_out} args={n_args} result={result}",
                            );
                        }
                    }
                    // 0x9B = stateful host op (jsaw runtime surface)
                    0x9B => {
                        self.current_ext_pc = pc;
                        pc += 1;
                        let table_idx = code[pc] as usize;
                        pc += 1;
                        let has_out = code[pc] != 0;
                        pc += 1;
                        let n_args = code[pc] as usize;
                        pc += 1;
                        let mut arg_regs = Vec::with_capacity(n_args);
                        for _ in 0..n_args {
                            arg_regs.push(code[pc] as usize);
                            pc += 1;
                        }
                        let out_reg = code[pc] as usize;
                        pc += 1;
                        let args: Vec<u64> = arg_regs.iter().map(|&r| self.g4(r)).collect();
                        let result = if table_idx < self.host_ops.len() {
                            // Take the table out so handlers can borrow the
                            // interpreter mutably (no reentrancy: a handler
                            // must not run bytecode).
                            let mut ops = core::mem::take(&mut self.host_ops);
                            let r = ops[table_idx](self, &args);
                            self.host_ops = core::mem::take(&mut ops);
                            r
                        } else {
                            0
                        };
                        if has_out {
                            self.s4(out_reg, result);
                        }
                        if self.trace {
                            log::trace!(
                                "  → HostOp idx={table_idx:#04x} has_out={has_out} args={n_args} result={result}"
                            );
                        }
                    }
                    // 0x91 = ArrayBase
                    0x91 => {
                        pc += 1;
                        let array_idx = u32::from_le_bytes([
                            code[pc],
                            code[pc + 1],
                            code[pc + 2],
                            code[pc + 3],
                        ]);
                        pc += 4;
                        let out_reg = code[pc] as usize;
                        pc += 1;
                        let base = self
                            .array_bases
                            .get(array_idx as usize)
                            .copied()
                            .unwrap_or(0);
                        self.s4(out_reg, base);
                    }
                    // 0x92 = ArrayRead
                    0x92 => {
                        pc += 1;
                        let array_idx = u32::from_le_bytes([
                            code[pc],
                            code[pc + 1],
                            code[pc + 2],
                            code[pc + 3],
                        ]);
                        pc += 4;
                        let element_size = code[pc] as usize;
                        pc += 1;
                        let index_reg = code[pc] as usize;
                        pc += 1;
                        let out_reg = code[pc] as usize;
                        pc += 1;
                        let index = self.g4(index_reg) as usize;
                        let base = self
                            .array_bases
                            .get(array_idx as usize)
                            .copied()
                            .unwrap_or(0) as usize;
                        let offset = base + index * element_size;
                        let val = match element_size {
                            1 => self.virtual_memory.get(offset).copied().unwrap_or(0) as u64,
                            2 => {
                                let b: [u8; 2] = self
                                    .virtual_memory
                                    .get(offset..offset + 2)
                                    .and_then(|s| s.try_into().ok())
                                    .unwrap_or([0, 0]);
                                u16::from_le_bytes(b) as u64
                            }
                            4 => {
                                let b: [u8; 4] = self
                                    .virtual_memory
                                    .get(offset..offset + 4)
                                    .and_then(|s| s.try_into().ok())
                                    .unwrap_or([0, 0, 0, 0]);
                                u32::from_le_bytes(b) as u64
                            }
                            _ => {
                                let b: [u8; 8] = self
                                    .virtual_memory
                                    .get(offset..offset + 8)
                                    .and_then(|s| s.try_into().ok())
                                    .unwrap_or([0; 8]);
                                u64::from_le_bytes(b)
                            }
                        };
                        // See the 0x99 `ArrayReadAt` arm's own comment (task
                        // #79): store the read integer's *f64 representation*,
                        // not its raw bit pattern.
                        self.s4(out_reg, (val as f64).to_bits());
                    }
                    // 0x93 = ArrayWrite
                    0x93 => {
                        pc += 1;
                        let array_idx = u32::from_le_bytes([
                            code[pc],
                            code[pc + 1],
                            code[pc + 2],
                            code[pc + 3],
                        ]);
                        pc += 4;
                        let element_size = code[pc] as usize;
                        pc += 1;
                        let index_reg = code[pc] as usize;
                        pc += 1;
                        let val_reg = code[pc] as usize;
                        pc += 1;
                        let index = self.g4(index_reg) as usize;
                        let value = self.g4(val_reg);
                        let base = self
                            .array_bases
                            .get(array_idx as usize)
                            .copied()
                            .unwrap_or(0) as usize;
                        let offset = base + index * element_size;
                        match element_size {
                            1 => {
                                if let Some(b) = self.virtual_memory.get_mut(offset) {
                                    *b = value as u8;
                                }
                            }
                            2 => {
                                let bytes = (value as u16).to_le_bytes();
                                if offset + 2 <= self.virtual_memory.len() {
                                    self.virtual_memory[offset..offset + 2].copy_from_slice(&bytes);
                                }
                            }
                            4 => {
                                let bytes = (value as u32).to_le_bytes();
                                if offset + 4 <= self.virtual_memory.len() {
                                    self.virtual_memory[offset..offset + 4].copy_from_slice(&bytes);
                                }
                            }
                            _ => {
                                let bytes = value.to_le_bytes();
                                if offset + 8 <= self.virtual_memory.len() {
                                    self.virtual_memory[offset..offset + 8].copy_from_slice(&bytes);
                                }
                            }
                        }
                    }
                    // 0x94 = HeapAlloc: bump-allocate n_slots words in `heap`,
                    // return a NaN-boxed objref (tag 3, byte offset of slot 0).
                    0x94 => {
                        pc += 1;
                        let n_slots = u32::from_le_bytes([
                            code[pc],
                            code[pc + 1],
                            code[pc + 2],
                            code[pc + 3],
                        ]) as u64;
                        pc += 4;
                        let out_reg = code[pc] as usize;
                        pc += 1;
                        // Heap-top cursor (in words) lives at heap word 0.
                        let top = self.heap[0];
                        let byte_off = top << 3;
                        self.heap[0] = top + n_slots;
                        // Grow the backing store and zero the new object's slots
                        // (slot 0 / header is zeroed; Writes fill header+fields).
                        let needed = (top + n_slots) as usize;
                        if self.heap.len() < needed {
                            self.heap.resize(needed, 0);
                        }
                        for w in 0..n_slots as usize {
                            self.heap[top as usize + w] = 0;
                        }
                        self.s4(out_reg, Self::box_objref(byte_off));
                    }
                    // 0x95 = HeapRead: read slot of a heap object via its objref.
                    0x95 => {
                        pc += 1;
                        let ptr_reg = code[pc] as usize;
                        pc += 1;
                        let slot = u32::from_le_bytes([
                            code[pc],
                            code[pc + 1],
                            code[pc + 2],
                            code[pc + 3],
                        ]) as u64;
                        pc += 4;
                        let out_reg = code[pc] as usize;
                        pc += 1;
                        let byte_off = Self::unbox_objref(self.g4(ptr_reg));
                        let word_idx = (byte_off >> 3) + slot;
                        let val = self.heap.get(word_idx as usize).copied().unwrap_or(0);
                        self.s4(out_reg, val);
                    }
                    // 0x96 = HeapWrite: write slot of a heap object via its objref.
                    0x96 => {
                        pc += 1;
                        let ptr_reg = code[pc] as usize;
                        pc += 1;
                        let slot = u32::from_le_bytes([
                            code[pc],
                            code[pc + 1],
                            code[pc + 2],
                            code[pc + 3],
                        ]) as u64;
                        pc += 4;
                        let val_reg = code[pc] as usize;
                        pc += 1;
                        let byte_off = Self::unbox_objref(self.g4(ptr_reg));
                        let word_idx = ((byte_off >> 3) + slot) as usize;
                        let value = self.g4(val_reg);
                        if self.heap.len() <= word_idx {
                            self.heap.resize(word_idx + 1, 0);
                        }
                        self.heap[word_idx] = value;
                    }
                    // 0x97 = HeapReadIndexed: like HeapRead, but the slot is a
                    // runtime value (index_reg), not a compile-time immediate.
                    0x97 => {
                        pc += 1;
                        let ptr_reg = code[pc] as usize;
                        pc += 1;
                        let index_reg = code[pc] as usize;
                        pc += 1;
                        let out_reg = code[pc] as usize;
                        pc += 1;
                        let byte_off = Self::unbox_objref(self.g4(ptr_reg));
                        let index = self.g4(index_reg);
                        let word_idx = (byte_off >> 3) + index;
                        let val = self.heap.get(word_idx as usize).copied().unwrap_or(0);
                        self.s4(out_reg, val);
                    }
                    // 0x98 = HeapWriteIndexed: like HeapWrite, but the slot is
                    // a runtime value (index_reg), not a compile-time immediate.
                    0x98 => {
                        pc += 1;
                        let ptr_reg = code[pc] as usize;
                        pc += 1;
                        let index_reg = code[pc] as usize;
                        pc += 1;
                        let val_reg = code[pc] as usize;
                        pc += 1;
                        let byte_off = Self::unbox_objref(self.g4(ptr_reg));
                        let index = self.g4(index_reg);
                        let word_idx = ((byte_off >> 3) + index) as usize;
                        let value = self.g4(val_reg);
                        if self.heap.len() <= word_idx {
                            self.heap.resize(word_idx + 1, 0);
                        }
                        self.heap[word_idx] = value;
                    }
                    // 0x99 = ArrayReadAt: like ArrayRead, but the base address
                    // is a runtime value (base_reg) instead of a compile-time
                    // array_idx table lookup — see `ArrayReadAtExtOp`'s own
                    // doc comment (task #79).
                    0x99 => {
                        pc += 1;
                        let base_reg = code[pc] as usize;
                        pc += 1;
                        let element_size = code[pc] as usize;
                        pc += 1;
                        let index_reg = code[pc] as usize;
                        pc += 1;
                        let out_reg = code[pc] as usize;
                        pc += 1;
                        let base = self.g4(base_reg) as usize;
                        let index = self.g4(index_reg) as usize;
                        let offset = base + index * element_size;
                        let val = match element_size {
                            1 => self.virtual_memory.get(offset).copied().unwrap_or(0) as u64,
                            2 => {
                                let b: [u8; 2] = self
                                    .virtual_memory
                                    .get(offset..offset + 2)
                                    .and_then(|s| s.try_into().ok())
                                    .unwrap_or([0, 0]);
                                u16::from_le_bytes(b) as u64
                            }
                            4 => {
                                let b: [u8; 4] = self
                                    .virtual_memory
                                    .get(offset..offset + 4)
                                    .and_then(|s| s.try_into().ok())
                                    .unwrap_or([0, 0, 0, 0]);
                                u32::from_le_bytes(b) as u64
                            }
                            _ => {
                                let b: [u8; 8] = self
                                    .virtual_memory
                                    .get(offset..offset + 8)
                                    .and_then(|s| s.try_into().ok())
                                    .unwrap_or([0; 8]);
                                u64::from_le_bytes(b)
                            }
                        };
                        // `conv_get_array_index_at`'s own result flows onward
                        // as an ordinary `Value::Primitive` (ready to use
                        // directly as a JS number, no further unboxing) —
                        // store the read integer's *f64 representation*, not
                        // its raw bit pattern (the two only coincide for 0).
                        self.s4(out_reg, (val as f64).to_bits());
                    }
                    // 0x9A = ArrayWriteAt: runtime-base counterpart to
                    // ArrayWrite, mirroring 0x99 above.
                    0x9A => {
                        pc += 1;
                        let base_reg = code[pc] as usize;
                        pc += 1;
                        let element_size = code[pc] as usize;
                        pc += 1;
                        let index_reg = code[pc] as usize;
                        pc += 1;
                        let val_reg = code[pc] as usize;
                        pc += 1;
                        let base = self.g4(base_reg) as usize;
                        let index = self.g4(index_reg) as usize;
                        let value = self.g4(val_reg);
                        let offset = base + index * element_size;
                        match element_size {
                            1 => {
                                if let Some(b) = self.virtual_memory.get_mut(offset) {
                                    *b = value as u8;
                                }
                            }
                            2 => {
                                let bytes = (value as u16).to_le_bytes();
                                if offset + 2 <= self.virtual_memory.len() {
                                    self.virtual_memory[offset..offset + 2].copy_from_slice(&bytes);
                                }
                            }
                            4 => {
                                let bytes = (value as u32).to_le_bytes();
                                if offset + 4 <= self.virtual_memory.len() {
                                    self.virtual_memory[offset..offset + 4].copy_from_slice(&bytes);
                                }
                            }
                            _ => {
                                let bytes = value.to_le_bytes();
                                if offset + 8 <= self.virtual_memory.len() {
                                    self.virtual_memory[offset..offset + 8].copy_from_slice(&bytes);
                                }
                            }
                        }
                    }
                    // Any other byte after 0xFF = Halt (no ext-op).
                    // This byte is the start of the next compiled block's opcodes;
                    // we do NOT consume it — just stop (or resume the caller
                    // of a non-tail `Call`, per the same call-stack check as
                    // the end-of-stream halt above).
                    other => {
                        if let Some(return_pc) = self.call_stack.pop() {
                            pc = return_pc as usize;
                            if self.trace {
                                log::trace!(
                                    "  → Return (tag=0x{other:02X}, resuming caller at pc={pc})"
                                );
                            }
                            continue;
                        }
                        if self.trace {
                            log::trace!("  → Halt (tag=0x{other:02X} is not a StdExtOp tag)");
                        }
                        return Ok(());
                    }
                }
                continue;
            }

            let op = MiniBc::try_from(opcode)
                .map_err(|_| InterpError::UnknownOpcode { opcode, pc: pc - 1 })?;
            if self.trace {
                log::trace!("  → {op:?}");
            }
            self.exec(op, code, &mut pc)?;
        }
    }

    fn exec(&mut self, op: MiniBc, code: &[u8], pc: &mut usize) -> Result<(), InterpError> {
        match op {
            MiniBc::Exit => {}

            MiniBc::LoadConst => {
                // R1: raw 16-bit integer (0..255).
                let dst = code[*pc] as usize;
                *pc += 1;
                let val = code[*pc] as u16;
                *pc += 1;
                self.s1(dst, val);
            }
            MiniBc::LoadConst64 => {
                // R4: full 64-bit slot (f64 bits / raw i64 / NaN-box).
                let dst = code[*pc] as usize;
                *pc += 1;
                let bits = code
                    .get(*pc..*pc + 8)
                    .and_then(|s| s.try_into().ok())
                    .map(u64::from_le_bytes)
                    .ok_or(InterpError::MalformedBytecode {
                        pc: *pc,
                        details: "LoadConst64: expected 8 bytes",
                    })?;
                *pc += 8;
                self.s4(dst, bits);
            }
            MiniBc::Move => {
                let src = code[*pc] as usize;
                *pc += 1;
                let dst = code[*pc] as usize;
                *pc += 1;
                let form = decode_form(code, pc)?;
                self.sf(dst, form, self.gf(src, form));
            }

            // ── R1 raw 16-bit integer ops ─────────────────────────────────────
            MiniBc::Add => {
                let (a, b, d) = r3(code, pc);
                self.s1(d, self.g1(a).wrapping_add(self.g1(b)));
            }
            MiniBc::Subtract => {
                let (a, b, d) = r3(code, pc);
                self.s1(d, self.g1(a).wrapping_sub(self.g1(b)));
            }
            MiniBc::Multiply => {
                let (a, b, d) = r3(code, pc);
                self.s1(d, self.g1(a).wrapping_mul(self.g1(b)));
            }
            MiniBc::ShiftLeft => {
                let (a, b, d) = r3(code, pc);
                self.s1(d, self.g1(a).wrapping_shl((self.g1(b) & 15) as u32));
            }
            MiniBc::ShiftRight => {
                // Arithmetic (signed) right shift within 16 bits.
                let (a, b, d) = r3(code, pc);
                self.s1(d, ((self.g1(a) as i16) >> (self.g1(b) & 15)) as u16);
            }
            MiniBc::ShiftRightUnsigned => {
                let (a, b, d) = r3(code, pc);
                self.s1(d, self.g1(a) >> (self.g1(b) & 15));
            }
            MiniBc::BitwiseAnd => {
                let (a, b, d) = r3(code, pc);
                self.s1(d, self.g1(a) & self.g1(b));
            }
            MiniBc::BitwiseOr => {
                let (a, b, d) = r3(code, pc);
                self.s1(d, self.g1(a) | self.g1(b));
            }
            MiniBc::BitwiseXor => {
                let (a, b, d) = r3(code, pc);
                self.s1(d, self.g1(a) ^ self.g1(b));
            }
            MiniBc::BitwiseNot => {
                let s = code[*pc] as usize;
                *pc += 1;
                let d = code[*pc] as usize;
                *pc += 1;
                self.s1(d, !self.g1(s));
            }
            MiniBc::Increment => {
                let d = code[*pc] as usize;
                *pc += 1;
                self.s1(d, self.g1(d).wrapping_add(1));
            }

            MiniBc::FAdd => {
                let (a, b, d) = r3(code, pc);
                self.s4(
                    d,
                    canon(f64::from_bits(self.g4(a)) + f64::from_bits(self.g4(b))).to_bits(),
                );
            }
            MiniBc::FSubtract => {
                let (a, b, d) = r3(code, pc);
                self.s4(
                    d,
                    canon(f64::from_bits(self.g4(a)) - f64::from_bits(self.g4(b))).to_bits(),
                );
            }
            MiniBc::FMultiply => {
                let (a, b, d) = r3(code, pc);
                self.s4(
                    d,
                    canon(f64::from_bits(self.g4(a)) * f64::from_bits(self.g4(b))).to_bits(),
                );
            }
            MiniBc::FDivide => {
                let (a, b, d) = r3(code, pc);
                self.s4(
                    d,
                    canon(f64::from_bits(self.g4(a)) / f64::from_bits(self.g4(b))).to_bits(),
                );
            }
            MiniBc::FModulo => {
                let (a, b, d) = r3(code, pc);
                self.s4(
                    d,
                    canon(f64::from_bits(self.g4(a)) % f64::from_bits(self.g4(b))).to_bits(),
                );
            }
            MiniBc::FFloor => {
                let a = code[*pc] as usize;
                *pc += 1;
                let d = code[*pc] as usize;
                *pc += 1;
                self.s4(d, canon(f64::from_bits(self.g4(a)).floor()).to_bits());
            }
            MiniBc::FTrunc => {
                let a = code[*pc] as usize;
                *pc += 1;
                let d = code[*pc] as usize;
                *pc += 1;
                self.s4(d, canon(f64::from_bits(self.g4(a)).trunc()).to_bits());
            }
            MiniBc::FMin => {
                let (a, b, d) = r3(code, pc);
                self.s4(
                    d,
                    canon(f64::from_bits(self.g4(a)).min(f64::from_bits(self.g4(b)))).to_bits(),
                );
            }

            // ── Comparison ops (produce a NaN-boxed JS boolean) ────────────────
            //
            // `Eq`/`Neq` compare the raw 64-bit slot bits directly (mirrors the
            // CPS-C backend's `{a} == {b}`); `Lt`/`Lte`/`Gt`/`Gte` compare as
            // `f64` (mirrors `mn_slot_to_f64(...)` there) since bitwise ordering
            // of two doubles does not match numeric ordering.
            MiniBc::Eq => {
                let (a, b, d) = r3(code, pc);
                self.s4(
                    d,
                    if self.g4(a) == self.g4(b) {
                        nanbox::NANBOX_TRUE
                    } else {
                        nanbox::NANBOX_FALSE
                    },
                );
            }
            MiniBc::Neq => {
                let (a, b, d) = r3(code, pc);
                self.s4(
                    d,
                    if self.g4(a) != self.g4(b) {
                        nanbox::NANBOX_TRUE
                    } else {
                        nanbox::NANBOX_FALSE
                    },
                );
            }
            MiniBc::Lt => {
                let (a, b, d) = r3(code, pc);
                self.s4(
                    d,
                    if f64::from_bits(self.g4(a)) < f64::from_bits(self.g4(b)) {
                        nanbox::NANBOX_TRUE
                    } else {
                        nanbox::NANBOX_FALSE
                    },
                );
            }
            MiniBc::Lte => {
                let (a, b, d) = r3(code, pc);
                self.s4(
                    d,
                    if f64::from_bits(self.g4(a)) <= f64::from_bits(self.g4(b)) {
                        nanbox::NANBOX_TRUE
                    } else {
                        nanbox::NANBOX_FALSE
                    },
                );
            }
            MiniBc::Gt => {
                let (a, b, d) = r3(code, pc);
                self.s4(
                    d,
                    if f64::from_bits(self.g4(a)) > f64::from_bits(self.g4(b)) {
                        nanbox::NANBOX_TRUE
                    } else {
                        nanbox::NANBOX_FALSE
                    },
                );
            }
            MiniBc::Gte => {
                let (a, b, d) = r3(code, pc);
                self.s4(
                    d,
                    if f64::from_bits(self.g4(a)) >= f64::from_bits(self.g4(b)) {
                        nanbox::NANBOX_TRUE
                    } else {
                        nanbox::NANBOX_FALSE
                    },
                );
            }

            // ── R2 raw 32-bit integer ops (operands are already raw 32-bit) ────
            MiniBc::BitwiseOr32 => {
                let (a, b, d) = r3(code, pc);
                self.s2(d, self.g2(a) | self.g2(b));
            }
            MiniBc::BitwiseAnd32 => {
                let (a, b, d) = r3(code, pc);
                self.s2(d, self.g2(a) & self.g2(b));
            }
            MiniBc::BitwiseXor32 => {
                let (a, b, d) = r3(code, pc);
                self.s2(d, self.g2(a) ^ self.g2(b));
            }
            MiniBc::BitwiseNot32 => {
                let s = code[*pc] as usize;
                *pc += 1;
                let d = code[*pc] as usize;
                *pc += 1;
                self.s2(d, !self.g2(s));
            }
            MiniBc::ShiftLeft32 => {
                let (a, b, d) = r3(code, pc);
                self.s2(d, self.g2(a).wrapping_shl(self.g2(b) & 31));
            }
            MiniBc::ShiftRight32 => {
                // Arithmetic (signed) right shift.
                let (a, b, d) = r3(code, pc);
                self.s2(d, ((self.g2(a) as i32) >> (self.g2(b) & 31)) as u32);
            }
            MiniBc::ShiftRightUnsigned32 => {
                let (a, b, d) = r3(code, pc);
                self.s2(d, self.g2(a) >> (self.g2(b) & 31));
            }
            MiniBc::Add32 => {
                let (a, b, d) = r3(code, pc);
                self.s2(d, self.g2(a).wrapping_add(self.g2(b)));
            }
            MiniBc::Subtract32 => {
                let (a, b, d) = r3(code, pc);
                self.s2(d, self.g2(a).wrapping_sub(self.g2(b)));
            }
            MiniBc::Multiply32 => {
                let (a, b, d) = r3(code, pc);
                self.s2(d, self.g2(a).wrapping_mul(self.g2(b)));
            }
            MiniBc::Eq32 => {
                let (a, b, d) = r3(code, pc);
                self.s2(d, (self.g2(a) == self.g2(b)) as u32);
            }

            // ── R4 raw 64-bit integer ops ─────────────────────────────────────
            MiniBc::Add64 => {
                let (a, b, d) = r3(code, pc);
                self.s4(
                    d,
                    (self.g4(a) as i64).wrapping_add(self.g4(b) as i64) as u64,
                );
            }
            MiniBc::Subtract64 => {
                let (a, b, d) = r3(code, pc);
                self.s4(
                    d,
                    (self.g4(a) as i64).wrapping_sub(self.g4(b) as i64) as u64,
                );
            }
            MiniBc::Multiply64 => {
                let (a, b, d) = r3(code, pc);
                self.s4(
                    d,
                    (self.g4(a) as i64).wrapping_mul(self.g4(b) as i64) as u64,
                );
            }
            MiniBc::BitwiseAnd64 => {
                let (a, b, d) = r3(code, pc);
                self.s4(d, self.g4(a) & self.g4(b));
            }
            MiniBc::BitwiseOr64 => {
                let (a, b, d) = r3(code, pc);
                self.s4(d, self.g4(a) | self.g4(b));
            }
            MiniBc::BitwiseXor64 => {
                let (a, b, d) = r3(code, pc);
                self.s4(d, self.g4(a) ^ self.g4(b));
            }
            MiniBc::BitwiseNot64 => {
                let s = code[*pc] as usize;
                *pc += 1;
                let d = code[*pc] as usize;
                *pc += 1;
                self.s4(d, !self.g4(s));
            }
            MiniBc::ShiftLeft64 => {
                let (a, b, d) = r3(code, pc);
                self.s4(
                    d,
                    (self.g4(a) as i64).wrapping_shl((self.g4(b) & 63) as u32) as u64,
                );
            }
            MiniBc::ShiftRight64 => {
                let (a, b, d) = r3(code, pc);
                self.s4(
                    d,
                    (self.g4(a) as i64).wrapping_shr((self.g4(b) & 63) as u32) as u64,
                );
            }
            MiniBc::ShiftRightUnsigned64 => {
                let (a, b, d) = r3(code, pc);
                self.s4(d, self.g4(a) >> (self.g4(b) & 63));
            }
            MiniBc::F64ToI64 => {
                let s = code[*pc] as usize;
                *pc += 1;
                let d = code[*pc] as usize;
                *pc += 1;
                self.s4(d, f64::from_bits(self.g4(s)) as i64 as u64);
            }
            MiniBc::I64ToF64 => {
                let s = code[*pc] as usize;
                *pc += 1;
                let d = code[*pc] as usize;
                *pc += 1;
                self.s4(d, (self.g4(s) as i64 as f64).to_bits());
            }

            // ── Width-bridge conversion ───────────────────────────────────────
            MiniBc::Convert => {
                let s = code[*pc] as usize;
                *pc += 1;
                let d = code[*pc] as usize;
                *pc += 1;
                let kind =
                    ConvKind::try_from(code[*pc]).map_err(|_| InterpError::MalformedBytecode {
                        pc: *pc,
                        details: "Convert: invalid ConvKind byte",
                    })?;
                *pc += 1;
                let mut v = self.gf(s, kind.src_form());
                if kind.is_signed() {
                    // Sign-extend from the source width to 64 bits.
                    let shift = 64 - kind.src_form().width_bits();
                    v = (((v << shift) as i64) >> shift) as u64;
                }
                // Scatter writes only dst_form regs, so narrowing drops the rest.
                self.sf(d, kind.dst_form(), v);
            }

            MiniBc::BoxPtr => {
                let s = code[*pc] as usize;
                *pc += 1;
                let tag = code[*pc] as u64;
                *pc += 1;
                let d = code[*pc] as usize;
                *pc += 1;
                self.s4(d, NAN_MASK | (tag << 48) | tou32(self.g4(s)) as u64);
            }
            MiniBc::UnboxPtr => {
                let s = code[*pc] as usize;
                *pc += 1;
                let d = code[*pc] as usize;
                *pc += 1;
                self.s4(d, ((self.g4(s) & 0x0000_FFFF_FFFF_FFFF) as f64).to_bits());
            }
            MiniBc::IsFloat => {
                let s = code[*pc] as usize;
                *pc += 1;
                let d = code[*pc] as usize;
                *pc += 1;
                self.s4(
                    d,
                    (if (self.g4(s) & NAN_MASK) != NAN_MASK {
                        1.0f64
                    } else {
                        0.0
                    })
                    .to_bits(),
                );
            }
            MiniBc::GetTag => {
                let s = code[*pc] as usize;
                *pc += 1;
                let d = code[*pc] as usize;
                *pc += 1;
                self.s4(d, (((self.g4(s) >> 48) & 0x7) as f64).to_bits());
            }

            // ── NaN-boxed i64 ops ─────────────────────────────────────────────
            //
            // BoxI64(src, dst): pack a raw i64 (as u64 bits) into a NaN-boxed slot.
            //   src holds the i64 as a raw u64 bit pattern.
            //   Appends (src >> 16) to hi_table → idx.
            //   dst = NAN_MASK | (TAG_I64<<48) | (idx<<16) | (src & 0xFFFF)
            MiniBc::BoxI64 => {
                let s = code[*pc] as usize;
                *pc += 1;
                let d = code[*pc] as usize;
                *pc += 1;
                let v = self.g4(s);
                let lo16 = v & 0xFFFF;
                let hi48 = v >> 16;
                let idx = self.hi_table.len() as u64;
                self.hi_table.push(hi48);
                self.s4(
                    d,
                    NAN_MASK | ((nanbox::TAG_I64 as u64) << 48) | (idx << 16) | lo16,
                );
            }

            // UnboxI64(src, dst): reconstruct a raw i64 from a NaN-boxed slot.
            //   lo16 = src & 0xFFFF; idx = (src >> 16) & 0xFFFF_FFFF
            //   dst = (hi_table[idx] << 16) | lo16
            MiniBc::UnboxI64 => {
                let s = code[*pc] as usize;
                *pc += 1;
                let d = code[*pc] as usize;
                *pc += 1;
                let boxed = self.g4(s);
                let lo16 = boxed & 0xFFFF;
                let idx = ((boxed >> 16) & 0xFFFF_FFFF) as usize;
                let hi48 = self.hi_table[idx];
                self.s4(d, (hi48 << 16) | lo16);
            }

            // SpillStore(src, slot, form): save the form-sized run at src to
            // spill_frame[slot].
            MiniBc::SpillStore => {
                let src = code[*pc] as usize;
                *pc += 1;
                let slot = code[*pc] as usize;
                *pc += 1;
                let form = decode_form(code, pc)?;
                self.spill_frame[slot] = self.gf(src, form);
            }

            // SpillLoad(slot, dst, form): restore spill_frame[slot] into the
            // form-sized run at dst.
            MiniBc::SpillLoad => {
                let slot = code[*pc] as usize;
                *pc += 1;
                let dst = code[*pc] as usize;
                *pc += 1;
                let form = decode_form(code, pc)?;
                self.sf(dst, form, self.spill_frame[slot]);
            }

            // Push(src, form): push the form-sized run at src onto the
            // runtime call stack.
            MiniBc::Push => {
                let src = code[*pc] as usize;
                *pc += 1;
                let form = decode_form(code, pc)?;
                self.call_stack.push(self.gf(src, form));
            }

            // Pop(dst, form): pop the runtime call stack into the
            // form-sized run at dst.
            MiniBc::Pop => {
                let dst = code[*pc] as usize;
                *pc += 1;
                let form = decode_form(code, pc)?;
                let v = self
                    .call_stack
                    .pop()
                    .ok_or(InterpError::MalformedBytecode {
                        pc: *pc,
                        details: "Pop: call stack underflow",
                    })?;
                self.sf(dst, form, v);
            }

            MiniBc::AluRaw => {
                let a = code[*pc] as usize;
                let b = code[*pc + 1] as usize;
                let dst = code[*pc + 2] as usize;
                let sub_byte = code[*pc + 3];
                *pc += 4;
                let sub = AluRawOp::from_byte(sub_byte).ok_or(InterpError::MalformedBytecode {
                    pc: *pc - 1,
                    details: "AluRaw: unassigned sub-op tag",
                })?;
                let result = eval_alu_raw(sub, self.g4(a), self.g4(b))
                    .map_err(|details| InterpError::Trapped { pc: *pc, details })?;
                self.s4(dst, result);
            }
            MiniBc::AluUn => {
                let src = code[*pc] as usize;
                let dst = code[*pc + 1] as usize;
                let sub_byte = code[*pc + 2];
                *pc += 3;
                let sub = AluUnOp::from_byte(sub_byte).ok_or(InterpError::MalformedBytecode {
                    pc: *pc - 1,
                    details: "AluUn: unassigned sub-op tag",
                })?;
                let result = eval_alu_un(sub, self.g4(src))
                    .map_err(|details| InterpError::Trapped { pc: *pc, details })?;
                self.s4(dst, result);
            }

            MiniBc::Trap => {
                return Err(InterpError::Trapped {
                    pc: *pc,
                    details: "Trap opcode",
                });
            }
            _ => return Err(InterpError::UnimplementedOpcode(op)),
        }
        Ok(())
    }
}

/// Evaluate an [`AluRawOp`] on raw 64-bit slot words. i32 sub-ops read the
/// low 32 bits and zero-extend; comparisons produce raw 0/1; trapping
/// divisions/conversions return `Err(details)`.
pub fn eval_alu_raw(sub: AluRawOp, a: u64, b: u64) -> Result<u64, &'static str> {
    use AluRawOp::*;
    let a32 = a as u32;
    let b32 = b as u32;
    let asi32 = a32 as i32;
    let bsi32 = b32 as i32;
    let ai = a as i64;
    let bi = b as i64;
    Ok(match sub {
        Add32 => (a32.wrapping_add(b32)) as u64,
        Sub32 => (a32.wrapping_sub(b32)) as u64,
        Mul32 => (a32.wrapping_mul(b32)) as u64,
        Div32S => {
            if bsi32 == 0 {
                return Err("i32 div by zero");
            }
            if asi32 == i32::MIN && bsi32 == -1 {
                return Err("i32 div overflow");
            }
            (asi32.wrapping_div(bsi32) as u32) as u64
        }
        Div32U => {
            if b32 == 0 {
                return Err("u32 div by zero");
            }
            (a32 / b32) as u64
        }
        Rem32S => {
            if bsi32 == 0 {
                return Err("i32 rem by zero");
            }
            if asi32 == i32::MIN && bsi32 == -1 {
                0
            } else {
                (asi32.wrapping_rem(bsi32) as u32) as u64
            }
        }
        Rem32U => {
            if b32 == 0 {
                return Err("u32 rem by zero");
            }
            (a32 % b32) as u64
        }
        And32 => (a32 & b32) as u64,
        Or32 => (a32 | b32) as u64,
        Xor32 => (a32 ^ b32) as u64,
        Shl32 => (a32.wrapping_shl(b32)) as u64,
        Shr32S => ((asi32.wrapping_shr(b32)) as u32) as u64,
        Shr32U => (a32.wrapping_shr(b32)) as u64,
        Eq32 => (a32 == b32) as u64,
        Ne32 => (a32 != b32) as u64,
        Lt32S => (asi32 < bsi32) as u64,
        Lt32U => (a32 < b32) as u64,
        Le32S => (asi32 <= bsi32) as u64,
        Le32U => (a32 <= b32) as u64,
        Gt32S => (asi32 > bsi32) as u64,
        Gt32U => (a32 > b32) as u64,
        Ge32S => (asi32 >= bsi32) as u64,
        Ge32U => (a32 >= b32) as u64,
        Div64S => {
            if bi == 0 {
                return Err("i64 div by zero");
            }
            if ai == i64::MIN && bi == -1 {
                return Err("i64 div overflow");
            }
            ai.wrapping_div(bi) as u64
        }
        Div64U => {
            if b == 0 {
                return Err("u64 div by zero");
            }
            a / b
        }
        Rem64S => {
            if bi == 0 {
                return Err("i64 rem by zero");
            }
            if ai == i64::MIN && bi == -1 {
                0
            } else {
                ai.wrapping_rem(bi) as u64
            }
        }
        Rem64U => {
            if b == 0 {
                return Err("u64 rem by zero");
            }
            a % b
        }
        Eq64 => (a == b) as u64,
        Ne64 => (a != b) as u64,
        Lt64S => (ai < bi) as u64,
        Lt64U => (a < b) as u64,
        Le64S => (ai <= bi) as u64,
        Le64U => (a <= b) as u64,
        Gt64S => (ai > bi) as u64,
        Gt64U => (a > b) as u64,
        Ge64S => (ai >= bi) as u64,
        Ge64U => (a >= b) as u64,
        F32Add | F32Sub | F32Mul | F32Div => {
            let fa = f32::from_bits(a32);
            let fb = f32::from_bits(b32);
            let r = match sub {
                F32Add => fa + fb,
                F32Sub => fa - fb,
                F32Mul => fa * fb,
                _ => fa / fb,
            };
            r.to_bits() as u64
        }
        F32Eq => (f32::from_bits(a32) == f32::from_bits(b32)) as u64,
        F32Ne => (f32::from_bits(a32) != f32::from_bits(b32)) as u64,
        F32Lt => (f32::from_bits(a32) < f32::from_bits(b32)) as u64,
        F32Le => (f32::from_bits(a32) <= f32::from_bits(b32)) as u64,
        F32Gt => (f32::from_bits(a32) > f32::from_bits(b32)) as u64,
        F32Ge => (f32::from_bits(a32) >= f32::from_bits(b32)) as u64,
        F64Max => {
            let fa = f64::from_bits(a);
            let fb = f64::from_bits(b);
            // wasm f64.max: NaN propagates (canonical), +0 > -0.
            let r = if fa.is_nan() || fb.is_nan() {
                f64::from_bits(0x7ff8000000000000)
            } else if fa == fb {
                if fa.is_sign_negative() { fb } else { fa }
            } else if fa > fb {
                fa
            } else {
                fb
            };
            r.to_bits()
        }
        F64Eq => (f64::from_bits(a) == f64::from_bits(b)) as u64,
        F64Ne => (f64::from_bits(a) != f64::from_bits(b)) as u64,
        F64Lt => (f64::from_bits(a) < f64::from_bits(b)) as u64,
        F64Le => (f64::from_bits(a) <= f64::from_bits(b)) as u64,
        F64Gt => (f64::from_bits(a) > f64::from_bits(b)) as u64,
        F64Ge => (f64::from_bits(a) >= f64::from_bits(b)) as u64,
    })
}

/// Evaluate an [`AluUnOp`] on a raw 64-bit slot word.
pub fn eval_alu_un(sub: AluUnOp, a: u64) -> Result<u64, &'static str> {
    use AluUnOp::*;
    let a32 = a as u32;
    Ok(match sub {
        Eqz32 => (a32 == 0) as u64,
        Eqz64 => (a == 0) as u64,
        WrapI64ToI32 | ExtI32UToI64 => a32 as u64,
        ExtI32SToI64 => (a32 as i32) as i64 as u64,
        Ext8SToI32 => ((a as u8) as i8 as i32) as u32 as u64,
        Ext8UToI32 => (a as u8) as u64,
        Ext16SToI32 => ((a as u16) as i16 as i32) as u32 as u64,
        Ext16UToI32 => (a as u16) as u64,
        TruncF64ToI32S => {
            let x = f64::from_bits(a);
            let t = x.trunc();
            if x.is_nan() || t < -2147483648.0 || t > 2147483647.0 {
                return Err("trunc_f64_to_i32_s out of range");
            }
            (t as i32) as u32 as u64
        }
        TruncF64ToI32U => {
            let x = f64::from_bits(a);
            let t = x.trunc();
            if x.is_nan() || t <= -1.0 || t > 4294967295.0 {
                return Err("trunc_f64_to_i32_u out of range");
            }
            (t as u32) as u64
        }
        TruncF64ToI64S => {
            let x = f64::from_bits(a);
            let t = x.trunc();
            if x.is_nan() || t < -9223372036854775808.0 || t >= 9223372036854775808.0 {
                return Err("trunc_f64_to_i64_s out of range");
            }
            (t as i64) as u64
        }
        TruncF64ToI64U => {
            let x = f64::from_bits(a);
            let t = x.trunc();
            if x.is_nan() || t <= -1.0 || t >= 18446744073709551616.0 {
                return Err("trunc_f64_to_i64_u out of range");
            }
            t as u64
        }
        TruncSatF64ToI32S => (f64::from_bits(a) as i32) as u32 as u64,
        TruncSatF64ToI32U => (f64::from_bits(a) as u32) as u64,
        TruncSatF64ToI64S => (f64::from_bits(a) as i64) as u64,
        TruncSatF64ToI64U => f64::from_bits(a) as u64,
        F32DemoteF64 => ((f64::from_bits(a) as f32).to_bits()) as u64,
        F64PromoteF32 => ((f32::from_bits(a32)) as f64).to_bits(),
        F32Abs => (f32::from_bits(a32).abs()).to_bits() as u64,
        F64Abs => f64::from_bits(a).abs().to_bits(),
        F64Ceil => f64::from_bits(a).ceil().to_bits(),
        F64Sqrt => f64::from_bits(a).sqrt().to_bits(),
        F64Nearest => f64::from_bits(a).round_ties_even().to_bits(),
        F64Neg => (-f64::from_bits(a)).to_bits(),
        ConvertI32SToF64 => ((a32 as i32) as f64).to_bits(),
        ConvertI32UToF64 => (a32 as f64).to_bits(),
        ConvertI64SToF64 => ((a as i64) as f64).to_bits(),
        ConvertI64UToF64 => (a as f64).to_bits(),
    })
}

// ── helpers ───────────────────────────────────────────────────────────────────

#[inline]
fn canon(v: f64) -> f64 {
    if v.is_nan() {
        f64::from_bits(FLOAT_NAN)
    } else {
        v
    }
}
/// Interpret an R4 slot as a 32-bit unsigned pointer/index (used by `BoxPtr`).
#[inline]
fn tou32(s: u64) -> u32 {
    (f64::from_bits(s) as i64) as u32
}
/// Read three 1-byte physical-base register operands.
#[inline]
fn r3(code: &[u8], pc: &mut usize) -> (usize, usize, usize) {
    let a = code[*pc] as usize;
    *pc += 1;
    let b = code[*pc] as usize;
    *pc += 1;
    let c = code[*pc] as usize;
    *pc += 1;
    (a, b, c)
}
/// Decode a 1-byte [`RegForm`] operand (used by `Move`/`SpillStore`/`SpillLoad`).
#[inline]
fn decode_form(code: &[u8], pc: &mut usize) -> Result<RegForm, InterpError> {
    let b = code[*pc];
    *pc += 1;
    RegForm::try_from(b).map_err(|_| InterpError::MalformedBytecode {
        pc: *pc - 1,
        details: "expected a RegForm byte (0=R1, 1=R2, 2=R4)",
    })
}
