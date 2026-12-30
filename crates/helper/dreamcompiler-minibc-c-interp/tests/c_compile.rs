//! End-to-end C compilation tests for the MiniBC code generator.
//!
//! Each test:
//!   1. Generates the full interpreter header via [`CInterpreterCompiler`].
//!   2. Writes it to a temporary directory alongside a hand-written C driver.
//!   3. Compiles the driver with the host C compiler (`$CC` / `cc`).
//!   4. Runs the resulting binary and asserts exit code 0.
//!
//! ## Register model
//!
//! The store is a **flat** array of `uint16_t` physical registers. Each
//! operand byte names a *physical base*; the opcode's RegForm determines how
//! many contiguous registers to access:
//!   R1 = 1 register  (16-bit raw int) — bases can be 1 apart
//!   R2 = 2 registers (32-bit raw int) — bases must be ≥ 2 apart
//!   R4 = 4 registers (64-bit f64 / NaN-box) — bases must be ≥ 4 apart
//!
//! Test case register assignments follow these spacing rules.
//!
//! ## Check expressions
//!
//! | Result type | C expression |
//! |-------------|-------------|
//! | R1 (raw u16) | `mn_g1(store, base)` |
//! | R2 (raw u32) | `mn_g2(store, base)` |
//! | R4 (f64)     | `as_f64(mn_g4(store, base))` |
//! | R4 (NaN-box) | `mn_g4(store, base)` |

use dreamcompiler_minibc::{AluRawOp, AluUnOp, Encode, MiniOp, RegForm};
use dreamcompiler_minibc_c_interp::{CCodegenConfig, CInterpreterCompiler, MiniBc};
use portal_pc_asm_common::types::reg::Reg;
use std::{
    fmt::Write as FmtWrite,
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicU32, Ordering},
};

// ── Helpers ───────────────────────────────────────────────────────────────────

/// Global counter so parallel tests never collide on temp directories.
static COUNTER: AtomicU32 = AtomicU32::new(0);

/// Create a fresh, uniquely-named temporary work directory.
fn make_workdir() -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let base = std::env::var("OUT_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| std::env::temp_dir());
    let dir = base.join(format!("minibc_ctest_{n}"));
    fs::create_dir_all(&dir).expect("create work dir");
    dir
}

/// Encode a slice of `MiniOp`s followed by `Exit` into a byte vector.
fn encode_program(ops: &[MiniOp]) -> Vec<u8> {
    let mut bytes = Vec::new();
    let mut pc = 0u32;
    for op in ops {
        pc = op.encode(pc, &mut |b| bytes.push(b));
    }
    MiniOp::Exit.encode(pc, &mut |b| bytes.push(b));
    bytes
}

/// Return the C compiler to invoke.  Honours `$CC`; defaults to `"cc"`.
fn host_cc() -> String {
    std::env::var("CC").unwrap_or_else(|_| "cc".into())
}

/// Generate the complete MiniBC interpreter header (all opcodes).
fn generate_header() -> String {
    let mut compiler = CInterpreterCompiler::with_config(CCodegenConfig {
        function_name: "mn_interpret".into(),
        result_struct_name: "MnResult".into(),
        store_size: 256,
        num_registers: 256,
        exit_opcode: 0xFF,
    });
    compiler.add_opcode_enum::<MiniBc>();
    compiler.generate()
}

// ── C driver builder ──────────────────────────────────────────────────────────

/// Emit a C byte-array initialiser from a byte slice: `{ 0xAB, 0xCD, … }`.
fn c_bytes(data: &[u8]) -> String {
    let mut s = String::from("{ ");
    for b in data {
        let _ = write!(s, "0x{b:02X}, ");
    }
    s.push('}');
    s
}

/// Calling convention used by the driver.
#[derive(Clone, Copy)]
enum CallConv {
    /// Call `mn_interpret(store, regs, pc)` directly; `store` is a local in
    /// the test function.
    Direct,
    /// Call via `mn_interpret_inline(regs, pc)`, a wrapper that stack-
    /// allocates the store and returns a `uint64_t *` to it.
    InlineWrapper,
}

/// Build the complete C source for the test driver.
///
/// `call_conv` selects how `mn_interpret` is invoked.
///
/// `cases` is `(name, bytecode, check_expr)` where `check_expr` is a C
/// expression evaluating to **nonzero on success**.  Available names:
/// - `store[i]`  — uint16_t physical register i
/// - `mn_g1(store, b)` — gather R1 (uint16_t) at base b
/// - `mn_g2(store, b)` — gather R2 (uint32_t) at base b
/// - `mn_g4(store, b)` — gather R4 (uint64_t) at base b
/// - `as_f64(v)` — `uint64_t` value reinterpreted as `double`
fn build_driver(call_conv: CallConv, cases: &[(&str, Vec<u8>, &str)]) -> String {
    let mut src = String::new();

    src.push_str("#include \"minii.h\"\n");
    src.push_str("#include <math.h>\n");
    src.push_str("#include <stdio.h>\n");
    src.push_str("#include <string.h>\n\n");

    // Helper: reinterpret a uint64_t slot as a double.
    src.push_str(
        "static double as_f64(uint64_t v) \
         { double d; memcpy(&d, &v, 8); return d; }\n\n",
    );

    // For the inline-wrapper variant, emit the wrapper before any test fns.
    // The wrapper stack-allocates the store and returns a pointer to it via
    // an out-parameter so the caller can inspect results.
    if matches!(call_conv, CallConv::InlineWrapper) {
        src.push_str(
            "static MnResult mn_interpret_inline(\n\
             \tuint16_t (*out_store)[1024], void **regs, uint8_t *pc,\n\
             \tMnHiTable *hi_table) {\n\
             \tuint16_t store[1024] = {0};\n\
             \tMnResult r = mn_interpret(store, regs, pc, hi_table);\n\
             \tmemcpy(*out_store, store, sizeof(store));\n\
             \treturn r;\n\
             }\n\n",
        );
    }

    // One function per test case.
    for (name, prog, check) in cases {
        let bytes = c_bytes(prog);
        let n = prog.len();

        src.push_str(&format!("static int run_{name}(void) {{\n"));
        src.push_str(&format!("  uint8_t prog[{n}] = {bytes};\n"));
        src.push_str("  void *regs[256] = {0};\n");
        src.push_str("  uint16_t store[1024] = {0};\n");
        src.push_str("  MnHiTable hi_table = { (void *)0, 0, 0 };\n");

        match call_conv {
            CallConv::Direct => {
                src.push_str("  mn_interpret(store, regs, prog, &hi_table);\n");
            }
            CallConv::InlineWrapper => {
                src.push_str("  mn_interpret_inline(&store, regs, prog, &hi_table);\n");
            }
        }

        // Verify the semantic check against the observable store.
        src.push_str(&format!(
            "  {{\n    int _ok = ({check});\n\
                 if (!_ok) printf(\"FAIL {name}: check failed\\n\");\n\
                 return _ok ? 0 : 1;\n  }}\n"
        ));
        src.push_str("}\n\n");
    }

    // main: run every case and accumulate failures.
    src.push_str("int main(void) {\n");
    src.push_str("  int fail = 0;\n");
    for (name, _, _) in cases {
        src.push_str(&format!("  fail += run_{name}();\n"));
    }
    src.push_str("  if (fail) printf(\"%d test(s) FAILED\\n\", fail);\n");
    src.push_str("  return fail > 127 ? 127 : fail;\n");
    src.push_str("}\n");

    src
}

// ── Test case definitions ─────────────────────────────────────────────────────

/// All test cases as `(name, bytecode, check_expression)` triples.
///
/// `check_expression` is a C `int` expression that is **nonzero on pass**,
/// zero on failure.
///
/// ## Register spacing conventions used in these tests
///
/// - R1 ops: operands `Reg(0)`, `Reg(1)`, `Reg(2)`, `Reg(3)` — 1 reg each, no overlap.
/// - R4 ops: operands `Reg(0)`, `Reg(4)`, `Reg(8)`, `Reg(12)` — 4 regs each, ≥4 apart.
/// - R2 ops: operands loaded via `LoadConst64` at `Reg(0)`, `Reg(4)`; result at `Reg(8)`.
///   `mn_g2(store, 0)` reads the low 2 regs of the R4-loaded value as the R2 input.
///   Result register `Reg(8)` is an R2 output (2 regs).
/// - Mixed (NaN-box): R4 spacing throughout.
fn all_cases() -> Vec<(&'static str, Vec<u8>, &'static str)> {
    let r = |n: u8| Reg(n);

    // ── R1 integer fast-path cases ────────────────────────────────────────────
    // LoadConst writes R1 (1 register, raw uint16_t). R1 ops read/write 1 reg.
    // Bases 0,1,2,3 — 1 register each, no overlap.

    // add: 7 + 3 = 10
    let add = encode_program(&[
        MiniOp::LoadConst(r(0), 7),
        MiniOp::LoadConst(r(1), 3),
        MiniOp::Add(r(0), r(1), r(2)),
    ]);

    // subtract: 20 - 6 = 14
    let subtract = encode_program(&[
        MiniOp::LoadConst(r(0), 20),
        MiniOp::LoadConst(r(1), 6),
        MiniOp::Subtract(r(0), r(1), r(2)),
    ]);

    // multiply: 9 * 8 = 72
    let multiply = encode_program(&[
        MiniOp::LoadConst(r(0), 9),
        MiniOp::LoadConst(r(1), 8),
        MiniOp::Multiply(r(0), r(1), r(2)),
    ]);

    // shift_left: 1 << 5 = 32
    let shift_left = encode_program(&[
        MiniOp::LoadConst(r(0), 1),
        MiniOp::LoadConst(r(1), 5),
        MiniOp::ShiftLeft(r(0), r(1), r(2)),
    ]);

    // bitwise_and: 0b11001100 & 0b10101010 = 0b10001000 = 136
    let bitwise_and = encode_program(&[
        MiniOp::LoadConst(r(0), 0b1100_1100),
        MiniOp::LoadConst(r(1), 0b1010_1010),
        MiniOp::BitwiseAnd(r(0), r(1), r(2)),
    ]);

    // bitwise_not: ~42u16 & 0xFF = 213 (only low 8 bits non-zero; we check == 0xFF15)
    // Actually ~42u16 = 0xFF_D5 = 65493. Let's check the full 16-bit value.
    let bitwise_not =
        encode_program(&[MiniOp::LoadConst(r(0), 42), MiniOp::BitwiseNot(r(0), r(1))]);

    // increment: 254 + 1 = 255
    let increment = encode_program(&[MiniOp::LoadConst(r(0), 254), MiniOp::Increment(r(0))]);

    // increment_wrap: 0xFFFF + 1 wraps to 0 (u16 truncation)
    // LoadConst only loads 0..255, so load 255 and check 256 wraps if we increment twice,
    // OR: just load 255, increment → 256... but R1 is 16-bit so 255+1=256 is fine.
    // To get wrap we need 0xFFFF. Use LoadConst64 to get max u16.
    let increment_wrap = encode_program(&[
        // Load 0xFFFF into R1 at base 0 via LoadConst64 (writes R4, but R1 reads only reg 0).
        // More simply: use LoadConst(255) then... no, let's use two LoadConst + Add to get 0xFFFF.
        // Actually: load 255 (R1=0x00FF), then ~(0) = 0xFFFF, but BitwiseNot of 0 = 0xFFFF!
        MiniOp::LoadConst(r(0), 0),
        MiniOp::BitwiseNot(r(0), r(0)), // r(0) = 0xFFFF
        MiniOp::Increment(r(0)),        // 0xFFFF + 1 = 0x0000 (wraps)
    ]);

    // load_const64_small: LoadConst64 with a small integer value stored as raw u64
    // R4 at base 0. Check: mn_g4(store, 0) == 42
    let load_const64_small = encode_program(&[MiniOp::LoadConst64(r(0), 42u64.to_le_bytes())]);

    // chained_add: (3 + 4) + 5 = 12  — all R1
    let chained_add = encode_program(&[
        MiniOp::LoadConst(r(0), 3),
        MiniOp::LoadConst(r(1), 4),
        MiniOp::LoadConst(r(2), 5),
        MiniOp::Add(r(0), r(1), r(3)),
        MiniOp::Add(r(3), r(2), r(3)),
    ]);

    // ── R1 wrap test: add two values that overflow 16 bits ───────────────────
    // 0xFF00 + 0x0200 = 0x0100 (low 16 bits). Load via LoadConst64 into R4, but
    // the R1 op only reads the low register. LoadConst only goes 0..255, so we
    // need to build 0xFF00. Use BitwiseNot of 0x00FF = 0xFF00 (masked to u16).
    // Actually: ~(0x00FF) = 0xFF00. Then add 0x0200 = 256+256 = ...
    // Simpler: just load two R1 values that add with a carry out of the 16-bit range.
    // 0xFFF0 + 0x0020 = 0x0010. We can build 0xFFF0 = ~0x000F.
    let r1_wrap = encode_program(&[
        MiniOp::LoadConst(r(0), 0x0F), // r(0) = 0x000F
        MiniOp::BitwiseNot(r(0), r(0)), // r(0) = 0xFFF0
        MiniOp::LoadConst(r(1), 0x20), // r(1) = 0x0020
        MiniOp::Add(r(0), r(1), r(2)), // r(2) = 0xFFF0 + 0x0020 = 0x0010 (wrap)
    ]);

    // ── New R1 ops: ShiftRight (arithmetic), ShiftRightUnsigned, BitwiseOr, BitwiseXor ──

    // shift_right_r1: signed right shift of -4 (0xFFFC) by 1 = -2 (0xFFFE)
    // Build 0xFFFC = ~3. Shift amount = 1.
    let shift_right_r1 = encode_program(&[
        MiniOp::LoadConst(r(0), 3),
        MiniOp::BitwiseNot(r(0), r(0)), // r(0) = 0xFFFC = -4 as i16
        MiniOp::LoadConst(r(1), 1),
        MiniOp::ShiftRight(r(0), r(1), r(2)), // r(2) = -2 = 0xFFFE
    ]);

    // shift_right_unsigned_r1: logical right shift of 0x8000 by 1 = 0x4000
    let shift_right_unsigned_r1 = encode_program(&[
        // Build 0x8000: ~0x7FFF. But LoadConst only 0..255. Use NotNot:
        // Not(0x7F) = 0xFF80. We need 0x8000. Hmm.
        // Easier: ~0 = 0xFFFF, then ShiftRight (unsigned) by 1 = 0x7FFF.
        // Or: ~0x7FFF: 0x7FFF = 127<<8 | 255, can't load directly.
        // Use: load 0 → not → 0xFFFF → shift right unsigned by 1 = 0x7FFF.
        // But we want shift_right_unsigned to *not* sign-extend.
        // Let's use: R1=0xFFFF >> 1 unsigned = 0x7FFF (no sign ext) vs signed would give 0xFFFF.
        MiniOp::LoadConst(r(0), 0),
        MiniOp::BitwiseNot(r(0), r(0)), // r(0) = 0xFFFF
        MiniOp::LoadConst(r(1), 1),
        MiniOp::ShiftRightUnsigned(r(0), r(1), r(2)), // r(2) = 0x7FFF (no sign ext)
    ]);

    // bitwise_or_r1: 0x0F0F | 0xF0F0 = 0xFFFF
    let bitwise_or_r1 = encode_program(&[
        // Build 0x0F0F: ~0xF0F0. Build 0xF0F0: ~0x0F0F. Circular...
        // Load 0x0F = 15, then shift left by 8 = 0x0F00, or with 0x0F = 0x0F0F.
        // ShiftLeft: r(0) = 0x000F, shift by 8 → 0x0F00 (only low 16 bits matter).
        // Actually for 16-bit, 0x0F << 8 = 0x0F00.
        MiniOp::LoadConst(r(0), 0x0F),          // r(0) = 0x000F
        MiniOp::LoadConst(r(1), 8),              // r(1) = 8
        MiniOp::ShiftLeft(r(0), r(1), r(2)),     // r(2) = 0x0F00
        MiniOp::BitwiseOr(r(0), r(2), r(3)),     // r(3) = 0x0F0F
        // Now build 0xF0F0 = ~0x0F0F
        MiniOp::BitwiseNot(r(3), r(4)),          // r(4) = 0xF0F0
        MiniOp::BitwiseOr(r(3), r(4), r(5)),     // r(5) = 0xFFFF
    ]);

    // bitwise_xor_r1: 0xAAAA ^ 0x5555 = 0xFFFF
    let bitwise_xor_r1 = encode_program(&[
        // Build 0xAAAA: 0xAA | (0xAA << 8). Load 0xAA, shift 8, or.
        MiniOp::LoadConst(r(0), 0xAA),
        MiniOp::LoadConst(r(1), 8),
        MiniOp::ShiftLeft(r(0), r(1), r(2)),    // r(2) = 0xAA00
        MiniOp::BitwiseOr(r(0), r(2), r(3)),    // r(3) = 0xAAAA
        // 0x5555 = ~0xAAAA
        MiniOp::BitwiseNot(r(3), r(4)),         // r(4) = 0x5555
        MiniOp::BitwiseXor(r(3), r(4), r(5)),   // r(5) = 0xFFFF
    ]);

    // ── R4 f64 generic-op cases ───────────────────────────────────────────────
    // R4 operands must be ≥4 bases apart: Reg(0), Reg(4), Reg(8), Reg(12).

    // fadd: 1.5 + 2.5 = 4.0
    let fadd = encode_program(&[
        MiniOp::LoadConst64(r(0), 1.5f64.to_le_bytes()),
        MiniOp::LoadConst64(r(4), 2.5f64.to_le_bytes()),
        MiniOp::FAdd(r(0), r(4), r(8)),
    ]);

    // fsubtract: 10.0 - 3.5 = 6.5
    let fsubtract = encode_program(&[
        MiniOp::LoadConst64(r(0), 10.0f64.to_le_bytes()),
        MiniOp::LoadConst64(r(4), 3.5f64.to_le_bytes()),
        MiniOp::FSubtract(r(0), r(4), r(8)),
    ]);

    // fmultiply: 3.0 * 4.0 = 12.0
    let fmultiply = encode_program(&[
        MiniOp::LoadConst64(r(0), 3.0f64.to_le_bytes()),
        MiniOp::LoadConst64(r(4), 4.0f64.to_le_bytes()),
        MiniOp::FMultiply(r(0), r(4), r(8)),
    ]);

    // fdivide: 7.0 / 2.0 = 3.5
    let fdivide = encode_program(&[
        MiniOp::LoadConst64(r(0), 7.0f64.to_le_bytes()),
        MiniOp::LoadConst64(r(4), 2.0f64.to_le_bytes()),
        MiniOp::FDivide(r(0), r(4), r(8)),
    ]);

    // fdivide_zero: 1.0 / 0.0 = +∞  (IEEE-754 defines this)
    let fdivide_zero = encode_program(&[
        MiniOp::LoadConst64(r(0), 1.0f64.to_le_bytes()),
        MiniOp::LoadConst64(r(4), 0.0f64.to_le_bytes()),
        MiniOp::FDivide(r(0), r(4), r(8)),
    ]);

    // fadd_nan: NaN + 1.0 → NaN (canonicalised); IsFloat of the result → 1.0
    let fadd_nan = encode_program(&[
        MiniOp::LoadConst64(r(0), f64::NAN.to_le_bytes()),
        MiniOp::LoadConst64(r(4), 1.0f64.to_le_bytes()),
        MiniOp::FAdd(r(0), r(4), r(8)),
        MiniOp::IsFloat(r(8), r(12)),
    ]);

    // ── R4 NaN-box cases ──────────────────────────────────────────────────────
    // All NaN-box ops are R4; inputs must be loaded as R4.
    // Source integers passed to BoxPtr must be the f64 representation of the index.

    // is_float_real: load a plain double → IsFloat → 1.0
    let is_float_real = encode_program(&[
        MiniOp::LoadConst64(r(0), 3.14f64.to_le_bytes()),
        MiniOp::IsFloat(r(0), r(4)),
    ]);

    // is_float_boxed: BoxPtr(tag=1) on a plain f64 index → IsFloat → 0.0
    let is_float_boxed = encode_program(&[
        MiniOp::LoadConst64(r(0), (0xABu64 as f64).to_le_bytes()), // f64 of index 0xAB
        MiniOp::BoxPtr(r(0), 1, r(4)),
        MiniOp::IsFloat(r(4), r(8)),
    ]);

    // get_tag: BoxPtr(tag=5) on f64 index → GetTag → 5.0
    let get_tag = encode_program(&[
        MiniOp::LoadConst64(r(0), 42.0f64.to_le_bytes()),
        MiniOp::BoxPtr(r(0), 5, r(4)),
        MiniOp::GetTag(r(4), r(8)),
    ]);

    // get_tag_float: GetTag on a plain float → 0.0  (not a tagged value)
    let get_tag_float = encode_program(&[
        MiniOp::LoadConst64(r(0), 2.0f64.to_le_bytes()),
        MiniOp::GetTag(r(0), r(4)),
    ]);

    // unbox_ptr: BoxPtr(payload=0xAB, tag=1) → UnboxPtr → f64 representation of 0xAB
    let unbox_ptr = encode_program(&[
        MiniOp::LoadConst64(r(0), (0xABu64 as f64).to_le_bytes()),
        MiniOp::BoxPtr(r(0), 1, r(4)),
        MiniOp::UnboxPtr(r(4), r(8)),
    ]);

    // box_ptr_tag7: highest tag value (7) survives box → GetTag roundtrip
    let box_ptr_tag7 = encode_program(&[
        MiniOp::LoadConst64(r(0), 1.0f64.to_le_bytes()),
        MiniOp::BoxPtr(r(0), 7, r(4)),
        MiniOp::GetTag(r(4), r(8)),
    ]);

    // ── R2 raw 32-bit integer op cases ───────────────────────────────────────
    // R2 ops work on raw 32-bit integers in 2 registers (no f64 conversion).
    // Load inputs via LoadConst64 (R4) at bases 0 and 4; the R2 read (mn_g2)
    // reads the low 2 registers (= the 32-bit value stored by LoadConst64).
    // Results written to R2 at base 8 (2 registers); read back via mn_g2(store, 8).

    // bitwise_or32: 0xFFFF_0000 | 0x0000_FFFF = 0xFFFF_FFFF = -1 as i32
    let bitwise_or32 = encode_program(&[
        MiniOp::LoadConst64(r(0), (0xFFFF_0000u32 as u64).to_le_bytes()),
        MiniOp::LoadConst64(r(4), (0x0000_FFFFu32 as u64).to_le_bytes()),
        MiniOp::BitwiseOr32(r(0), r(4), r(8)),
    ]);

    // bitwise_and32: 0xCC00 & 0xAA00 = 0x8800
    let bitwise_and32 = encode_program(&[
        MiniOp::LoadConst64(r(0), (0xCC00u32 as u64).to_le_bytes()),
        MiniOp::LoadConst64(r(4), (0xAA00u32 as u64).to_le_bytes()),
        MiniOp::BitwiseAnd32(r(0), r(4), r(8)),
    ]);

    // bitwise_xor32: 0xFF00 ^ 0x0FF0 = 0xF0F0
    let bitwise_xor32 = encode_program(&[
        MiniOp::LoadConst64(r(0), (0xFF00u32 as u64).to_le_bytes()),
        MiniOp::LoadConst64(r(4), (0x0FF0u32 as u64).to_le_bytes()),
        MiniOp::BitwiseXor32(r(0), r(4), r(8)),
    ]);

    // bitwise_not32: ~0 = 0xFFFF_FFFF = -1 as i32
    let bitwise_not32 = encode_program(&[
        MiniOp::LoadConst64(r(0), (0u32 as u64).to_le_bytes()),
        MiniOp::BitwiseNot32(r(0), r(4)),
    ]);

    // shift_left32: 1u32 << 16 = 65536
    let shift_left32 = encode_program(&[
        MiniOp::LoadConst64(r(0), (1u32 as u64).to_le_bytes()),
        MiniOp::LoadConst64(r(4), (16u32 as u64).to_le_bytes()),
        MiniOp::ShiftLeft32(r(0), r(4), r(8)),
    ]);

    // shift_right32: 0xFFFF_FFFC (-4) >> 1 = 0xFFFF_FFFE (-2) (arithmetic)
    let shift_right32 = encode_program(&[
        MiniOp::LoadConst64(r(0), (0xFFFF_FFFCu32 as u64).to_le_bytes()),
        MiniOp::LoadConst64(r(4), (1u32 as u64).to_le_bytes()),
        MiniOp::ShiftRight32(r(0), r(4), r(8)),
    ]);

    // shift_right_unsigned32: 0x8000_0000 >>> 1 = 0x4000_0000 = 1073741824
    let shift_right_unsigned32 = encode_program(&[
        MiniOp::LoadConst64(r(0), (0x8000_0000u32 as u64).to_le_bytes()),
        MiniOp::LoadConst64(r(4), (1u32 as u64).to_le_bytes()),
        MiniOp::ShiftRightUnsigned32(r(0), r(4), r(8)),
    ]);

    // shift_mask32: shift amount is masked to low 5 bits; 1 << 32 ≡ 1 << 0 = 1
    let shift_mask32 = encode_program(&[
        MiniOp::LoadConst64(r(0), (1u32 as u64).to_le_bytes()),
        MiniOp::LoadConst64(r(4), (32u32 as u64).to_le_bytes()),
        MiniOp::ShiftLeft32(r(0), r(4), r(8)),
    ]);

    // ── R2 raw integer: verify no-f64-conversion by using values that a f64
    // round-trip would corrupt. 0xFFFF_0000 | 0x0000_FFFF already covers this
    // since those aren't exact f64 ints.
    //
    // add32_raw: raw 32-bit add without f64 conversion.
    // 0xFFFF_FFFE + 3 = 0x0000_0001 (wraps around 32-bit, raw)
    let add32_raw = encode_program(&[
        MiniOp::LoadConst64(r(0), (0xFFFF_FFFEu32 as u64).to_le_bytes()),
        MiniOp::LoadConst64(r(4), (3u32 as u64).to_le_bytes()),
        MiniOp::Add32(r(0), r(4), r(8)),
    ]);

    // ── Move cases ────────────────────────────────────────────────────────────
    // Move now requires a RegForm argument (R1/R2/R4).

    // move_r4_integer: copy a LoadConst64 f64 slot verbatim; result is same double.
    // R4 at bases 0 → 4.
    let move_r4_integer = encode_program(&[
        MiniOp::LoadConst64(r(0), 42.0f64.to_le_bytes()),
        MiniOp::Move(r(0), r(4), RegForm::R4),
    ]);

    // move_r4_double: copy a non-integer double (pi) — tests full 64-bit copy.
    let move_r4_double = encode_program(&[
        MiniOp::LoadConst64(r(0), core::f64::consts::PI.to_le_bytes()),
        MiniOp::Move(r(0), r(4), RegForm::R4),
    ]);

    // move_r4_nanbox: copy a NaN-box tagged pointer; GetTag of copy must be 5.
    let move_r4_nanbox = encode_program(&[
        MiniOp::LoadConst64(r(0), 1.0f64.to_le_bytes()), // f64 index = 1
        MiniOp::BoxPtr(r(0), 5, r(4)),                    // box with tag=5 into R4 at base 4
        MiniOp::Move(r(4), r(8), RegForm::R4),            // copy the box to R4 at base 8
        MiniOp::GetTag(r(8), r(12)),                      // tag of R4 at base 12 must be 5
    ]);

    // move_r1: R1 move — copy a raw 16-bit value; neighbour registers untouched.
    // Load R4 at base 0 (4 regs), then move R1 at base 0 to base 4.
    // The move should only copy 1 register, not 4.
    // Then check that store[4] == store[0] (same R1 value) and store[5] == 0 (neighbour untouched).
    let move_r1 = encode_program(&[
        MiniOp::LoadConst(r(0), 77),         // R1 at base 0 = 77
        MiniOp::Move(r(0), r(4), RegForm::R1), // R1 copy: base 4 = 77; bases 5,6,7 unchanged
    ]);

    // move_r2: R2 move — copy a raw 32-bit value; regs above base+1 untouched.
    let move_r2 = encode_program(&[
        MiniOp::LoadConst64(r(0), (0xDEAD_BEEFu32 as u64).to_le_bytes()), // R4 write; R2 = lo32
        MiniOp::Move(r(0), r(4), RegForm::R2), // R2 copy of 0xDEAD_BEEF to base 4
    ]);

    // ── Spill round-trip ──────────────────────────────────────────────────────

    // spill_r4: store R4 to slot 0, load R4 from slot 0 into different base.
    let spill_r4 = encode_program(&[
        MiniOp::LoadConst64(r(0), 12345.678f64.to_le_bytes()),
        MiniOp::SpillStore(r(0), 0, RegForm::R4),
        MiniOp::SpillLoad(0, r(4), RegForm::R4),
    ]);

    // spill_r1: store R1 to slot 1, load R1 from slot 1 into different base.
    let spill_r1 = encode_program(&[
        MiniOp::LoadConst(r(0), 99),
        MiniOp::SpillStore(r(0), 1, RegForm::R1),
        MiniOp::SpillLoad(1, r(2), RegForm::R1),
    ]);

    // ── Convert cases ─────────────────────────────────────────────────────────
    // Convert gathers src_form regs, extends/truncates, scatters dst_form regs.

    // convert_r1_to_r2_zero: zero-extend 16-bit 0xFFFF to 32-bit = 0x0000FFFF
    let convert_r1_to_r2_zero = encode_program(&[
        MiniOp::LoadConst(r(0), 0), // start with 0
        MiniOp::BitwiseNot(r(0), r(0)), // r(0) = 0xFFFF
        // WidenR1ToR2Zero (kind=0): src=R1 base 0, dst=R2 base 2
        MiniOp::Convert(r(0), r(2), dreamcompiler_minibc::ConvKind::WidenR1ToR2Zero),
    ]);

    // convert_r1_to_r2_sign: sign-extend 16-bit 0xFFFF (-1) to 32-bit = 0xFFFFFFFF
    let convert_r1_to_r2_sign = encode_program(&[
        MiniOp::LoadConst(r(0), 0),
        MiniOp::BitwiseNot(r(0), r(0)), // r(0) = 0xFFFF = -1 as i16
        // WidenR1ToR2Sign (kind=1): src=R1 base 0, dst=R2 base 2
        MiniOp::Convert(r(0), r(2), dreamcompiler_minibc::ConvKind::WidenR1ToR2Sign),
    ]);

    // convert_r2_to_r4_zero: zero-extend 32-bit 0xFFFFFFFF to 64-bit = 0x00000000FFFFFFFF
    let convert_r2_to_r4_zero = encode_program(&[
        MiniOp::LoadConst64(r(0), (0xFFFF_FFFFu32 as u64).to_le_bytes()), // R4 write, R2=0xFFFFFFFF
        // WidenR2ToR4Zero (kind=2): src=R2 base 0, dst=R4 base 4
        MiniOp::Convert(r(0), r(4), dreamcompiler_minibc::ConvKind::WidenR2ToR4Zero),
    ]);

    // convert_r2_to_r4_sign: sign-extend 32-bit 0xFFFFFFFF (-1) to 64-bit = 0xFFFFFFFFFFFFFFFF
    let convert_r2_to_r4_sign = encode_program(&[
        MiniOp::LoadConst64(r(0), (0xFFFF_FFFFu32 as u64).to_le_bytes()),
        // WidenR2ToR4Sign (kind=3): src=R2 base 0, dst=R4 base 4
        MiniOp::Convert(r(0), r(4), dreamcompiler_minibc::ConvKind::WidenR2ToR4Sign),
    ]);

    // convert_narrow_r4_to_r1: truncate 64-bit to 16-bit (low 16 bits)
    let convert_narrow_r4_to_r1 = encode_program(&[
        MiniOp::LoadConst64(r(0), (0xDEAD_BEEF_1234_5678u64).to_le_bytes()),
        // NarrowR4ToR1 (kind=8): src=R4 base 0, dst=R1 base 8
        MiniOp::Convert(r(0), r(8), dreamcompiler_minibc::ConvKind::NarrowR4ToR1),
    ]);

    // convert_narrow_r4_to_r2: truncate 64-bit to 32-bit (low 32 bits)
    let convert_narrow_r4_to_r2 = encode_program(&[
        MiniOp::LoadConst64(r(0), (0xDEAD_BEEF_1234_5678u64).to_le_bytes()),
        // NarrowR4ToR2 (kind=7): src=R4 base 0, dst=R2 base 4
        MiniOp::Convert(r(0), r(4), dreamcompiler_minibc::ConvKind::NarrowR4ToR2),
    ]);

    // ── Table ─────────────────────────────────────────────────────────────────
    // ── Raw-ALU sub-op opcodes (AluRaw/AluUn, jsaw #39) ─────────────────────
    // Regression: the C codegen once wrote AluUn results to the shared `c`
    // operand variable (stale for AluUn, whose wire dst is `b`) — the first
    // case seeds `c` via AluRaw, the second must still land in its own dst.

    // alu_raw_add32: 7 + 3 = 10 (zero-extended into the R4 run)
    let alu_raw_add32 = encode_program(&[
        MiniOp::LoadConst64(r(0), 7u64.to_le_bytes()),
        MiniOp::LoadConst64(r(4), 3u64.to_le_bytes()),
        MiniOp::AluRaw(r(0), r(4), r(8), AluRawOp::Add32),
    ]);

    // alu_un_dst_not_stale: AluRaw writes r12 (seeds the shared `c` var in the
    // C header), then AluUn(ExtI32UToI64) must write r8, not r12.
    let alu_un_dst_not_stale = encode_program(&[
        MiniOp::LoadConst64(r(0), 1u64.to_le_bytes()),
        MiniOp::LoadConst64(r(4), 2u64.to_le_bytes()),
        MiniOp::AluRaw(r(0), r(4), r(12), AluRawOp::Add32), // c := r12
        MiniOp::LoadConst64(r(0), 0xFFFF_FFFFu64.to_le_bytes()),
        MiniOp::AluUn(r(0), r(8), AluUnOp::ExtI32UToI64), // dst := r8
    ]);

    vec![
        // R1 ops: result is a raw uint16_t; compare via mn_g1(store, base).
        ("add", add, "mn_g1(store, 2) == 10"),
        ("subtract", subtract, "mn_g1(store, 2) == 14"),
        ("multiply", multiply, "mn_g1(store, 2) == 72"),
        ("shift_left", shift_left, "mn_g1(store, 2) == 32"),
        ("bitwise_and", bitwise_and, "mn_g1(store, 2) == 136"),
        // ~42 as u16 = 0xFFD5 = 65493
        ("bitwise_not", bitwise_not, "mn_g1(store, 1) == 0xFFD5"),
        ("increment", increment, "mn_g1(store, 0) == 255"),
        // 0xFFFF + 1 wraps to 0
        ("increment_wrap", increment_wrap, "mn_g1(store, 0) == 0"),
        // LoadConst64 stores bits verbatim; mn_g4 reads all 4 regs as uint64_t.
        (
            "load_const64_small",
            load_const64_small,
            "mn_g4(store, 0) == 42",
        ),
        (
            "alu_raw_add32",
            alu_raw_add32,
            "mn_g4(store, 8) == 10",
        ),
        (
            "alu_un_dst_not_stale",
            alu_un_dst_not_stale,
            "mn_g4(store, 8) == 0xFFFFFFFF && mn_g4(store, 12) == 3",
        ),
        ("chained_add", chained_add, "mn_g1(store, 3) == 12"),
        // R1 wrap: 0xFFF0 + 0x0020 = 0x0010
        ("r1_wrap", r1_wrap, "mn_g1(store, 2) == 0x0010"),
        // New R1 ops
        // -4 (0xFFFC) >> 1 signed = -2 (0xFFFE)
        (
            "shift_right_r1",
            shift_right_r1,
            "mn_g1(store, 2) == 0xFFFE",
        ),
        // 0xFFFF >> 1 unsigned = 0x7FFF (no sign extension)
        (
            "shift_right_unsigned_r1",
            shift_right_unsigned_r1,
            "mn_g1(store, 2) == 0x7FFF",
        ),
        // 0x0F0F | 0xF0F0 = 0xFFFF
        ("bitwise_or_r1", bitwise_or_r1, "mn_g1(store, 5) == 0xFFFF"),
        // 0xAAAA ^ 0x5555 = 0xFFFF
        (
            "bitwise_xor_r1",
            bitwise_xor_r1,
            "mn_g1(store, 5) == 0xFFFF",
        ),
        // f64 generic ops (results are doubles; compare via as_f64(mn_g4(store, base)))
        ("fadd", fadd, "fabs(as_f64(mn_g4(store, 8)) - 4.0) < 1e-12"),
        (
            "fsubtract",
            fsubtract,
            "fabs(as_f64(mn_g4(store, 8)) - 6.5) < 1e-12",
        ),
        (
            "fmultiply",
            fmultiply,
            "fabs(as_f64(mn_g4(store, 8)) - 12.0) < 1e-12",
        ),
        (
            "fdivide",
            fdivide,
            "fabs(as_f64(mn_g4(store, 8)) - 3.5) < 1e-12",
        ),
        (
            "fdivide_zero",
            fdivide_zero,
            "isinf(as_f64(mn_g4(store, 8))) && as_f64(mn_g4(store, 8)) > 0",
        ),
        // fadd_nan: IsFloat result is a double 1.0 (stored in R4)
        (
            "fadd_nan",
            fadd_nan,
            "fabs(as_f64(mn_g4(store, 12)) - 1.0) < 1e-12",
        ),
        // NaN-box ops (IsFloat/GetTag results are f64 stored in R4)
        (
            "is_float_real",
            is_float_real,
            "fabs(as_f64(mn_g4(store, 4)) - 1.0) < 1e-12",
        ),
        (
            "is_float_boxed",
            is_float_boxed,
            "fabs(as_f64(mn_g4(store, 8)) - 0.0) < 1e-12",
        ),
        (
            "get_tag",
            get_tag,
            "fabs(as_f64(mn_g4(store, 8)) - 5.0) < 1e-12",
        ),
        (
            "get_tag_float",
            get_tag_float,
            "fabs(as_f64(mn_g4(store, 4)) - 0.0) < 1e-12",
        ),
        // unbox_ptr: result is a double representing the pointer index (0xAB = 171)
        (
            "unbox_ptr",
            unbox_ptr,
            "fabs(as_f64(mn_g4(store, 8)) - 171.0) < 1e-12",
        ),
        (
            "box_ptr_tag7",
            box_ptr_tag7,
            "fabs(as_f64(mn_g4(store, 8)) - 7.0) < 1e-12",
        ),
        // R2 raw 32-bit integer ops: results via mn_g2(store, base).
        // 0xFFFF_FFFF as i32 = -1; read as (int32_t)mn_g2(store, 8).
        (
            "bitwise_or32",
            bitwise_or32,
            "(int32_t)mn_g2(store, 8) == -1",
        ),
        ("bitwise_and32", bitwise_and32, "mn_g2(store, 8) == 0x8800"),
        ("bitwise_xor32", bitwise_xor32, "mn_g2(store, 8) == 0xF0F0"),
        // ~0u32 = 0xFFFFFFFF; result at R2 base 4.
        (
            "bitwise_not32",
            bitwise_not32,
            "(int32_t)mn_g2(store, 4) == -1",
        ),
        ("shift_left32", shift_left32, "mn_g2(store, 8) == 65536"),
        // -4 >> 1 = -2; 0xFFFF_FFFC >> 1 = 0xFFFF_FFFE
        (
            "shift_right32",
            shift_right32,
            "(int32_t)mn_g2(store, 8) == -2",
        ),
        (
            "shift_right_unsigned32",
            shift_right_unsigned32,
            "mn_g2(store, 8) == 0x40000000",
        ),
        ("shift_mask32", shift_mask32, "mn_g2(store, 8) == 1"),
        // R2 raw: 0xFFFFFFFE + 3 = 0x00000001 (wraps)
        ("add32_raw", add32_raw, "mn_g2(store, 8) == 1"),
        // Move: verbatim copy, correct for all slot types.
        (
            "move_r4_integer",
            move_r4_integer,
            "fabs(as_f64(mn_g4(store, 4)) - 42.0) < 1e-12",
        ),
        (
            "move_r4_double",
            move_r4_double,
            "fabs(as_f64(mn_g4(store, 4)) - 3.14159265358979) < 1e-9",
        ),
        // GetTag of the NaN-box copy at R4 base 12 must still be 5
        (
            "move_r4_nanbox",
            move_r4_nanbox,
            "fabs(as_f64(mn_g4(store, 12)) - 5.0) < 1e-12",
        ),
        // R1 move: base 4 gets the value; base 5 (neighbour) must stay 0
        ("move_r1", move_r1, "mn_g1(store, 4) == 77 && store[5] == 0"),
        // R2 move: base 4 gets 0xDEAD_BEEF; base 6 (2 regs above) must stay 0
        (
            "move_r2",
            move_r2,
            "mn_g2(store, 4) == 0xDEADBEEF && store[6] == 0",
        ),
        // Spill round-trips
        (
            "spill_r4",
            spill_r4,
            "fabs(as_f64(mn_g4(store, 4)) - 12345.678) < 1e-6",
        ),
        ("spill_r1", spill_r1, "mn_g1(store, 2) == 99"),
        // Convert cases
        // R1→R2 zero-extend: 0xFFFF → 0x0000FFFF
        (
            "convert_r1_to_r2_zero",
            convert_r1_to_r2_zero,
            "mn_g2(store, 2) == 0x0000FFFF",
        ),
        // R1→R2 sign-extend: 0xFFFF (-1 i16) → 0xFFFFFFFF (-1 i32)
        (
            "convert_r1_to_r2_sign",
            convert_r1_to_r2_sign,
            "(int32_t)mn_g2(store, 2) == -1",
        ),
        // R2→R4 zero-extend: 0xFFFFFFFF → 0x00000000FFFFFFFF
        (
            "convert_r2_to_r4_zero",
            convert_r2_to_r4_zero,
            "mn_g4(store, 4) == UINT64_C(0x00000000FFFFFFFF)",
        ),
        // R2→R4 sign-extend: 0xFFFFFFFF (-1 i32) → 0xFFFFFFFFFFFFFFFF (-1 i64)
        (
            "convert_r2_to_r4_sign",
            convert_r2_to_r4_sign,
            "mn_g4(store, 4) == UINT64_C(0xFFFFFFFFFFFFFFFF)",
        ),
        // R4→R1 narrow: 0xDEADBEEF12345678 truncated to 16 bits = 0x5678
        (
            "convert_narrow_r4_to_r1",
            convert_narrow_r4_to_r1,
            "mn_g1(store, 8) == 0x5678",
        ),
        // R4→R2 narrow: 0xDEADBEEF12345678 truncated to 32 bits = 0x12345678
        (
            "convert_narrow_r4_to_r2",
            convert_narrow_r4_to_r2,
            "mn_g2(store, 4) == 0x12345678",
        ),
    ]
}

// ── Compiler / runner ─────────────────────────────────────────────────────────

/// Write the header and driver to a temp dir, compile, and run.
///
/// Returns `Ok(())` on success or `Err(String)` with a full diagnostic on failure.
fn compile_and_run(call_conv: CallConv) -> Result<(), String> {
    let header = generate_header();
    let cases = all_cases();
    let driver = build_driver(call_conv, &cases);

    let workdir = make_workdir();
    fs::write(workdir.join("minii.h"), &header).map_err(|e| format!("write header: {e}"))?;
    let driver_path = workdir.join("driver.c");
    fs::write(&driver_path, &driver).map_err(|e| format!("write driver: {e}"))?;
    let binary_path = workdir.join("driver");

    // Compile.
    let cc = host_cc();
    let compile = Command::new(&cc)
        .args(["-std=c99", "-Wall", "-Wextra", "-Wno-unused-parameter"])
        .arg("-I")
        .arg(&workdir)
        .arg(&driver_path)
        .arg("-o")
        .arg(&binary_path)
        .arg("-lm") // fabs / isinf / fmod / trunc on Linux (must follow source/object on GNU ld)
        .output()
        .map_err(|e| format!("launch {cc}: {e}"))?;

    if !compile.status.success() {
        let label = match call_conv {
            CallConv::Direct => "direct",
            CallConv::InlineWrapper => "inline-wrapper",
        };
        return Err(format!(
            "C compilation failed ({label}):\n\
             --- stderr ---\n{}\
             --- stdout ---\n{}\
             --- driver.c ---\n{driver}",
            String::from_utf8_lossy(&compile.stderr),
            String::from_utf8_lossy(&compile.stdout),
        ));
    }

    // Run and check exit code.
    let run = Command::new(&binary_path)
        .output()
        .map_err(|e| format!("run binary: {e}"))?;

    let exit = run.status.code().unwrap_or(-1);
    if exit != 0 {
        let label = match call_conv {
            CallConv::Direct => "direct",
            CallConv::InlineWrapper => "inline-wrapper",
        };
        return Err(format!(
            "C test binary exited {exit} ({label}):\n{}",
            String::from_utf8_lossy(&run.stdout),
        ));
    }

    Ok(())
}

// ── Tests ─────────────────────────────────────────────────────────────────────

/// End-to-end test: direct calling convention.
///
/// Calls `mn_interpret(store, regs, pc, hi_table)` with a stack-allocated `store`.
/// Verifies the exact arithmetic and semantic result of every opcode by
/// reading back from `store[]` after the call returns.
#[test]
fn e2e_direct() {
    if let Err(msg) = compile_and_run(CallConv::Direct) {
        panic!("{msg}");
    }
}

/// End-to-end test: inline-wrapper polyfill.
///
/// Exercises the documented pattern for callers that don't want to manage
/// store lifetime.  The same cases and checks are run; results are inspected
/// through the copied-out store array.
#[test]
fn e2e_inline_wrapper() {
    if let Err(msg) = compile_and_run(CallConv::InlineWrapper) {
        panic!("{msg}");
    }
}
