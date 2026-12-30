#![allow(unused)]
//! C code generator for MiniBC bytecode interpreters.
//!
//! # Generated interpreter model
//!
//! The generated C interpreter function maintains a single flat array of
//! `uint64_t` slots — one per register.  All operations read from and write
//! to this array.
//!
//! ## Function signature
//!
//! The store is always a **caller-supplied parameter**:
//!
//! ```c
//! static inline MnResult mn_interpret(uint64_t *store, void **regs, uint8_t *pc);
//! ```
//!
//! The caller is responsible for allocating and zeroing the array.  For
//! callers that want a self-contained call without managing store lifetime,
//! a thin wrapper suffices:
//!
//! ```c
//! static inline MnResult mn_interpret_inline(void **regs, uint8_t *pc) {
//!     uint64_t store[256] = {0};
//!     return mn_interpret(store, regs, pc);
//! }
//! ```
//!
//! ## Result type
//!
//! ```c
//! typedef struct MnResult { uint8_t *pc; } MnResult;
//! ```
//!
//! The function returns the program counter advanced past the `Exit` opcode.
//! The caller already holds a pointer to `store` and can read output values
//! directly after the call returns.
//!
//! # Quick start
//!
//! ```rust,ignore
//! use dreamcompiler_minibc::c_codegen::{CInterpreterCompiler, CCodegenConfig};
//! use dreamcompiler_minibc::MiniBc;
//!
//! let mut compiler = CInterpreterCompiler::with_config(CCodegenConfig::default());
//! compiler.add_opcode_enum::<MiniBc>();
//! println!("{}", compiler.generate());
//! ```
//!
//! See `examples/generate_minii.rs` for a complete runnable example.

#[cfg(feature = "alloc")]
use alloc::{
    boxed::Box,
    collections::BTreeSet,
    format,
    string::{String, ToString},
    vec::Vec,
};

// ── Configuration ──────────────────────────────────────────────────────────────

/// Configuration for the C code generator.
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

// ── COpcodeGen trait ────────────────────────────────────────────────────────────

/// Trait for generating C code for a single opcode.
///
/// Implementors define how each opcode reads its operands and what C statement
/// (or block) it executes.  The [`CInterpreterCompiler`] wraps these in the
/// interpreter loop, operand reads, and switch dispatch.
///
/// # Available C names inside `execution_code`
///
/// | Name | Type | Description |
/// |------|------|-------------|
/// | `store` | `uint64_t[]` or `uint64_t *` | Slot array |
/// | `regs`  | `void **` | Pointer register array |
/// | `pc`    | `uint8_t *` | Program counter (already past this opcode byte) |
/// | `a`, `b`, `c`, … | `uint32_t` | Decoded operand bytes (names from `operand_reads`) |
/// | `imm64` | `uint64_t` | 8-byte immediate (only when `operand_reads` returns `"u8[8]"`) |
pub trait COpcodeGen {
    /// The opcode byte used in the switch-case dispatch.
    fn opcode_value(&self) -> u8;

    /// The total number of bytes this instruction reads after the opcode byte.
    ///
    /// Used for documentation / tooling; the [`CInterpreterCompiler`] drives
    /// operand reading from [`operand_reads`](COpcodeGen::operand_reads).
    fn operand_count(&self) -> usize;

    /// The list of operands this instruction reads from the bytecode stream.
    ///
    /// Each entry is `(variable_name, type_hint)`.  The compiler reads each
    /// operand in order with `variable_name = *pc++;` **unless** `type_hint`
    /// is `"u8[8]"`, in which case it emits:
    ///
    /// ```c
    /// uint64_t imm64; memcpy(&imm64, pc, 8); pc += 8;
    /// ```
    ///
    /// The variable name for an 8-byte immediate should always be `"imm64"`.
    fn operand_reads(&self) -> Vec<(String, String)>;

    /// The C statement(s) to execute for this opcode.
    ///
    /// Multi-line strings are supported; each non-empty line is indented and
    /// emitted verbatim.  The string may contain `#if`/`#else`/`#endif`
    /// preprocessor directives for platform-conditional code.
    fn execution_code(&self, operands: &[(String, String)]) -> String;

    /// Optional C helper code emitted once before the function definition.
    ///
    /// Use this for `#define` macros, `typedef`s, or `static inline`
    /// helper functions your opcode needs.  The compiler deduplicates
    /// identical helper blocks so multiple opcodes can return the same string.
    fn helper_code(&self) -> String {
        String::new()
    }
}

// ── CInterpreterCompiler ────────────────────────────────────────────────────────

/// Generates a complete C interpreter from a list of [`COpcodeGen`] implementations.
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
    ///
    /// Tries every byte 0–255 and adds those for which the conversion succeeds.
    pub fn add_opcode_enum<T: COpcodeGen + TryFrom<u8> + 'static>(&mut self) -> &mut Self {
        for n in 0u8..=255 {
            if let Ok(opcode) = T::try_from(n) {
                self.opcodes.push(Box::new(opcode));
            }
        }
        self
    }

    // ── Private helpers ─────────────────────────────────────────────────────

    fn result_struct(&self) -> String {
        format!(
            "typedef struct {name} {{ uint8_t *pc; }} {name};",
            name = self.config.result_struct_name
        )
    }

    /// Emit the function signature with its opening brace.
    ///
    /// The store is always a `uint64_t *` parameter; callers that want a
    /// self-contained call can wrap this function trivially.
    fn function_header(&self) -> String {
        let name = &self.config.function_name;
        let ret = &self.config.result_struct_name;
        format!("static inline {ret} {name}(uint64_t *store, void **regs, uint8_t *pc) {{")
    }

    fn generate_switch_case(&self, opcode: &dyn COpcodeGen) -> String {
        let mut s = format!("    case 0x{:X}:\n", opcode.opcode_value());
        let operands = opcode.operand_reads();

        for (var, ty) in &operands {
            if ty == "u8[8]" {
                // Read 8 bytes into a uint64_t local via memcpy.
                // The variable is declared at this scope so execution_code
                // can reference it by name outside of any inner block.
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

    // ── Public API ──────────────────────────────────────────────────────────

    /// Generate the complete C interpreter header as a `String`.
    pub fn generate(&self) -> String {
        let mut out = String::new();

        // Standard headers (always needed).
        out.push_str("#include <stdint.h>\n");
        out.push_str("#include <string.h>\n");
        out.push('\n');

        // Result struct.
        out.push_str(&self.result_struct());
        out.push_str("\n\n");

        // Helper blocks — deduplicated by content.
        let mut seen: BTreeSet<String> = BTreeSet::new();
        for op in &self.opcodes {
            let h = op.helper_code();
            if !h.is_empty() && seen.insert(h.clone()) {
                out.push_str(&h);
                out.push('\n');
            }
        }

        // Function header: signature + opening brace.
        out.push_str(&self.function_header());
        out.push('\n');

        // Shared operand temporaries.
        out.push_str("  uint32_t a, b, c, tag;\n");

        // Interpreter loop.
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

        // Return: just the pc advanced past the Exit byte.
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

// ── SimpleOpcodeGen ─────────────────────────────────────────────────────────────

/// Convenience builder for quick one-off [`COpcodeGen`] implementations.
///
/// # Example
///
/// ```rust,ignore
/// use dreamcompiler_minibc::c_codegen::SimpleOpcodeGen;
///
/// let op = SimpleOpcodeGen::new(0x10)
///     .operand("a", "u8")
///     .operand("b", "u8")
///     .operand("c", "u8")
///     .code("store[c] = (uint8_t)store[a] + (uint8_t)store[b];");
/// ```
pub struct SimpleOpcodeGen {
    opcode: u8,
    operands: Vec<(String, String)>,
    code: String,
}

impl SimpleOpcodeGen {
    /// Create a new builder for the given opcode byte.
    pub fn new(opcode: u8) -> Self {
        Self {
            opcode,
            operands: Vec::new(),
            code: String::new(),
        }
    }

    /// Append an operand `(name, type_hint)`.
    pub fn operand(mut self, name: impl Into<String>, ty: impl Into<String>) -> Self {
        self.operands.push((name.into(), ty.into()));
        self
    }

    /// Set the execution C code.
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
        self.operands.iter().map(|(_, t)| if t == "u8[8]" { 8 } else { 1 }).sum()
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
                .code("store[c] = (uint8_t)store[a] + (uint8_t)store[b];"),
        ));
        let code = compiler.generate();
        assert!(code.contains("case 0x10:"), "missing switch case");
        assert!(
            code.contains("store[c] = (uint8_t)store[a] + (uint8_t)store[b];"),
            "missing body"
        );
    }

    #[test]
    fn generated_code_has_uint64_store_param() {
        let mut compiler = CInterpreterCompiler::new();
        compiler.add_opcode(Box::new(SimpleOpcodeGen::new(0x00).code("")));
        let code = compiler.generate();
        assert!(
            code.contains("uint64_t *store"),
            "store must be a uint64_t* parameter"
        );
        assert!(
            !code.contains("MN_STORE_PARAM"),
            "must not contain MN_STORE_PARAM preprocessor guard"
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
        use crate::MiniBc;
        let mut compiler = CInterpreterCompiler::new();
        // Add two NaN-box ops — both return the same NANBOX_HELPERS string.
        compiler.add_opcode(Box::new(MiniBc::BoxPtr));
        compiler.add_opcode(Box::new(MiniBc::UnboxPtr));
        let code = compiler.generate();
        // The sentinel macro should appear exactly once.
        let count = code.matches("MN_NAN_MASK").count();
        assert!(count >= 1, "helper not emitted");
        // If helpers were not deduplicated it would appear twice.
        let first = code.find("MN_NAN_MASK").unwrap();
        let last = code.rfind("MN_NAN_MASK").unwrap();
        // Both occurrences are in the same helper block definition, not two copies.
        // Count definition sites (lines containing `#define MN_NAN_MASK`).
        let define_count = code.matches("#define MN_NAN_MASK").count();
        assert_eq!(define_count, 1, "helper block duplicated");
    }

    #[test]
    fn imm64_operand_uses_memcpy() {
        use crate::MiniBc;
        let mut compiler = CInterpreterCompiler::new();
        compiler.add_opcode(Box::new(MiniBc::LoadConst64));
        let code = compiler.generate();
        assert!(
            code.contains("memcpy(&imm64"),
            "LoadConst64 must use memcpy for 8-byte immediate"
        );
        assert!(code.contains("pc += 8"), "LoadConst64 must advance pc by 8");
        // imm64 must be declared at case scope (not inside an inner block)
        // so that execution_code can reference it.
        assert!(
            code.contains("uint64_t imm64;"),
            "imm64 must be declared at case scope"
        );
    }
}
