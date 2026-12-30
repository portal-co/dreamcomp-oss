//! End-to-end C compilation tests for the global object-heap runtime
//! (`DREAMCOMP_HEAP_RT`, see `docs/object-model.md`).
//!
//! Each test emits `NANBOX_HELPERS` + `DREAMCOMP_HEAP_RT` plus a hand-written C
//! driver, compiles it with the host C compiler (`$CC` / `cc`), runs it, and
//! asserts exit code 0. The driver exercises the `__dreamcomp_obj_*` ABI:
//!   - alloc → write → read round-trip,
//!   - free → re-alloc of the same size class reuses the freed block.

use dreamcompiler_minibc_c_interp::{DREAMCOMP_HEAP_RT, NANBOX_HELPERS};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicU32, Ordering},
};

static COUNTER: AtomicU32 = AtomicU32::new(0);

fn make_workdir() -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let base = std::env::var("OUT_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| std::env::temp_dir());
    let dir = base.join(format!("heap_rt_ctest_{n}"));
    fs::create_dir_all(&dir).expect("create work dir");
    dir
}

fn host_cc() -> String {
    std::env::var("CC").unwrap_or_else(|_| "cc".into())
}

/// The C driver: builds the heap runtime header, then a `main` that checks
/// every behaviour. Each check `printf`s on failure and contributes to the
/// process exit code.
const DRIVER: &str = r#"
#include "heap_rt.h"
#include <stdio.h>

int main(void) {
    int fail = 0;

    /* ── alloc → write → read round-trip ───────────────────────────────── */
    uint64_t a = __dreamcomp_obj_alloc(4);
    if (mn_get_tag(a) != 3) { printf("FAIL: alloc not tag-3\n"); fail++; }
    /* Header (slot 0) must be zeroed on return. */
    if (__dreamcomp_obj_read(a, 0) != 0) { printf("FAIL: header not zeroed\n"); fail++; }
    __dreamcomp_obj_write(a, 1, UINT64_C(0x1122334455667788));
    __dreamcomp_obj_write(a, 2, UINT64_C(0xCAFEBABEDEADBEEF));
    if (__dreamcomp_obj_read(a, 1) != UINT64_C(0x1122334455667788)) {
        printf("FAIL: read slot 1 mismatch\n"); fail++;
    }
    if (__dreamcomp_obj_read(a, 2) != UINT64_C(0xCAFEBABEDEADBEEF)) {
        printf("FAIL: read slot 2 mismatch\n"); fail++;
    }

    /* ── two live objects are distinct ─────────────────────────────────── */
    uint64_t b = __dreamcomp_obj_alloc(4);
    if (mn_unbox_objref(a) == mn_unbox_objref(b)) {
        printf("FAIL: distinct allocs aliased\n"); fail++;
    }
    __dreamcomp_obj_write(b, 1, 0xBEEF);
    if (__dreamcomp_obj_read(a, 1) != UINT64_C(0x1122334455667788)) {
        printf("FAIL: b write corrupted a\n"); fail++;
    }

    /* ── free → re-alloc of same size class reuses the block ───────────── */
    /* Stamp n_slots into b's header (bits 47..32) so free() picks the class
     * for a 4-slot object — mirrors what the codegen header write will do. */
    __dreamcomp_obj_write(b, 0, ((uint64_t)4u << 32));
    uint64_t b_off = mn_unbox_objref(b);
    __dreamcomp_obj_free(b);
    uint64_t c = __dreamcomp_obj_alloc(4);
    if (mn_unbox_objref(c) != b_off) {
        printf("FAIL: freed 4-slot block not recycled (off c=%llu b=%llu)\n",
               (unsigned long long)mn_unbox_objref(c),
               (unsigned long long)b_off);
        fail++;
    }

    /* ── 9-slot tree-node size class round-trips ───────────────────────── */
    uint64_t node = __dreamcomp_obj_alloc(9);
    __dreamcomp_obj_write(node, 8, 0x99);
    if (__dreamcomp_obj_read(node, 8) != 0x99) { printf("FAIL: 9-slot rw\n"); fail++; }
    __dreamcomp_obj_write(node, 0, ((uint64_t)9u << 32));
    uint64_t node_off = mn_unbox_objref(node);
    __dreamcomp_obj_free(node);
    uint64_t node2 = __dreamcomp_obj_alloc(9);
    if (mn_unbox_objref(node2) != node_off) {
        printf("FAIL: freed 9-slot block not recycled\n"); fail++;
    }

    if (fail) printf("%d heap check(s) FAILED\n", fail);
    return fail > 127 ? 127 : fail;
}
"#;

fn compile_and_run() -> Result<(), String> {
    let mut header = String::new();
    header.push_str("#include <stdint.h>\n#include <string.h>\n");
    header.push_str(NANBOX_HELPERS);
    header.push_str(DREAMCOMP_HEAP_RT);

    let workdir = make_workdir();
    fs::write(workdir.join("heap_rt.h"), &header).map_err(|e| format!("write header: {e}"))?;
    let driver_path = workdir.join("driver.c");
    fs::write(&driver_path, DRIVER).map_err(|e| format!("write driver: {e}"))?;
    let binary_path = workdir.join("driver");

    let cc = host_cc();
    let compile = Command::new(&cc)
        .args(["-std=c99", "-Wall", "-Wextra", "-Wno-unused-parameter"])
        .arg("-I")
        .arg(&workdir)
        .arg(&driver_path)
        .arg("-o")
        .arg(&binary_path)
        .output()
        .map_err(|e| format!("launch {cc}: {e}"))?;

    if !compile.status.success() {
        return Err(format!(
            "C compilation failed:\n--- stderr ---\n{}--- header ---\n{header}",
            String::from_utf8_lossy(&compile.stderr),
        ));
    }

    let run = Command::new(&binary_path)
        .output()
        .map_err(|e| format!("run binary: {e}"))?;
    let exit = run.status.code().unwrap_or(-1);
    if exit != 0 {
        return Err(format!(
            "heap test binary exited {exit}:\n{}",
            String::from_utf8_lossy(&run.stdout),
        ));
    }
    Ok(())
}

/// Compile and run the heap-runtime driver, asserting every check passes.
#[test]
fn heap_runtime_alloc_write_read_free() {
    if let Err(msg) = compile_and_run() {
        panic!("{msg}");
    }
}
