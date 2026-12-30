//! MiniBC container format (plan `docs/incremental-recompilation-plan.md`
//! M5): a small header + function table wrapped around an otherwise
//! ordinary flat MiniBC byte stream, enabling **direct bytecode patches**
//! for incremental recompilation.
//!
//! # Layout
//!
//! ```text
//! offset  size  field
//! 0       4     magic "DMC1"
//! 4       4     format version (currently 1)
//! 8       4     table entry count N
//! 12      24*N  function table, one FnEntry per record:
//!               +0  u32  func_handle
//!               +4  u32  pc          (absolute byte offset of the segment)
//!               +8  u32  len         (live byte length of the segment)
//!               +12 u32  alloc_len   (reserved slot length, >= len)
//!               +16 u64  content_hash (opaque; caller-supplied)
//! 12+24*N ..    payload: concatenated function segments, then any
//!               appended (relocated) segments. Bytes vacated by a
//!               relocated segment are tombstoned (leftover space until a
//!               future compaction pass).
//! ```
//!
//! All payload pcs are **absolute** offsets into the full buffer (header
//! included): segments are encoded with
//! [`serialise_segments_at`](crate::ext_op::serialise_segments_at) seeded
//! at their final absolute base pc, so ext-op pc-relative encodings and
//! the 4-byte absolute call-slot fixups written by `patch_fixups` remain
//! valid no matter where a segment lands. The header is inert data to the
//! interpreter — `MiniInterp::run(&container.flatten(), entry)` treats pcs
//! as absolute indices already.
//!
//! # Patching
//!
//! [`Container::patch`] replaces one function's segment:
//! - **unchanged content hash** → [`PatchOutcome::Unchanged`], no-op.
//! - **new bytes fit the slot** (`alloc_len`) → [`PatchOutcome::InPlace`]:
//!   same base pc, tail padded, no other segment moves.
//! - **otherwise** → [`PatchOutcome::Appended`]: the new encoding lands at
//!   the end of the buffer and the table entry is re-pointed; the old
//!   bytes become tombstoned space.
//!
//! Because every cross-function reference resolves through absolute pcs
//! recorded in the table (call sites hold 4-byte absolute slots written by
//! `patch_fixups` — re-patched from the table after any relocation via
//! [`Container::entry_offset`]), an in-place patch disturbs nothing else.

use alloc::vec::Vec;

/// Container magic: "DMC1".
pub const MAGIC: [u8; 4] = *b"DMC1";
/// Current format version.
pub const VERSION: u32 = 1;
/// Header size before the table: magic + version + count.
pub const HEADER_LEN: u32 = 12;
/// Bytes per table entry.
pub const ENTRY_LEN: u32 = 24;

/// One function-table record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FnEntry {
    pub handle: u32,
    /// Absolute byte offset of this function's segment.
    pub pc: u32,
    /// Live byte length.
    pub len: u32,
    /// Reserved slot length (`>= len`); an in-place patch may grow into it.
    pub alloc_len: u32,
    /// Opaque caller-supplied content hash (e.g. the low 8 bytes of the
    /// incremental cache's sha3-256 item hash).
    pub content_hash: u64,
}

/// Outcome of [`Container::patch`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PatchOutcome {
    /// Content hash matched; nothing was done.
    Unchanged,
    /// New bytes fit the reserved slot; encoded at the same base pc.
    InPlace,
    /// New bytes didn't fit; encoded at the end of the buffer and the
    /// table re-pointed. The `u32` is the previous (now tombstoned) pc.
    Appended { tombstoned_pc: u32 },
}

/// Errors parsing a container.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContainerError {
    BadMagic,
    UnsupportedVersion(u32),
    Truncated,
    UnknownHandle(u32),
    /// A table entry's `[pc, pc+alloc_len)` range exceeds the buffer.
    SegmentOutOfBounds {
        handle: u32,
    },
}

/// A parsed or freshly-built container. `bytes` is the full buffer
/// (header + table + payload); `entries` mirrors the table in memory and
/// is re-serialized into `bytes` on every mutation.
#[derive(Clone, Debug)]
pub struct Container {
    bytes: Vec<u8>,
    entries: Vec<FnEntry>,
}

fn header_size(n: usize) -> u32 {
    HEADER_LEN + ENTRY_LEN * n as u32
}

impl Container {
    /// Build a container from `handles` and an encoder producing each
    /// function's segment bytes when told its absolute base pc (use
    /// [`serialise_segments_at`](crate::ext_op::serialise_segments_at)
    /// with that base). Each segment is given an `alloc_len` equal to its
    /// encoded length plus `slack` (room for future in-place growth).
    pub fn build(
        handles: &[(u32, u64)], // (handle, content_hash)
        slack: u32,
        mut encode: impl FnMut(u32 /*handle*/, u32 /*base_pc*/) -> Vec<u8>,
    ) -> Container {
        let mut entries: Vec<FnEntry> = Vec::with_capacity(handles.len());
        let mut pc = header_size(handles.len());
        for &(handle, content_hash) in handles {
            let bytes = encode(handle, pc);
            let len = bytes.len() as u32;
            entries.push(FnEntry {
                handle,
                pc,
                len,
                alloc_len: len + slack,
                content_hash,
            });
            pc += len + slack;
        }
        let mut c = Container {
            bytes: alloc::vec![0u8; pc as usize],
            entries,
        };
        // Fill payload (encode deterministically reproduces the same bytes
        // for the same base pc, so re-encode rather than threading the
        // first pass's buffers through).
        for i in 0..c.entries.len() {
            let e = c.entries[i];
            let bytes = encode(e.handle, e.pc);
            debug_assert_eq!(bytes.len() as u32, e.len);
            c.bytes[e.pc as usize..e.pc as usize + bytes.len()].copy_from_slice(&bytes);
        }
        c.rewrite_header();
        c
    }

    /// Parse a container from a full buffer.
    pub fn parse(bytes: Vec<u8>) -> Result<Container, ContainerError> {
        if bytes.len() < HEADER_LEN as usize {
            return Err(ContainerError::Truncated);
        }
        if bytes[0..4] != MAGIC {
            return Err(ContainerError::BadMagic);
        }
        let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        if version != VERSION {
            return Err(ContainerError::UnsupportedVersion(version));
        }
        let n = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let table_end = header_size(n) as usize;
        if bytes.len() < table_end {
            return Err(ContainerError::Truncated);
        }
        let mut entries = Vec::with_capacity(n);
        for i in 0..n {
            let base = HEADER_LEN as usize + i * ENTRY_LEN as usize;
            let e = &bytes[base..base + ENTRY_LEN as usize];
            let entry = FnEntry {
                handle: u32::from_le_bytes(e[0..4].try_into().unwrap()),
                pc: u32::from_le_bytes(e[4..8].try_into().unwrap()),
                len: u32::from_le_bytes(e[8..12].try_into().unwrap()),
                alloc_len: u32::from_le_bytes(e[12..16].try_into().unwrap()),
                content_hash: u64::from_le_bytes(e[16..24].try_into().unwrap()),
            };
            let end = entry.pc as usize + entry.alloc_len as usize;
            if end > bytes.len() || entry.len > entry.alloc_len {
                return Err(ContainerError::SegmentOutOfBounds {
                    handle: entry.handle,
                });
            }
            entries.push(entry);
        }
        Ok(Container { bytes, entries })
    }

    /// Serialize header + table into the front of `self.bytes`.
    fn rewrite_header(&mut self) {
        let n = self.entries.len();
        self.bytes[0..4].copy_from_slice(&MAGIC);
        self.bytes[4..8].copy_from_slice(&VERSION.to_le_bytes());
        self.bytes[8..12].copy_from_slice(&(n as u32).to_le_bytes());
        for (i, e) in self.entries.iter().enumerate() {
            let base = HEADER_LEN as usize + i * ENTRY_LEN as usize;
            self.bytes[base..base + 4].copy_from_slice(&e.handle.to_le_bytes());
            self.bytes[base + 4..base + 8].copy_from_slice(&e.pc.to_le_bytes());
            self.bytes[base + 8..base + 12].copy_from_slice(&e.len.to_le_bytes());
            self.bytes[base + 12..base + 16].copy_from_slice(&e.alloc_len.to_le_bytes());
            self.bytes[base + 16..base + 24].copy_from_slice(&e.content_hash.to_le_bytes());
        }
    }

    /// The full buffer (header + table + payload), ready for
    /// `MiniInterp::run(bytes, entry_offset)`.
    pub fn flatten(&self) -> &[u8] {
        &self.bytes
    }

    /// Consume and return the full buffer.
    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }

    /// Absolute entry offset of `handle` (the `pc` interpreters start at).
    pub fn entry_offset(&self, handle: u32) -> Option<u32> {
        self.entries
            .iter()
            .find(|e| e.handle == handle)
            .map(|e| e.pc)
    }

    pub fn entries(&self) -> &[FnEntry] {
        &self.entries
    }

    /// One function's live segment bytes.
    pub fn segment(&self, handle: u32) -> Option<&[u8]> {
        let e = self.entries.iter().find(|e| e.handle == handle)?;
        Some(&self.bytes[e.pc as usize..(e.pc + e.len) as usize])
    }

    /// Write `val` (8 bytes LE) at absolute `offset` — for deferred
    /// cross-chunk call-site fixups after a patch/relocate (plan N6):
    /// call-slot immediates encode the callee's absolute address, which a
    /// relocation changes; the caller's global fixup pass rewrites them.
    /// Panics if the write would land outside the payload (in the header/
    /// table or past the buffer) — fixup sites must always be in-segment.
    pub fn write_u64_le_at(&mut self, offset: usize, val: u64) {
        let start = header_size(self.entries.len()) as usize;
        assert!(offset >= start, "fixup write into the container header");
        assert!(offset + 8 <= self.bytes.len(), "fixup write out of bounds");
        self.bytes[offset..offset + 8].copy_from_slice(&val.to_le_bytes());
    }

    /// Direct-patch one function's segment (plan M5). `encode` is called
    /// with the base pc the new bytes must be valid at — the existing slot
    /// for an in-place patch, the buffer end for a relocation.
    pub fn patch(
        &mut self,
        handle: u32,
        content_hash: u64,
        mut encode: impl FnMut(u32 /*base_pc*/) -> Vec<u8>,
    ) -> Result<PatchOutcome, ContainerError> {
        let idx = self
            .entries
            .iter()
            .position(|e| e.handle == handle)
            .ok_or(ContainerError::UnknownHandle(handle))?;
        let entry = self.entries[idx];
        if entry.content_hash == content_hash {
            return Ok(PatchOutcome::Unchanged);
        }
        // Try in place first: encode against the existing base pc.
        let bytes = encode(entry.pc);
        if bytes.len() as u32 <= entry.alloc_len {
            let start = entry.pc as usize;
            self.bytes[start..start + bytes.len()].copy_from_slice(&bytes);
            // Pad the slot tail (inert; execution never passes len).
            for b in &mut self.bytes[start + bytes.len()..start + entry.alloc_len as usize] {
                *b = 0;
            }
            self.entries[idx].len = bytes.len() as u32;
            self.entries[idx].content_hash = content_hash;
            self.rewrite_header();
            return Ok(PatchOutcome::InPlace);
        }
        // Relocate: encode at the buffer end and re-point the table.
        let new_pc = self.bytes.len() as u32;
        let bytes = encode(new_pc);
        let len = bytes.len() as u32;
        self.bytes.extend_from_slice(&bytes);
        self.entries[idx].pc = new_pc;
        self.entries[idx].len = len;
        self.entries[idx].alloc_len = len;
        self.entries[idx].content_hash = content_hash;
        self.rewrite_header();
        Ok(PatchOutcome::Appended {
            tombstoned_pc: entry.pc,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A trivial deterministic "encoder" for tests: emits `len` bytes
    /// derived from the handle and base pc (so pc-dependence is visible —
    /// relocating a segment changes its bytes, like real ext-op encoding).
    fn fake_encode(len: usize) -> impl FnMut(u32, u32) -> Vec<u8> {
        move |handle, base_pc| {
            (0..len)
                .map(|i| (handle as u8) ^ ((base_pc as usize + i) & 0xFF) as u8)
                .collect()
        }
    }

    fn patch_encode(handle: u32, len: usize) -> impl FnMut(u32) -> Vec<u8> {
        move |base_pc| fake_encode(len)(handle, base_pc)
    }

    #[test]
    fn build_parse_roundtrip() {
        let handles = [(1u32, 0xAAu64), (2, 0xBB)];
        let c = Container::build(&handles, 8, fake_encode(16));
        assert_eq!(c.entries().len(), 2);
        let e1 = c.entries()[0];
        assert_eq!(e1.pc, header_size(2));
        assert_eq!(e1.len, 16);
        assert_eq!(e1.alloc_len, 24);
        assert_eq!(c.entry_offset(2), Some(e1.pc + 24));
        assert_eq!(c.segment(1).unwrap().len(), 16);

        let parsed = Container::parse(c.flatten().to_vec()).unwrap();
        assert_eq!(parsed.entries(), c.entries());
        assert_eq!(parsed.flatten(), c.flatten());
    }

    #[test]
    fn parse_rejects_garbage() {
        assert_eq!(
            Container::parse(alloc::vec![]).unwrap_err(),
            ContainerError::Truncated
        );
        let mut bad = alloc::vec![0u8; 64];
        bad[0..4].copy_from_slice(b"XXXX");
        assert_eq!(
            Container::parse(bad.clone()).unwrap_err(),
            ContainerError::BadMagic
        );
        bad[0..4].copy_from_slice(&MAGIC);
        bad[4..8].copy_from_slice(&99u32.to_le_bytes());
        assert_eq!(
            Container::parse(bad).unwrap_err(),
            ContainerError::UnsupportedVersion(99)
        );
    }

    #[test]
    fn patch_unchanged_is_noop() {
        let c0 = Container::build(&[(1, 0xAA)], 8, fake_encode(16));
        let mut c = c0.clone();
        assert_eq!(
            c.patch(1, 0xAA, patch_encode(1, 32)),
            Ok(PatchOutcome::Unchanged)
        );
        assert_eq!(c.flatten(), c0.flatten());
    }

    #[test]
    fn patch_in_place_when_fitting() {
        let mut c = Container::build(&[(1, 0xAA), (2, 0xBB)], 16, fake_encode(16));
        let e2_before = c.entries()[1];
        // Grow function 1 within its slack: 16 → 24 (alloc 32).
        let outcome = c.patch(1, 0xCC, patch_encode(1, 24)).unwrap();
        assert_eq!(outcome, PatchOutcome::InPlace);
        let e1 = c.entries()[0];
        assert_eq!(e1.len, 24);
        assert_eq!(e1.pc, header_size(2), "in-place patch keeps the base pc");
        assert_eq!(
            c.entries()[1],
            e2_before,
            "in-place patch must not disturb other entries"
        );
        // And the container still parses.
        Container::parse(c.flatten().to_vec()).unwrap();
    }

    #[test]
    fn patch_appends_when_too_big() {
        let mut c = Container::build(&[(1, 0xAA), (2, 0xBB)], 4, fake_encode(16));
        let old_pc = c.entries()[0].pc;
        let old_len = c.flatten().len();
        // 32 > alloc_len (16 + 4 = 20): must relocate.
        let outcome = c.patch(1, 0xCC, patch_encode(1, 32)).unwrap();
        assert_eq!(
            outcome,
            PatchOutcome::Appended {
                tombstoned_pc: old_pc
            }
        );
        let e1 = c.entries()[0];
        assert_eq!(e1.pc as usize, old_len, "relocated to the buffer end");
        assert_eq!(e1.len, 32);
        assert_eq!(c.entry_offset(1), Some(e1.pc));
        // The re-encoded segment is pc-dependent: bytes at the new base
        // must match a fresh encode at that base.
        assert_eq!(c.segment(1).unwrap(), &fake_encode(32)(1, e1.pc)[..]);
        Container::parse(c.flatten().to_vec()).unwrap();
    }

    #[test]
    fn patch_unknown_handle() {
        let mut c = Container::build(&[(1, 0xAA)], 0, fake_encode(4));
        assert_eq!(
            c.patch(9, 0x00, patch_encode(9, 4)),
            Err(ContainerError::UnknownHandle(9))
        );
    }
}
