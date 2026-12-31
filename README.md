# DreamComp OSS (`portal-co/dreamcomp-oss`)

Open-source client, post-quantum ecash, EVM permit, attestation/encryption primitives, and MiniBC runtime crates for DreamComp and [`jsaw`](https://github.com/portal-co/jsaw).

## Crates

| Crate | Path | Purpose |
| --- | --- | --- |
| `dreamcomp-ecash` | `crates/ecash/dreamcomp-ecash` | Post-quantum unlinkable ecash (`VOLE-ACT` variable-balance anonymous credit tokens & `PoMFRIT` blind-signed bearer coins via `vole-mole`), atomic `NullifierStore`, and scheme research catalog |
| `dreamcomp-evm-permits` | `crates/ecash/dreamcomp-evm-permits` | Ethereum (`1`) & Base (`8453`) `ERC-3009`, `Permit2` witness, `EIP-2612`, and `ERC-1271` PQ-ready smart-account permit builders/settlers |
| `dreamcomp-attest-core` | `crates/core/dreamcomp-attest-core` | ESM/Wasm module signatures (`Ed25519`, `SLH-DSA-SHAKE-128f`), exclusive capability ACLs, external code hashing, `AttestationProvider` / `AttestationVerifier` traits, request/result/payment schemas |
| `dreamcomp-crypto-transport` | `crates/core/dreamcomp-crypto-transport` | Hybrid `X25519` + `X-Wing` KEM + `HKDF-SHA256` + `ChaCha20-Poly1305` sealed enclave request/response transport |
| `dreamcomp-tee-gcp` | `crates/tee/dreamcomp-tee-gcp` | Tier 1 GCP Confidential Space OIDC/JWT attestation verifier (plus enclave socket provider) |
| `dreamcomp-tee-zk` | `crates/tee/dreamcomp-tee-zk` | Tier 2 cryptographic/ZK attestation seam |
| `dreamcomp-client` | `crates/client/dreamcomp-client` | Open-source client library (`VerifierRegistry`, `EcashWalletFile`, `mint_vole_act_with_permit`, `compile_paid_via_enclave`) |
| `dreamcomp-cli` | `crates/client/dreamcomp-cli` | CLI (`dreamcomp keygen`, `sign-module`, `hash-external`, `wallet`, `ecash-schemes`, `mint`, `compile`, `verify-artifact`) |
| `dreamcompiler-minibc` | `crates/helper/dreamcompiler-minibc` | MiniBC bytecode encoding/decoding, container format, and Rust interpreter (`interp` feature) |
| `dreamcompiler-minibc-c-interp` | `crates/helper/dreamcompiler-minibc-c-interp` | MiniBC C interpreter (`minii.h`) generator |
| `dreamcompiler-log` | `crates/helper/dreamcompiler-log` | Lightweight logging helper used by MiniBC C interp |

## Consuming from `jsaw`

```toml
dreamcompiler-minibc = { git = "https://github.com/portal-co/dreamcomp-oss.git", features = ["interp"] }
dreamcompiler-minibc-c-interp = { git = "https://github.com/portal-co/dreamcomp-oss.git" }
```

## Verification

```sh
cargo test --workspace
```
