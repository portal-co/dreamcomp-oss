//! Open-source post-quantum unlinkable ecash & anonymous credit tokens for DreamComp.
//!
//! Provides:
//! - Scheme-agnostic traits & envelopes (`EcashSchemeId`, `EcashKeysetInfo`,
//!   `NullifierStore`, `InMemoryNullifierStore`, `FileNullifierStore`)
//! - **VOLE-ACT** (`VoleActMint`, `VoleActWallet`, `VoleActVerifier`) — stateful
//!   variable-balance (`u64`) anonymous credit tokens with 1-round proof-free
//!   issuance (`32 B` req / `143 B` resp) and exact metered spends with unlinkable
//!   change refunds inside a single RPC round-trip (`13.7 KB` spend / `143 B` refund).
//! - **PoMFRIT** (`PomfritMint`, `PomfritWallet`, `PomfritVerifier`) — stateless
//!   fixed-denomination post-quantum blind signatures (`45 B` req / `119 B` resp /
//!   `5,611 B` bearer coin) ideal for worker delegation and single-shot vouchers.
//! - **Research catalog** (`research`) — scheme profiles comparing quantum-safe
//!   blind/anonymous credential constructions (VOLE-ACT, PoMFRIT, BRaccoon/BLNS23,
//!   hash-based blind signatures) and live runtime/wire benchmarks.

use std::collections::BTreeSet;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use rand::Rng as _;
use serde::{Deserialize, Serialize};
use sha3::{Digest, Sha3_256};
use thiserror::Error;

pub use vole_mole::{act, blind_sign};

pub const ECASH_CONTEXT_DOMAIN: &[u8] = b"dreamcomp-ecash-ctx-v1\0";
pub const ECASH_SPEND_CHALLENGE_DOMAIN: &[u8] = b"dreamcomp-ecash-spend-v1\0";

#[derive(Debug, Error)]
pub enum EcashError {
    #[error("vole-mole act error: {0}")]
    Act(#[from] act::Error),

    #[error("vole-mole blind_sign error: {0}")]
    BlindSign(#[from] blind_sign::Error),

    #[error("base64 decode error: {0}")]
    Base64(#[from] base64::DecodeError),

    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("invalid key material length: expected {expected}, got {actual}")]
    InvalidKeyLength { expected: usize, actual: usize },

    #[error("keyset mismatch: expected {expected}, got {actual}")]
    KeysetMismatch { expected: String, actual: String },

    #[error("spend amount must be greater than zero")]
    ZeroSpendRejected,

    #[error("underpayment: required {required} units, spent {spent} units")]
    InsufficientPayment { required: u64, spent: u64 },

    #[error("double-spend detected: nullifier {0} already spent")]
    DoubleSpend(String),

    #[error("invalid coin denomination: expected {expected}, got {actual}")]
    WrongDenomination { expected: u64, actual: u64 },

    #[error("unsupported scheme: {0:?}")]
    UnsupportedScheme(EcashSchemeId),

    #[error("malformed ecash payload: {0}")]
    Malformed(String),
}

/// Versioned ecash cryptographic scheme identifier for PQ algorithm agility.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EcashSchemeId {
    /// Cloudflare MOLE VOLE-ACT (UOV + VOLEitH Keccak-p[800,12] / FAEST-EM-128f).
    VoleActV1,
    /// Cloudflare MOLE PoMFRIT (UOV + VOLEitH FAEST-EM-128f blind signature).
    VolePomfritV1,
    /// Reserved slot for future symmetric hash-based / lattice blind schemes.
    ExperimentalHashBlindV1,
}

/// Public keyset descriptor published by an attested Mint.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EcashKeysetInfo {
    /// Deterministic short keyset ID (`hex(SHA3-256("dreamcomp-keyset-v1\0" || scheme || ctx_cred || vk)[..16])`).
    pub keyset_id: String,
    pub scheme: EcashSchemeId,
    /// 32-byte application credential context (`ctx_cred`), hex-encoded.
    pub ctx_cred_hex: String,
    /// Settlement unit label (e.g. `"usdc_micro"` = 10^-6 USDC).
    pub unit_asset: String,
    pub unit_decimals: u8,
    /// Base64url-encoded 46,591-byte UOV verification key.
    pub verify_key_b64: String,
    /// Optional fixed denomination for `VolePomfritV1` (`None` for variable-balance `VoleActV1`).
    pub fixed_denomination: Option<u64>,
    /// Optional UNIX expiry timestamp (0 = no expiry).
    pub expires_at: u64,
}

impl EcashKeysetInfo {
    pub fn derive_keyset_id(scheme: EcashSchemeId, ctx_cred: &[u8; 32], vk_bytes: &[u8]) -> String {
        let mut h = Sha3_256::new();
        h.update(b"dreamcomp-keyset-v1\0");
        h.update(serde_json::to_vec(&scheme).unwrap_or_default());
        h.update(ctx_cred);
        h.update(vk_bytes);
        hex::encode(&h.finalize()[..16])
    }

    pub fn ctx_cred(&self) -> Result<[u8; 32], EcashError> {
        let raw = hex::decode(&self.ctx_cred_hex)
            .map_err(|e| EcashError::Malformed(format!("invalid ctx_cred hex: {e}")))?;
        raw.try_into()
            .map_err(|v: Vec<u8>| EcashError::InvalidKeyLength {
                expected: 32,
                actual: v.len(),
            })
    }

    pub fn decode_act_vk(&self) -> Result<act::VerifyKey, EcashError> {
        if self.scheme != EcashSchemeId::VoleActV1 {
            return Err(EcashError::UnsupportedScheme(self.scheme));
        }
        let raw = URL_SAFE_NO_PAD.decode(&self.verify_key_b64)?;
        let arr: [u8; act::VERIFY_KEY_BYTES] =
            raw.try_into()
                .map_err(|v: Vec<u8>| EcashError::InvalidKeyLength {
                    expected: act::VERIFY_KEY_BYTES,
                    actual: v.len(),
                })?;
        Ok(act::VerifyKey::new(&arr))
    }

    pub fn decode_pomfrit_vk(&self) -> Result<blind_sign::VerifyKey, EcashError> {
        if self.scheme != EcashSchemeId::VolePomfritV1 {
            return Err(EcashError::UnsupportedScheme(self.scheme));
        }
        let raw = URL_SAFE_NO_PAD.decode(&self.verify_key_b64)?;
        let arr: [u8; blind_sign::VERIFY_KEY_BYTES] =
            raw.try_into()
                .map_err(|v: Vec<u8>| EcashError::InvalidKeyLength {
                    expected: blind_sign::VERIFY_KEY_BYTES,
                    actual: v.len(),
                })?;
        Ok(blind_sign::VerifyKey::new(&arr))
    }
}

/// Derive a domain-separated 32-byte `ctx_cred` binding chain, asset, keyset epoch, and scheme.
pub fn derive_ctx_cred(
    chain_id: u64,
    asset_contract_hex: &str,
    epoch_label: &str,
    scheme: EcashSchemeId,
) -> [u8; 32] {
    let mut h = Sha3_256::new();
    h.update(ECASH_CONTEXT_DOMAIN);
    h.update(chain_id.to_le_bytes());
    h.update(b"\0");
    h.update(asset_contract_hex.to_ascii_lowercase().as_bytes());
    h.update(b"\0");
    h.update(epoch_label.as_bytes());
    h.update(b"\0");
    h.update(serde_json::to_vec(&scheme).unwrap_or_default());
    h.finalize().into()
}

/// Derive a 32-byte `challenge_digest` binding an ecash spend to an enclave session and request.
pub fn compute_spend_challenge_digest(
    enclave_binding_digest: &str,
    request_digest: &[u8; 32],
) -> [u8; 32] {
    let mut h = Sha3_256::new();
    h.update(ECASH_SPEND_CHALLENGE_DOMAIN);
    h.update(enclave_binding_digest.as_bytes());
    h.update(b"\0");
    h.update(request_digest);
    h.finalize().into()
}

/// Atomic double-spend nullifier / serial registry.
pub trait NullifierStore: Send + Sync {
    /// Atomically checks whether `(keyset_id, nullifier_hex)` has been seen; if not, records it.
    fn check_and_mark_spent(&self, keyset_id: &str, nullifier_hex: &str) -> Result<(), EcashError>;

    /// Non-mutating check for diagnostics/tests.
    fn is_spent(&self, keyset_id: &str, nullifier_hex: &str) -> bool;
}

/// Thread-safe in-memory nullifier store (for tests and ephemeral enclaves).
#[derive(Default)]
pub struct InMemoryNullifierStore {
    seen: Mutex<BTreeSet<String>>,
}

impl InMemoryNullifierStore {
    pub fn new() -> Self {
        Self::default()
    }

    fn key(keyset_id: &str, nullifier_hex: &str) -> String {
        format!("{keyset_id}:{nullifier_hex}")
    }
}

impl NullifierStore for InMemoryNullifierStore {
    fn check_and_mark_spent(&self, keyset_id: &str, nullifier_hex: &str) -> Result<(), EcashError> {
        let mut guard = self.seen.lock().expect("nullifier mutex poisoned");
        let k = Self::key(keyset_id, nullifier_hex);
        if !guard.insert(k) {
            return Err(EcashError::DoubleSpend(nullifier_hex.to_owned()));
        }
        Ok(())
    }

    fn is_spent(&self, keyset_id: &str, nullifier_hex: &str) -> bool {
        let guard = self.seen.lock().expect("nullifier mutex poisoned");
        guard.contains(&Self::key(keyset_id, nullifier_hex))
    }
}

/// Crash-safe append-only file-backed nullifier store (`fsync` on every mark).
pub struct FileNullifierStore {
    inner: Mutex<FileNullifierInner>,
}

struct FileNullifierInner {
    path: PathBuf,
    seen: BTreeSet<String>,
}

impl FileNullifierStore {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, EcashError> {
        let path = path.as_ref().to_path_buf();
        let mut seen = BTreeSet::new();
        if path.exists() {
            let f = File::open(&path)?;
            for line in BufReader::new(f).lines() {
                let l = line?;
                let trimmed = l.trim();
                if !trimmed.is_empty() {
                    seen.insert(trimmed.to_owned());
                }
            }
        }
        Ok(Self {
            inner: Mutex::new(FileNullifierInner { path, seen }),
        })
    }
}

impl NullifierStore for FileNullifierStore {
    fn check_and_mark_spent(&self, keyset_id: &str, nullifier_hex: &str) -> Result<(), EcashError> {
        let mut guard = self.inner.lock().expect("file nullifier mutex poisoned");
        let entry = format!("{keyset_id}:{nullifier_hex}");
        if guard.seen.contains(&entry) {
            return Err(EcashError::DoubleSpend(nullifier_hex.to_owned()));
        }
        if let Some(parent) = guard.path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&guard.path)?;
        writeln!(f, "{entry}")?;
        f.sync_all()?;
        guard.seen.insert(entry);
        Ok(())
    }

    fn is_spent(&self, keyset_id: &str, nullifier_hex: &str) -> bool {
        let guard = self.inner.lock().expect("file nullifier mutex poisoned");
        guard.seen.contains(&format!("{keyset_id}:{nullifier_hex}"))
    }
}

// ============================================================================
// Wire Envelopes (Scheme-Agile)
// ============================================================================

/// Blinded issuance request sent to the Mint after permit verification.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "scheme", rename_all = "snake_case")]
pub enum EcashMintRequest {
    VoleActV1 {
        keyset_id: String,
        /// 32-byte commitment `c` encoded with base64url.
        commitment_b64: String,
    },
    VolePomfritV1 {
        keyset_id: String,
        /// List of 45-byte PoMFRIT blinded issue requests encoded with base64url.
        requests_b64: Vec<String>,
    },
}

impl EcashMintRequest {
    pub fn keyset_id(&self) -> &str {
        match self {
            Self::VoleActV1 { keyset_id, .. } | Self::VolePomfritV1 { keyset_id, .. } => keyset_id,
        }
    }

    /// Canonical SHA3-256 commitment digest bound into EVM permits (`Permit2` witness / `ERC-3009` nonce).
    pub fn commitment_digest(&self) -> [u8; 32] {
        let mut h = Sha3_256::new();
        h.update(b"dreamcomp-mint-commitment-v1\0");
        match self {
            Self::VoleActV1 {
                keyset_id,
                commitment_b64,
            } => {
                h.update(b"vole_act_v1\0");
                h.update(keyset_id.as_bytes());
                h.update(b"\0");
                h.update(commitment_b64.as_bytes());
            }
            Self::VolePomfritV1 {
                keyset_id,
                requests_b64,
            } => {
                h.update(b"vole_pomfrit_v1\0");
                h.update(keyset_id.as_bytes());
                for r in requests_b64 {
                    h.update(b"\0");
                    h.update(r.as_bytes());
                }
            }
        }
        h.finalize().into()
    }
}

/// Blinded response returned by the Mint upon permit settlement.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "scheme", rename_all = "snake_case")]
pub enum EcashMintResponse {
    VoleActV1 {
        keyset_id: String,
        credited_units: u64,
        /// 143-byte `act::IssueResponse` encoded with base64url.
        response_b64: String,
    },
    VolePomfritV1 {
        keyset_id: String,
        denomination: u64,
        /// List of 112-byte `blind_sign::IssueResponse`s encoded with base64url.
        responses_b64: Vec<String>,
    },
}

/// Payment attached to a `CompileSealed` TEE request.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "scheme", rename_all = "snake_case")]
pub enum EcashSpendAttachment {
    VoleActV1 {
        keyset_id: String,
        /// Exact amount deducted from client credential (`d` in VOLE-ACT; must cover `required_units`).
        spend_units: u64,
        /// ~13.7 KB `act::spend_request` bytes encoded with base64url.
        spend_request_b64: String,
    },
    VolePomfritV1 {
        keyset_id: String,
        /// One or more fixed-denomination bearer coins covering `required_units`.
        coins: Vec<PomfritCoinPayload>,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PomfritCoinPayload {
    /// 32-byte random serial/message (base64url).
    pub serial_b64: String,
    /// 5,611-byte PoMFRIT blind signature (base64url).
    pub signature_b64: String,
}

/// Receipt & unlinkable refund returned inside the encrypted `CompileResult`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EcashSpendReceipt {
    pub keyset_id: String,
    pub charged_units: u64,
    pub refunded_units: u64,
    /// Nullifier(s) or coin serial(s) recorded by the TEE.
    pub nullifiers_hex: Vec<String>,
    /// 143-byte `act::SpendResponse` for `VoleActV1` (base64url); `None` for bearer `PoMFRIT` coins.
    pub vole_act_refund_b64: Option<String>,
}

// ============================================================================
// Adapter Bridging rand 0.10 (crate) and rand_core 0.10 (vole-mole)
// ============================================================================

/// Bridges workspace `rand::rng()` (or any `rand::CryptoRng`) directly when `vole-mole`
/// expects `vole_mole`'s `rand_core::CryptoRng` (both are `rand_core 0.10.1`, but wrapping
/// explicitly guards against duplicate versions in workspace lockfiles).
pub struct OsCryptoRng;

impl vole_mole_rand_core::TryRng for OsCryptoRng {
    type Error = core::convert::Infallible;

    fn try_next_u32(&mut self) -> Result<u32, Self::Error> {
        Ok(rand::rng().next_u32())
    }

    fn try_next_u64(&mut self) -> Result<u64, Self::Error> {
        Ok(rand::rng().next_u64())
    }

    fn try_fill_bytes(&mut self, dst: &mut [u8]) -> Result<(), Self::Error> {
        rand::rng().fill_bytes(dst);
        Ok(())
    }
}

impl vole_mole_rand_core::TryCryptoRng for OsCryptoRng {}

// Re-export rand_core used by vole-mole through a helper check
mod vole_mole_rand_core {
    pub use rand::rand_core::{TryCryptoRng, TryRng};
}

// ============================================================================
// Scheme A: VOLE-ACT (Anonymous Credit Token — Variable Metered Balance)
// ============================================================================

pub struct VoleActMint {
    sk: act::IssueKey,
    info: EcashKeysetInfo,
    ctx_cred: [u8; 32],
}

impl VoleActMint {
    pub fn generate(
        chain_id: u64,
        asset_contract_hex: &str,
        epoch_label: &str,
        unit_asset: impl Into<String>,
        unit_decimals: u8,
        expires_at: u64,
    ) -> Self {
        let mut sk_bytes = [0u8; act::ISSUE_KEY_BYTES];
        rand::rng().fill_bytes(&mut sk_bytes);
        Self::from_secret_bytes(
            &sk_bytes,
            chain_id,
            asset_contract_hex,
            epoch_label,
            unit_asset,
            unit_decimals,
            expires_at,
        )
    }

    pub fn from_secret_bytes(
        sk_bytes: &[u8; act::ISSUE_KEY_BYTES],
        chain_id: u64,
        asset_contract_hex: &str,
        epoch_label: &str,
        unit_asset: impl Into<String>,
        unit_decimals: u8,
        expires_at: u64,
    ) -> Self {
        let sk = act::IssueKey::new(sk_bytes);
        let ctx_cred = derive_ctx_cred(
            chain_id,
            asset_contract_hex,
            epoch_label,
            EcashSchemeId::VoleActV1,
        );
        let vk_bytes = sk.verify_key().as_bytes();
        let keyset_id =
            EcashKeysetInfo::derive_keyset_id(EcashSchemeId::VoleActV1, &ctx_cred, vk_bytes);
        let info = EcashKeysetInfo {
            keyset_id,
            scheme: EcashSchemeId::VoleActV1,
            ctx_cred_hex: hex::encode(ctx_cred),
            unit_asset: unit_asset.into(),
            unit_decimals,
            verify_key_b64: URL_SAFE_NO_PAD.encode(vk_bytes),
            fixed_denomination: None,
            expires_at,
        };
        Self { sk, info, ctx_cred }
    }

    pub fn info(&self) -> &EcashKeysetInfo {
        &self.info
    }

    pub fn verify_key(&self) -> &act::VerifyKey {
        self.sk.verify_key()
    }

    pub fn ctx_cred(&self) -> &[u8; 32] {
        &self.ctx_cred
    }

    pub fn issue(
        &self,
        req: &EcashMintRequest,
        initial_balance: u64,
    ) -> Result<EcashMintResponse, EcashError> {
        let EcashMintRequest::VoleActV1 {
            keyset_id,
            commitment_b64,
        } = req
        else {
            return Err(EcashError::UnsupportedScheme(EcashSchemeId::VolePomfritV1));
        };
        if keyset_id != &self.info.keyset_id {
            return Err(EcashError::KeysetMismatch {
                expected: self.info.keyset_id.clone(),
                actual: keyset_id.clone(),
            });
        }
        let commitment = URL_SAFE_NO_PAD.decode(commitment_b64)?;
        let resp = act::issue_response(
            &self.sk,
            &commitment,
            &self.ctx_cred,
            initial_balance,
            &mut OsCryptoRng,
        )?;
        Ok(EcashMintResponse::VoleActV1 {
            keyset_id: self.info.keyset_id.clone(),
            credited_units: initial_balance,
            response_b64: URL_SAFE_NO_PAD.encode(resp),
        })
    }

    /// Verify a `VOLE-ACT` spend proof, enforce `spend_amount >= required_units`,
    /// atomically record its 24-byte nullifier in `store`, and issue the exact
    /// unlinkable change refund `(spend_amount - required_units)`.
    pub fn verify_and_settle_spend<S: NullifierStore + ?Sized>(
        &self,
        store: &S,
        attachment: &EcashSpendAttachment,
        required_units: u64,
        challenge_digest: &[u8; 32],
    ) -> Result<EcashSpendReceipt, EcashError> {
        let EcashSpendAttachment::VoleActV1 {
            keyset_id,
            spend_units,
            spend_request_b64,
        } = attachment
        else {
            return Err(EcashError::UnsupportedScheme(EcashSchemeId::VolePomfritV1));
        };
        if keyset_id != &self.info.keyset_id {
            return Err(EcashError::KeysetMismatch {
                expected: self.info.keyset_id.clone(),
                actual: keyset_id.clone(),
            });
        }
        if *spend_units == 0 {
            return Err(EcashError::ZeroSpendRejected);
        }
        let req_bytes = URL_SAFE_NO_PAD.decode(spend_request_b64)?;
        let pending_refund = act::verify_spend(
            self.sk.verify_key(),
            &req_bytes,
            &self.ctx_cred,
            challenge_digest,
        )?;
        let verified_spend = pending_refund.spend_amount();
        if verified_spend != *spend_units {
            return Err(EcashError::Malformed(format!(
                "declared spend_units {spend_units} != proven spend_amount {verified_spend}"
            )));
        }
        if verified_spend < required_units {
            return Err(EcashError::InsufficientPayment {
                required: required_units,
                spent: verified_spend,
            });
        }

        let nf_hex = hex::encode(pending_refund.nullifier());
        store.check_and_mark_spent(&self.info.keyset_id, &nf_hex)?;

        let refund_units = verified_spend - required_units;
        let refund_bytes = pending_refund.issue_refund(&self.sk, refund_units, &mut OsCryptoRng)?;

        Ok(EcashSpendReceipt {
            keyset_id: self.info.keyset_id.clone(),
            charged_units: required_units,
            refunded_units: refund_units,
            nullifiers_hex: vec![nf_hex],
            vole_act_refund_b64: Some(URL_SAFE_NO_PAD.encode(refund_bytes)),
        })
    }
}

/// Standalone verifier for `VOLE-ACT` proofs (can run without `IssueKey` if only verifying,
/// though `VoleActMint::verify_and_settle_spend` issues the change refund too).
pub fn verify_vole_act_spend_only<S: NullifierStore + ?Sized>(
    info: &EcashKeysetInfo,
    vk: &act::VerifyKey,
    store: &S,
    attachment: &EcashSpendAttachment,
    required_units: u64,
    challenge_digest: &[u8; 32],
) -> Result<act::PendingRefund, EcashError> {
    let EcashSpendAttachment::VoleActV1 {
        keyset_id,
        spend_units,
        spend_request_b64,
    } = attachment
    else {
        return Err(EcashError::UnsupportedScheme(EcashSchemeId::VolePomfritV1));
    };
    if keyset_id != &info.keyset_id {
        return Err(EcashError::KeysetMismatch {
            expected: info.keyset_id.clone(),
            actual: keyset_id.clone(),
        });
    }
    if *spend_units == 0 {
        return Err(EcashError::ZeroSpendRejected);
    }
    let ctx_cred = info.ctx_cred()?;
    let req_bytes = URL_SAFE_NO_PAD.decode(spend_request_b64)?;
    let pending_refund = act::verify_spend(vk, &req_bytes, &ctx_cred, challenge_digest)?;
    if pending_refund.spend_amount() < required_units {
        return Err(EcashError::InsufficientPayment {
            required: required_units,
            spent: pending_refund.spend_amount(),
        });
    }
    let nf_hex = hex::encode(pending_refund.nullifier());
    store.check_and_mark_spent(&info.keyset_id, &nf_hex)?;
    Ok(pending_refund)
}

/// Client-side `VOLE-ACT` wallet helpers.
pub struct VoleActClient;

impl VoleActClient {
    pub fn begin_issue(
        info: &EcashKeysetInfo,
    ) -> Result<(act::PendingCredential, EcashMintRequest), EcashError> {
        if info.scheme != EcashSchemeId::VoleActV1 {
            return Err(EcashError::UnsupportedScheme(info.scheme));
        }
        let ctx_cred = info.ctx_cred()?;
        let (pending, req_bytes) = act::issue_request(&ctx_cred, &mut OsCryptoRng);
        Ok((
            pending,
            EcashMintRequest::VoleActV1 {
                keyset_id: info.keyset_id.clone(),
                commitment_b64: URL_SAFE_NO_PAD.encode(req_bytes),
            },
        ))
    }

    pub fn finalize_issue(
        pending: &act::PendingCredential,
        info: &EcashKeysetInfo,
        vk: &act::VerifyKey,
        response: &EcashMintResponse,
    ) -> Result<act::Credential, EcashError> {
        let EcashMintResponse::VoleActV1 {
            keyset_id,
            response_b64,
            ..
        } = response
        else {
            return Err(EcashError::UnsupportedScheme(EcashSchemeId::VolePomfritV1));
        };
        if keyset_id != &info.keyset_id {
            return Err(EcashError::KeysetMismatch {
                expected: info.keyset_id.clone(),
                actual: keyset_id.clone(),
            });
        }
        let resp_bytes = URL_SAFE_NO_PAD.decode(response_b64)?;
        Ok(pending.finalize_issue(vk, &resp_bytes)?)
    }

    pub fn begin_spend(
        credential: &act::Credential,
        info: &EcashKeysetInfo,
        vk: &act::VerifyKey,
        spend_units: u64,
        challenge_digest: &[u8; 32],
    ) -> Result<(act::PendingSpend, EcashSpendAttachment), EcashError> {
        if spend_units == 0 {
            return Err(EcashError::ZeroSpendRejected);
        }
        let ctx_cred = info.ctx_cred()?;
        let (pending, req_bytes) = credential.spend_request(
            vk,
            spend_units,
            &ctx_cred,
            challenge_digest,
            &mut OsCryptoRng,
        )?;
        Ok((
            pending,
            EcashSpendAttachment::VoleActV1 {
                keyset_id: info.keyset_id.clone(),
                spend_units,
                spend_request_b64: URL_SAFE_NO_PAD.encode(req_bytes),
            },
        ))
    }

    pub fn finalize_spend(
        pending: &act::PendingSpend,
        info: &EcashKeysetInfo,
        vk: &act::VerifyKey,
        receipt: &EcashSpendReceipt,
    ) -> Result<act::Credential, EcashError> {
        if receipt.keyset_id != info.keyset_id {
            return Err(EcashError::KeysetMismatch {
                expected: info.keyset_id.clone(),
                actual: receipt.keyset_id.clone(),
            });
        }
        let refund_b64 = receipt
            .vole_act_refund_b64
            .as_deref()
            .ok_or_else(|| EcashError::Malformed("missing vole_act_refund_b64".into()))?;
        let refund_bytes = URL_SAFE_NO_PAD.decode(refund_b64)?;
        Ok(pending.finalize_spend(vk, &refund_bytes)?)
    }
}

// ============================================================================
// Scheme B: PoMFRIT (Stateless Fixed-Denomination Blind Ecash Coins)
// ============================================================================

pub struct PomfritMint {
    sk: blind_sign::IssueKey,
    info: EcashKeysetInfo,
    denomination: u64,
}

impl PomfritMint {
    pub fn generate(
        chain_id: u64,
        asset_contract_hex: &str,
        epoch_label: &str,
        unit_asset: impl Into<String>,
        unit_decimals: u8,
        denomination: u64,
        expires_at: u64,
    ) -> Self {
        let mut sk_bytes = [0u8; blind_sign::ISSUE_KEY_BYTES];
        rand::rng().fill_bytes(&mut sk_bytes);
        Self::from_secret_bytes(
            &sk_bytes,
            chain_id,
            asset_contract_hex,
            epoch_label,
            unit_asset,
            unit_decimals,
            denomination,
            expires_at,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_secret_bytes(
        sk_bytes: &[u8; blind_sign::ISSUE_KEY_BYTES],
        chain_id: u64,
        asset_contract_hex: &str,
        epoch_label: &str,
        unit_asset: impl Into<String>,
        unit_decimals: u8,
        denomination: u64,
        expires_at: u64,
    ) -> Self {
        let sk = blind_sign::IssueKey::new(sk_bytes);
        let denom_epoch = format!("{epoch_label}:denom:{denomination}");
        let ctx_cred = derive_ctx_cred(
            chain_id,
            asset_contract_hex,
            &denom_epoch,
            EcashSchemeId::VolePomfritV1,
        );
        let vk_bytes = sk.verify_key().as_bytes();
        let keyset_id =
            EcashKeysetInfo::derive_keyset_id(EcashSchemeId::VolePomfritV1, &ctx_cred, vk_bytes);
        let info = EcashKeysetInfo {
            keyset_id,
            scheme: EcashSchemeId::VolePomfritV1,
            ctx_cred_hex: hex::encode(ctx_cred),
            unit_asset: unit_asset.into(),
            unit_decimals,
            verify_key_b64: URL_SAFE_NO_PAD.encode(vk_bytes),
            fixed_denomination: Some(denomination),
            expires_at,
        };
        Self {
            sk,
            info,
            denomination,
        }
    }

    pub fn info(&self) -> &EcashKeysetInfo {
        &self.info
    }

    pub fn denomination(&self) -> u64 {
        self.denomination
    }

    pub fn verify_key(&self) -> &blind_sign::VerifyKey {
        self.sk.verify_key()
    }

    /// Issue blinded PoMFRIT coin signatures. The caller must ensure `settled_units >= reqs.len() * denomination`.
    pub fn issue(
        &self,
        req: &EcashMintRequest,
        settled_units: u64,
    ) -> Result<EcashMintResponse, EcashError> {
        let EcashMintRequest::VolePomfritV1 {
            keyset_id,
            requests_b64,
        } = req
        else {
            return Err(EcashError::UnsupportedScheme(EcashSchemeId::VoleActV1));
        };
        if keyset_id != &self.info.keyset_id {
            return Err(EcashError::KeysetMismatch {
                expected: self.info.keyset_id.clone(),
                actual: keyset_id.clone(),
            });
        }
        let needed = self
            .denomination
            .checked_mul(requests_b64.len() as u64)
            .ok_or(EcashError::Malformed("coin total overflow".into()))?;
        if settled_units < needed || requests_b64.is_empty() {
            return Err(EcashError::InsufficientPayment {
                required: needed,
                spent: settled_units,
            });
        }

        let mut responses_b64 = Vec::with_capacity(requests_b64.len());
        for r_b64 in requests_b64 {
            let r_bytes = URL_SAFE_NO_PAD.decode(r_b64)?;
            let resp = blind_sign::issue_response(&self.sk, &r_bytes)?;
            responses_b64.push(URL_SAFE_NO_PAD.encode(resp));
        }

        Ok(EcashMintResponse::VolePomfritV1 {
            keyset_id: self.info.keyset_id.clone(),
            denomination: self.denomination,
            responses_b64,
        })
    }

    pub fn verify_and_redeem_coins<S: NullifierStore + ?Sized>(
        &self,
        store: &S,
        attachment: &EcashSpendAttachment,
        required_units: u64,
        challenge_digest: &[u8; 32],
    ) -> Result<EcashSpendReceipt, EcashError> {
        verify_pomfrit_coins(
            &self.info,
            self.sk.verify_key(),
            store,
            attachment,
            required_units,
            challenge_digest,
        )
    }
}

pub fn verify_pomfrit_coins<S: NullifierStore + ?Sized>(
    info: &EcashKeysetInfo,
    vk: &blind_sign::VerifyKey,
    store: &S,
    attachment: &EcashSpendAttachment,
    required_units: u64,
    challenge_digest: &[u8; 32],
) -> Result<EcashSpendReceipt, EcashError> {
    let EcashSpendAttachment::VolePomfritV1 { keyset_id, coins } = attachment else {
        return Err(EcashError::UnsupportedScheme(EcashSchemeId::VoleActV1));
    };
    if keyset_id != &info.keyset_id {
        return Err(EcashError::KeysetMismatch {
            expected: info.keyset_id.clone(),
            actual: keyset_id.clone(),
        });
    }
    let denom = info
        .fixed_denomination
        .ok_or_else(|| EcashError::Malformed("PoMFRIT keyset missing fixed_denomination".into()))?;
    if coins.is_empty() {
        return Err(EcashError::ZeroSpendRejected);
    }
    let total = denom
        .checked_mul(coins.len() as u64)
        .ok_or_else(|| EcashError::Malformed("coin sum overflow".into()))?;
    if total < required_units {
        return Err(EcashError::InsufficientPayment {
            required: required_units,
            spent: total,
        });
    }

    let mut serial_hashes = Vec::with_capacity(coins.len());
    for coin in coins {
        let serial = URL_SAFE_NO_PAD.decode(&coin.serial_b64)?;
        let sig = URL_SAFE_NO_PAD.decode(&coin.signature_b64)?;
        // Domain-separate coin message with keyset_id to guarantee cross-denomination non-malleability.
        let msg = coin_message(&info.keyset_id, &serial);
        blind_sign::verify(vk, &msg, &sig, challenge_digest)?;
        let nf_hex = hex::encode(Sha3_256::digest(&msg));
        if serial_hashes.contains(&nf_hex) {
            return Err(EcashError::DoubleSpend(nf_hex));
        }
        serial_hashes.push(nf_hex);
    }

    for nf_hex in &serial_hashes {
        store.check_and_mark_spent(&info.keyset_id, nf_hex)?;
    }

    Ok(EcashSpendReceipt {
        keyset_id: info.keyset_id.clone(),
        charged_units: total,
        refunded_units: 0,
        nullifiers_hex: serial_hashes,
        vole_act_refund_b64: None,
    })
}

fn coin_message(keyset_id: &str, serial: &[u8]) -> Vec<u8> {
    let mut msg = Vec::with_capacity(32 + keyset_id.len() + serial.len());
    msg.extend_from_slice(b"dreamcomp-pomfrit-coin-v1\0");
    msg.extend_from_slice(keyset_id.as_bytes());
    msg.push(0);
    msg.extend_from_slice(serial);
    msg
}

/// Unblinded PoMFRIT bearer coin held by a client wallet (unspent; not yet finalized to a spend challenge).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PendingPomfritCoin {
    pub keyset_id: String,
    pub denomination: u64,
    pub serial_b64: String,
    /// Serialized `blind_sign::PendingBlindSignature` state (single-use!).
    pub pending_b64: String,
    /// 112-byte blind signature response from the Mint.
    pub response_b64: String,
}

pub struct PomfritClient;

impl PomfritClient {
    pub fn begin_issue_coins(
        info: &EcashKeysetInfo,
        vk: &blind_sign::VerifyKey,
        count: usize,
    ) -> Result<
        (
            Vec<(Vec<u8>, blind_sign::PendingBlindSignature)>,
            EcashMintRequest,
        ),
        EcashError,
    > {
        if info.scheme != EcashSchemeId::VolePomfritV1 {
            return Err(EcashError::UnsupportedScheme(info.scheme));
        }
        if count == 0 {
            return Err(EcashError::ZeroSpendRejected);
        }
        let mut states = Vec::with_capacity(count);
        let mut reqs_b64 = Vec::with_capacity(count);
        for _ in 0..count {
            let mut serial = [0u8; 32];
            rand::rng().fill_bytes(&mut serial);
            let msg = coin_message(&info.keyset_id, &serial);
            let (pending, req) = blind_sign::issue_request(vk, &msg, &mut OsCryptoRng);
            states.push((serial.to_vec(), pending));
            reqs_b64.push(URL_SAFE_NO_PAD.encode(req));
        }
        Ok((
            states,
            EcashMintRequest::VolePomfritV1 {
                keyset_id: info.keyset_id.clone(),
                requests_b64: reqs_b64,
            },
        ))
    }

    pub fn store_issued_coins(
        info: &EcashKeysetInfo,
        states: Vec<(Vec<u8>, blind_sign::PendingBlindSignature)>,
        response: &EcashMintResponse,
    ) -> Result<Vec<PendingPomfritCoin>, EcashError> {
        let EcashMintResponse::VolePomfritV1 {
            keyset_id,
            denomination,
            responses_b64,
        } = response
        else {
            return Err(EcashError::UnsupportedScheme(EcashSchemeId::VoleActV1));
        };
        if keyset_id != &info.keyset_id {
            return Err(EcashError::KeysetMismatch {
                expected: info.keyset_id.clone(),
                actual: keyset_id.clone(),
            });
        }
        if states.len() != responses_b64.len() {
            return Err(EcashError::Malformed(format!(
                "response count {} != requested count {}",
                responses_b64.len(),
                states.len()
            )));
        }
        let mut out = Vec::with_capacity(states.len());
        for ((serial, pending), resp_b64) in states.into_iter().zip(responses_b64.iter()) {
            out.push(PendingPomfritCoin {
                keyset_id: keyset_id.clone(),
                denomination: *denomination,
                serial_b64: URL_SAFE_NO_PAD.encode(serial),
                pending_b64: URL_SAFE_NO_PAD.encode(pending.to_bytes()),
                response_b64: resp_b64.clone(),
            });
        }
        Ok(out)
    }

    /// Finalize one or more issued coins against a specific `challenge_digest` (consumes each coin once).
    pub fn spend_coins(
        info: &EcashKeysetInfo,
        vk: &blind_sign::VerifyKey,
        coins: Vec<PendingPomfritCoin>,
        challenge_digest: &[u8; 32],
    ) -> Result<EcashSpendAttachment, EcashError> {
        if coins.is_empty() {
            return Err(EcashError::ZeroSpendRejected);
        }
        let mut payloads = Vec::with_capacity(coins.len());
        for coin in coins {
            if coin.keyset_id != info.keyset_id {
                return Err(EcashError::KeysetMismatch {
                    expected: info.keyset_id.clone(),
                    actual: coin.keyset_id,
                });
            }
            let pending_bytes = URL_SAFE_NO_PAD.decode(&coin.pending_b64)?;
            let resp_bytes = URL_SAFE_NO_PAD.decode(&coin.response_b64)?;
            let pending = blind_sign::PendingBlindSignature::from_bytes(&pending_bytes)?;
            let sig = pending
                .finalize_issue(vk, &resp_bytes, challenge_digest)
                .map_err(|(_, e)| EcashError::BlindSign(e))?;
            payloads.push(PomfritCoinPayload {
                serial_b64: coin.serial_b64,
                signature_b64: URL_SAFE_NO_PAD.encode(sig),
            });
        }
        Ok(EcashSpendAttachment::VolePomfritV1 {
            keyset_id: info.keyset_id.clone(),
            coins: payloads,
        })
    }
}

// ============================================================================
// Research Catalog & Benchmark Profiles
// ============================================================================

pub mod research {
    use serde::{Deserialize, Serialize};

    #[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
    pub struct SchemeProfile {
        pub id: &'static str,
        pub family: &'static str,
        pub quantum_safe: bool,
        pub assumption: &'static str,
        pub public_key_bytes: usize,
        pub issue_request_bytes: usize,
        pub issue_response_bytes: usize,
        pub spend_proof_bytes: usize,
        pub refund_response_bytes: usize,
        pub supports_variable_balance_change: bool,
        pub rounds_to_issue: u8,
        pub notes: &'static str,
    }

    pub fn catalog() -> Vec<SchemeProfile> {
        vec![
            SchemeProfile {
                id: "vole_act_v1",
                family: "VOLEitH + UOV (FAEST-EM-128f / MiniSHAKE)",
                quantum_safe: true,
                assumption: "One-more UOV + symmetric Keccak-p[800,12] / AES",
                public_key_bytes: super::act::VERIFY_KEY_BYTES,
                issue_request_bytes: super::act::ISSUE_REQUEST_BYTES,
                issue_response_bytes: super::act::ISSUE_RESPONSE_BYTES,
                spend_proof_bytes: super::act::SPEND_REQUEST_BYTES,
                refund_response_bytes: super::act::SPEND_RESPONSE_BYTES,
                supports_variable_balance_change: true,
                rounds_to_issue: 1,
                notes: "Primary metered TEE payment scheme; exact variable deduction + unlinkable refund in the compile RPC round-trip.",
            },
            SchemeProfile {
                id: "vole_pomfrit_v1",
                family: "VOLEitH + UOV (PoMFRIT, FAEST-EM-128f)",
                quantum_safe: true,
                assumption: "One-more UOV + SHAKE128",
                public_key_bytes: super::blind_sign::VERIFY_KEY_BYTES,
                issue_request_bytes: super::blind_sign::ISSUE_REQUEST_BYTES,
                issue_response_bytes: super::blind_sign::ISSUE_RESPONSE_BYTES,
                spend_proof_bytes: super::blind_sign::SIGNATURE_BYTES,
                refund_response_bytes: 0,
                supports_variable_balance_change: false,
                rounds_to_issue: 1,
                notes: "Fixed-denomination bearer coins; stateless client delegation without mutable balance lockstep.",
            },
            SchemeProfile {
                id: "braccoon_lattice_ref",
                family: "Lattice (Module-SIS / Module-LWE, Raccoon)",
                quantum_safe: true,
                assumption: "Module-SIS / Module-LWE",
                public_key_bytes: 10_000,
                issue_request_bytes: 420_000,
                issue_response_bytes: 420_000,
                spend_proof_bytes: 32_000,
                refund_response_bytes: 0,
                supports_variable_balance_change: false,
                rounds_to_issue: 2,
                notes: "Reference benchmark profile only; ~60x higher issuance comm than PoMFRIT and requires 2 interactive rounds.",
            },
            SchemeProfile {
                id: "hash_based_fischlin_ref",
                family: "Purely Symmetric / Fischlin + PRF",
                quantum_safe: true,
                assumption: "Random-oracle hash / PRF only",
                public_key_bytes: 64,
                issue_request_bytes: 16_384,
                issue_response_bytes: 8_192,
                spend_proof_bytes: 45_000,
                refund_response_bytes: 0,
                supports_variable_balance_change: false,
                rounds_to_issue: 2,
                notes: "Conservative fallback profile if algebraic UOV/lattice assumptions ever weaken.",
            },
            SchemeProfile {
                id: "cashu_bdhke_rejected",
                family: "Elliptic Curve BDHKE (secp256k1)",
                quantum_safe: false,
                assumption: "CDH / OMDL (BROKEN by Shor's algorithm)",
                public_key_bytes: 33,
                issue_request_bytes: 33,
                issue_response_bytes: 33,
                spend_proof_bytes: 32,
                refund_response_bytes: 0,
                supports_variable_balance_change: false,
                rounds_to_issue: 1,
                notes: "Rejected for DreamComp because both unforgeability and DLEQ unlinkability fail against CRQCs.",
            },
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vole_act_issue_spend_refund_and_double_spend_rejection() {
        let mint = VoleActMint::generate(
            8453,
            "0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913",
            "2026-q4",
            "usdc_micro",
            6,
            0,
        );
        let info = mint.info().clone();
        let vk = info.decode_act_vk().unwrap();
        let store = InMemoryNullifierStore::new();

        // 1. Mint 1_000_000 usdc_micro ($1.00).
        let (pending_cred, mint_req) = VoleActClient::begin_issue(&info).unwrap();
        assert_ne!(mint_req.commitment_digest(), [0u8; 32]);
        let mint_resp = mint.issue(&mint_req, 1_000_000).unwrap();
        let cred1 = VoleActClient::finalize_issue(&pending_cred, &info, &vk, &mint_resp).unwrap();
        assert_eq!(cred1.balance(), Some(1_000_000));

        // 2. Spend 250_000 with actual job cost 175_000 -> refund 75_000 -> balance 825_000.
        let ch1 = compute_spend_challenge_digest("bundle-digest-1", &[0x11; 32]);
        let (pending_spend1, attach1) =
            VoleActClient::begin_spend(&cred1, &info, &vk, 250_000, &ch1).unwrap();
        let receipt1 = mint
            .verify_and_settle_spend(&store, &attach1, 175_000, &ch1)
            .unwrap();
        assert_eq!(receipt1.charged_units, 175_000);
        assert_eq!(receipt1.refunded_units, 75_000);

        // Wrong challenge digest must fail verification.
        let bad_ch = compute_spend_challenge_digest("bundle-digest-other", &[0x11; 32]);
        assert!(
            mint.verify_and_settle_spend(&store, &attach1, 175_000, &bad_ch)
                .is_err()
        );

        // Replaying the same spend proof must fail closed with DoubleSpend.
        assert!(matches!(
            mint.verify_and_settle_spend(&store, &attach1, 175_000, &ch1),
            Err(EcashError::DoubleSpend(_))
        ));

        let cred2 = VoleActClient::finalize_spend(&pending_spend1, &info, &vk, &receipt1).unwrap();
        assert_eq!(cred2.balance(), Some(825_000));

        // 3. Second unlinkable spend of 25_000 (exact cost 25_000) -> balance 800_000.
        let ch2 = compute_spend_challenge_digest("bundle-digest-1", &[0x22; 32]);
        let (pending_spend2, attach2) =
            VoleActClient::begin_spend(&cred2, &info, &vk, 25_000, &ch2).unwrap();
        let receipt2 = mint
            .verify_and_settle_spend(&store, &attach2, 25_000, &ch2)
            .unwrap();
        let cred3 = VoleActClient::finalize_spend(&pending_spend2, &info, &vk, &receipt2).unwrap();
        assert_eq!(cred3.balance(), Some(800_000));
        assert_ne!(receipt1.nullifiers_hex, receipt2.nullifiers_hex);
    }

    #[test]
    fn pomfrit_bearer_coins_issue_spend_and_double_spend_rejection() {
        let mint = PomfritMint::generate(
            8453,
            "0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913",
            "2026-q4",
            "usdc_micro",
            6,
            10_000,
            0,
        );
        let info = mint.info().clone();
        let vk = info.decode_pomfrit_vk().unwrap();
        let store = InMemoryNullifierStore::new();

        let (states, mint_req) = PomfritClient::begin_issue_coins(&info, &vk, 2).unwrap();
        let mint_resp = mint.issue(&mint_req, 20_000).unwrap();
        let coins = PomfritClient::store_issued_coins(&info, states, &mint_resp).unwrap();
        assert_eq!(coins.len(), 2);

        let ch = compute_spend_challenge_digest("bundle-digest-1", &[0x33; 32]);
        let attach = PomfritClient::spend_coins(&info, &vk, coins, &ch).unwrap();
        let receipt = mint
            .verify_and_redeem_coins(&store, &attach, 15_000, &ch)
            .unwrap();
        assert_eq!(receipt.charged_units, 20_000);
        assert_eq!(receipt.nullifiers_hex.len(), 2);

        assert!(matches!(
            mint.verify_and_redeem_coins(&store, &attach, 15_000, &ch),
            Err(EcashError::DoubleSpend(_))
        ));
    }

    #[test]
    fn file_nullifier_store_persists_across_reopen() {
        let dir = std::env::temp_dir().join(format!(
            "dreamcomp-ecash-nf-{}-{}",
            std::process::id(),
            rand::random::<u64>()
        ));
        let path = dir.join("nullifiers.log");
        {
            let store = FileNullifierStore::open(&path).unwrap();
            store.check_and_mark_spent("ks1", "abcd").unwrap();
            assert!(matches!(
                store.check_and_mark_spent("ks1", "abcd"),
                Err(EcashError::DoubleSpend(_))
            ));
        }
        {
            let reopened = FileNullifierStore::open(&path).unwrap();
            assert!(reopened.is_spent("ks1", "abcd"));
            assert!(matches!(
                reopened.check_and_mark_spent("ks1", "abcd"),
                Err(EcashError::DoubleSpend(_))
            ));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn research_catalog_all_active_schemes_are_pq() {
        let cat = research::catalog();
        assert!(cat.iter().any(|s| s.id == "vole_act_v1" && s.quantum_safe));
        assert!(
            cat.iter()
                .any(|s| s.id == "vole_pomfrit_v1" && s.quantum_safe)
        );
    }
}
