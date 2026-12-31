//! Core attestation, ESM module signature verification, exclusive capability
//! access control, external code hashing, and trust-tier agility traits.
//!
//! This crate contains zero proprietary secrets and is designed to be
//! open-sourcable for both client-side verification and enclave-side enforcement.

use std::collections::{BTreeMap, BTreeSet};

use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use ed25519_dalek::{
    Signature as Ed25519Sig, Signer as _, Verifier as _, VerifyingKey as Ed25519Vk,
};
use serde::{Deserialize, Serialize};
use sha3::{Digest, Sha3_256};
use slh_dsa::{Shake128f, Signature as SlhSig, SigningKey as SlhSigningKey, VerifyingKey as SlhVk};
use thiserror::Error;

/// Canonical domain separator for raw module content hashing.
const MODULE_CONTENT_DOMAIN: &[u8] = b"dreamcomp-module-content-v1\0";
/// Canonical domain separator for signed module claim payloads.
const MODULE_CLAIMS_DOMAIN: &[u8] = b"dreamcomp-module-claims-v1\0";
/// Canonical domain separator for external artifact hashes.
const EXTERNAL_HASH_DOMAIN: &[u8] = b"dreamcomp-external-code-v1\0";

#[derive(Debug, Error)]
pub enum AttestError {
    #[error("malformed signature envelope: {0}")]
    MalformedEnvelope(String),

    #[error("signature verification failed for module {0:?}")]
    InvalidModuleSignature(String),

    #[error("unsigned module {0:?} is not permitted by policy")]
    UnsignedModule(String),

    #[error("module {module:?} content digest mismatch: expected {expected}, got {actual}")]
    ContentDigestMismatch {
        module: String,
        expected: String,
        actual: String,
    },

    #[error(
        "module {module:?} path mismatch in signed claims: expected {expected:?}, got {actual:?}"
    )]
    ModulePathMismatch {
        module: String,
        expected: String,
        actual: String,
    },

    #[error("module {module:?} signature expired at {exp} (now {now})")]
    CertificateExpired { module: String, exp: u64, now: u64 },

    #[error("module {module:?} signature not valid before {not_before} (now {now})")]
    CertificateNotYetValid {
        module: String,
        not_before: u64,
        now: u64,
    },

    #[error("untrusted signer key id {0:?}")]
    UntrustedSigner(String),

    #[error("access denied: module {module:?} lacks required capability {capability:?}")]
    CapabilityDenied { module: String, capability: String },

    #[error(
        "exclusive capability {capability:?} claimed by multiple modules: {first:?} and {second:?}"
    )]
    ExclusiveCapabilityConflict {
        capability: String,
        first: String,
        second: String,
    },

    #[error("external {external:?} has no pinned code hash in policy or manifest")]
    MissingExternalHash { external: String },

    #[error("external {external:?} code hash mismatch: expected {expected}, got {actual}")]
    ExternalHashMismatch {
        external: String,
        expected: String,
        actual: String,
    },

    #[error("external {external:?} not permitted by signed claims of module {module:?}")]
    ExternalNotAuthorizedByModule { module: String, external: String },

    #[error("enclave/provider attestation error: {0}")]
    AttestationRejected(String),

    #[error("serialization error: {0}")]
    Serialization(#[from] serde_json::Error),

    #[error("base64 decode error: {0}")]
    Base64(#[from] base64::DecodeError),
}

/// Hash raw module bytes (UTF-8 JS/TS or `.wasm` binary) with domain separation.
pub fn hash_module_bytes(path: &str, bytes: &[u8]) -> String {
    let mut h = Sha3_256::new();
    h.update(MODULE_CONTENT_DOMAIN);
    h.update((path.len() as u64).to_be_bytes());
    h.update(path.as_bytes());
    h.update((bytes.len() as u64).to_be_bytes());
    h.update(bytes);
    hex::encode(h.finalize())
}

/// Hash raw external artifact bytes (object/C/JS/Wasm shim or descriptor) with domain separation.
pub fn hash_external_bytes(external_id: &str, bytes: &[u8]) -> String {
    let mut h = Sha3_256::new();
    h.update(EXTERNAL_HASH_DOMAIN);
    h.update((external_id.len() as u64).to_be_bytes());
    h.update(external_id.as_bytes());
    h.update((bytes.len() as u64).to_be_bytes());
    h.update(bytes);
    hex::encode(h.finalize())
}

/// Hash arbitrary canonical bytes with an explicit domain separator.
pub fn domain_sha3_256(domain: &[u8], payload: &[u8]) -> [u8; 32] {
    let mut h = Sha3_256::new();
    h.update(domain);
    h.update((payload.len() as u64).to_be_bytes());
    h.update(payload);
    h.finalize().into()
}

/// Supported signature schemes for ESM/Wasm module signatures.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SignatureAlgorithm {
    /// Classical Ed25519 (32-byte pubkey, 64-byte signature).
    Ed25519,
    /// Post-quantum FIPS 205 SLH-DSA-SHAKE-128f (32-byte pubkey, 17088-byte signature).
    SlhDsaShake128f,
}

/// Trusted signing public key entry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrustedSignerKey {
    pub key_id: String,
    pub algorithm: SignatureAlgorithm,
    /// Base64url (no pad) encoded raw public key bytes.
    pub public_key_b64: String,
}

impl TrustedSignerKey {
    pub fn from_ed25519(key_id: impl Into<String>, vk: &Ed25519Vk) -> Self {
        Self {
            key_id: key_id.into(),
            algorithm: SignatureAlgorithm::Ed25519,
            public_key_b64: URL_SAFE_NO_PAD.encode(vk.to_bytes()),
        }
    }

    pub fn from_slh_dsa(key_id: impl Into<String>, vk: &SlhVk<Shake128f>) -> Self {
        Self {
            key_id: key_id.into(),
            algorithm: SignatureAlgorithm::SlhDsaShake128f,
            public_key_b64: URL_SAFE_NO_PAD.encode(vk.to_bytes()),
        }
    }

    pub fn key_fingerprint(&self) -> String {
        hex::encode(domain_sha3_256(
            b"dreamcomp-signer-key-v1\0",
            self.public_key_b64.as_bytes(),
        ))
    }
}

/// Canonical capability identifiers enforced across ESM modules.
///
/// Examples:
/// - `wasm:env:gpio_write` (or `wasm:env:*`)
/// - `ffi:pio_load_program`
/// - `hw:pio0`
/// - `attest:read`
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct CapabilitySpec {
    pub name: String,
    /// If true, at most one verified module in the `ModuleSet` may bind/use this resource.
    #[serde(default)]
    pub exclusive: bool,
}

/// Signed claims attached to an ESM or `.wasm` module.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModuleClaims {
    pub version: u32,
    pub module_path: String,
    pub content_sha3_256: String,
    #[serde(default)]
    pub capabilities: Vec<CapabilitySpec>,
    /// External symbol/module ID -> required SHA3-256 hex code hash.
    #[serde(default)]
    pub allowed_externals: BTreeMap<String, String>,
    #[serde(default)]
    pub not_before: u64,
    #[serde(default)]
    pub exp: u64,
    #[serde(default)]
    pub subject: String,
}

impl ModuleClaims {
    pub fn canonical_signing_bytes(&self) -> Result<Vec<u8>, AttestError> {
        let json = serde_json::to_vec(self)?;
        let mut out = Vec::with_capacity(MODULE_CLAIMS_DOMAIN.len() + json.len());
        out.extend_from_slice(MODULE_CLAIMS_DOMAIN);
        out.extend_from_slice(&json);
        Ok(out)
    }

    pub fn has_capability(&self, cap: &str) -> bool {
        self.capabilities.iter().any(|c| {
            c.name == cap
                || c.name.strip_suffix(":*").is_some_and(|prefix| {
                    cap.starts_with(prefix) && cap[prefix.len()..].starts_with(':')
                })
        })
    }

    pub fn is_capability_exclusive(&self, cap: &str) -> bool {
        self.capabilities.iter().any(|c| {
            c.exclusive
                && (c.name == cap
                    || c.name
                        .strip_suffix(":*")
                        .is_some_and(|p| cap.starts_with(p)))
        })
    }
}

/// Detached signature envelope for one source module (`*.sig.json` or bundled).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModuleSignature {
    pub key_id: String,
    pub algorithm: SignatureAlgorithm,
    /// Base64url (no pad) JSON serialization of [`ModuleClaims`].
    pub claims_b64: String,
    /// Base64url (no pad) signature over [`ModuleClaims::canonical_signing_bytes`].
    pub signature_b64: String,
}

impl ModuleSignature {
    pub fn sign_ed25519(
        key_id: impl Into<String>,
        sk: &ed25519_dalek::SigningKey,
        claims: &ModuleClaims,
    ) -> Result<Self, AttestError> {
        let claims_json = serde_json::to_vec(claims)?;
        let signing_bytes = claims.canonical_signing_bytes()?;
        let sig = sk.sign(&signing_bytes);
        Ok(Self {
            key_id: key_id.into(),
            algorithm: SignatureAlgorithm::Ed25519,
            claims_b64: URL_SAFE_NO_PAD.encode(claims_json),
            signature_b64: URL_SAFE_NO_PAD.encode(sig.to_bytes()),
        })
    }

    pub fn sign_slh_dsa(
        key_id: impl Into<String>,
        sk: &SlhSigningKey<Shake128f>,
        claims: &ModuleClaims,
    ) -> Result<Self, AttestError> {
        let claims_json = serde_json::to_vec(claims)?;
        let signing_bytes = claims.canonical_signing_bytes()?;
        let sig = sk
            .try_sign(&signing_bytes)
            .map_err(|_| AttestError::MalformedEnvelope("SLH-DSA signing failed".into()))?;
        Ok(Self {
            key_id: key_id.into(),
            algorithm: SignatureAlgorithm::SlhDsaShake128f,
            claims_b64: URL_SAFE_NO_PAD.encode(claims_json),
            signature_b64: URL_SAFE_NO_PAD.encode(sig.to_bytes()),
        })
    }

    pub fn decode_claims(&self) -> Result<ModuleClaims, AttestError> {
        let bytes = URL_SAFE_NO_PAD.decode(&self.claims_b64)?;
        Ok(serde_json::from_slice(&bytes)?)
    }

    pub fn verify(
        &self,
        module_path: &str,
        raw_bytes: &[u8],
        trusted_keys: &[TrustedSignerKey],
        now_unix_secs: u64,
    ) -> Result<VerifiedModule, AttestError> {
        let signer = trusted_keys
            .iter()
            .find(|k| k.key_id == self.key_id && k.algorithm == self.algorithm)
            .ok_or_else(|| AttestError::UntrustedSigner(self.key_id.clone()))?;

        let claims = self.decode_claims()?;
        let signing_bytes = claims.canonical_signing_bytes()?;
        let sig_bytes = URL_SAFE_NO_PAD.decode(&self.signature_b64)?;
        let pk_bytes = URL_SAFE_NO_PAD.decode(&signer.public_key_b64)?;

        match self.algorithm {
            SignatureAlgorithm::Ed25519 => {
                let pk_arr: [u8; 32] = pk_bytes.try_into().map_err(|_| {
                    AttestError::MalformedEnvelope("ed25519 public key must be 32 bytes".into())
                })?;
                let vk = Ed25519Vk::from_bytes(&pk_arr)
                    .map_err(|_| AttestError::MalformedEnvelope("invalid ed25519 key".into()))?;
                let sig = Ed25519Sig::from_slice(&sig_bytes).map_err(|_| {
                    AttestError::MalformedEnvelope("ed25519 signature must be 64 bytes".into())
                })?;
                vk.verify_strict(&signing_bytes, &sig)
                    .map_err(|_| AttestError::InvalidModuleSignature(module_path.to_owned()))?;
            }
            SignatureAlgorithm::SlhDsaShake128f => {
                let vk = SlhVk::<Shake128f>::try_from(pk_bytes.as_slice()).map_err(|_| {
                    AttestError::MalformedEnvelope("invalid SLH-DSA public key".into())
                })?;
                let sig = SlhSig::<Shake128f>::try_from(sig_bytes.as_slice()).map_err(|_| {
                    AttestError::MalformedEnvelope("invalid SLH-DSA signature".into())
                })?;
                vk.verify(&signing_bytes, &sig)
                    .map_err(|_| AttestError::InvalidModuleSignature(module_path.to_owned()))?;
            }
        }

        if claims.module_path != module_path {
            return Err(AttestError::ModulePathMismatch {
                module: module_path.to_owned(),
                expected: module_path.to_owned(),
                actual: claims.module_path,
            });
        }

        let actual_digest = hash_module_bytes(module_path, raw_bytes);
        if claims.content_sha3_256 != actual_digest {
            return Err(AttestError::ContentDigestMismatch {
                module: module_path.to_owned(),
                expected: claims.content_sha3_256,
                actual: actual_digest,
            });
        }

        if claims.not_before != 0 && now_unix_secs < claims.not_before {
            return Err(AttestError::CertificateNotYetValid {
                module: module_path.to_owned(),
                not_before: claims.not_before,
                now: now_unix_secs,
            });
        }
        if claims.exp != 0 && now_unix_secs >= claims.exp {
            return Err(AttestError::CertificateExpired {
                module: module_path.to_owned(),
                exp: claims.exp,
                now: now_unix_secs,
            });
        }

        Ok(VerifiedModule {
            module_path: module_path.to_owned(),
            content_sha3_256: actual_digest,
            signer_key_id: signer.key_id.clone(),
            signer_key_fingerprint: signer.key_fingerprint(),
            algorithm: Some(self.algorithm),
            claims: Some(claims),
        })
    }
}

/// Verified metadata for one module in the compilation set.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifiedModule {
    pub module_path: String,
    pub content_sha3_256: String,
    pub signer_key_id: String,
    pub signer_key_fingerprint: String,
    pub algorithm: Option<SignatureAlgorithm>,
    pub claims: Option<ModuleClaims>,
}

impl VerifiedModule {
    pub fn grants_capability(&self, cap: &str) -> bool {
        self.claims.as_ref().is_some_and(|c| c.has_capability(cap))
    }

    pub fn is_exclusive(&self, cap: &str) -> bool {
        self.claims
            .as_ref()
            .is_some_and(|c| c.is_capability_exclusive(cap))
    }
}

/// Pinned external artifact entry (host `wasm:<mod>:<fn>`, `~ffi` sym, or external binary).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExternalCodeRecord {
    /// External identifier, e.g. `"wasm:env:gpio_write"` or `"ffi:pio_load_program"`.
    pub external_id: String,
    /// SHA3-256 hex digest of the external implementation/descriptor.
    pub code_sha3_256: String,
    /// Whether only a single module in the closed world may access this external.
    #[serde(default)]
    pub exclusive: bool,
}

/// Compilation-wide access control and external code-hash policy.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AccessControlPolicy {
    /// Trusted module signing keys.
    #[serde(default)]
    pub trusted_signers: Vec<TrustedSignerKey>,
    /// Allow modules without signatures ONLY if they request zero capabilities/externals.
    #[serde(default)]
    pub allow_unsigned_pure_modules: bool,
    /// Capabilities marked exclusive across the entire module set (in addition to per-claim flags).
    #[serde(default)]
    pub exclusive_capabilities: BTreeSet<String>,
    /// Approved external code hashes (`external_id` -> expected `code_sha3_256` + exclusivity).
    #[serde(default)]
    pub externals: BTreeMap<String, ExternalCodeRecord>,
    /// Reject any `wasm:` or `~ffi` external not explicitly listed in `externals`.
    #[serde(default = "default_true")]
    pub require_pinned_external_hashes: bool,
}

fn default_true() -> bool {
    true
}

impl AccessControlPolicy {
    /// Verify all ESM and `.wasm` modules against `signatures` and `trusted_signers`.
    pub fn verify_modules(
        &self,
        modules: &BTreeMap<String, Vec<u8>>,
        signatures: &BTreeMap<String, ModuleSignature>,
        now_unix_secs: u64,
    ) -> Result<BTreeMap<String, VerifiedModule>, AttestError> {
        let mut verified = BTreeMap::new();
        for (path, bytes) in modules {
            if let Some(sig) = signatures.get(path) {
                let vm = sig.verify(path, bytes, &self.trusted_signers, now_unix_secs)?;
                verified.insert(path.clone(), vm);
            } else if self.allow_unsigned_pure_modules {
                verified.insert(
                    path.clone(),
                    VerifiedModule {
                        module_path: path.clone(),
                        content_sha3_256: hash_module_bytes(path, bytes),
                        signer_key_id: "unsigned-pure".to_owned(),
                        signer_key_fingerprint: String::new(),
                        algorithm: None,
                        claims: None,
                    },
                );
            } else {
                return Err(AttestError::UnsignedModule(path.clone()));
            }
        }
        Ok(verified)
    }

    /// Enforce capability authorization, exclusivity, and external code hashing for a set
    /// of observed `(module_path, capability, optional_external_id)` usages.
    pub fn enforce_usages(
        &self,
        verified_modules: &BTreeMap<String, VerifiedModule>,
        usages: &[CapabilityUsage],
        supplied_external_hashes: &BTreeMap<String, String>,
    ) -> Result<EnforcedAccessSummary, AttestError> {
        let mut exclusive_owners: BTreeMap<String, String> = BTreeMap::new();
        let mut used_externals: BTreeMap<String, ExternalBindingRecord> = BTreeMap::new();
        let mut granted_by_module: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();

        for usage in usages {
            let vm = verified_modules
                .get(&usage.module_path)
                .ok_or_else(|| AttestError::UnsignedModule(usage.module_path.clone()))?;

            if !vm.grants_capability(&usage.capability) {
                return Err(AttestError::CapabilityDenied {
                    module: usage.module_path.clone(),
                    capability: usage.capability.clone(),
                });
            }

            let is_exclusive = usage.exclusive
                || self.exclusive_capabilities.contains(&usage.capability)
                || vm.is_exclusive(&usage.capability)
                || usage
                    .external_id
                    .as_deref()
                    .and_then(|id| self.externals.get(id))
                    .is_some_and(|rec| rec.exclusive);

            if is_exclusive {
                match exclusive_owners.get(&usage.capability) {
                    Some(prev) if prev != &usage.module_path => {
                        return Err(AttestError::ExclusiveCapabilityConflict {
                            capability: usage.capability.clone(),
                            first: prev.clone(),
                            second: usage.module_path.clone(),
                        });
                    }
                    _ => {
                        exclusive_owners
                            .insert(usage.capability.clone(), usage.module_path.clone());
                    }
                }
            }

            if let Some(ext_id) = &usage.external_id {
                let policy_rec = self.externals.get(ext_id);
                let expected_hash = if let Some(rec) = policy_rec {
                    rec.code_sha3_256.clone()
                } else if self.require_pinned_external_hashes {
                    return Err(AttestError::MissingExternalHash {
                        external: ext_id.clone(),
                    });
                } else {
                    supplied_external_hashes
                        .get(ext_id)
                        .cloned()
                        .ok_or_else(|| AttestError::MissingExternalHash {
                            external: ext_id.clone(),
                        })?
                };

                if let Some(supplied) = supplied_external_hashes.get(ext_id) {
                    if supplied != &expected_hash {
                        return Err(AttestError::ExternalHashMismatch {
                            external: ext_id.clone(),
                            expected: expected_hash,
                            actual: supplied.clone(),
                        });
                    }
                }

                // If the module's signed claims pin allowed_externals for this ID, it must match.
                if let Some(claims) = &vm.claims {
                    if let Some(claim_hash) = claims.allowed_externals.get(ext_id) {
                        if claim_hash != &expected_hash {
                            return Err(AttestError::ExternalHashMismatch {
                                external: ext_id.clone(),
                                expected: claim_hash.clone(),
                                actual: expected_hash,
                            });
                        }
                    } else if !claims.allowed_externals.is_empty() {
                        return Err(AttestError::ExternalNotAuthorizedByModule {
                            module: usage.module_path.clone(),
                            external: ext_id.clone(),
                        });
                    }
                }

                used_externals.insert(
                    ext_id.clone(),
                    ExternalBindingRecord {
                        external_id: ext_id.clone(),
                        code_sha3_256: expected_hash,
                        exclusive_owner: if is_exclusive {
                            Some(usage.module_path.clone())
                        } else {
                            None
                        },
                    },
                );
            }

            granted_by_module
                .entry(usage.module_path.clone())
                .or_default()
                .insert(usage.capability.clone());
        }

        Ok(EnforcedAccessSummary {
            exclusive_owners,
            used_externals,
            granted_by_module,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapabilityUsage {
    pub module_path: String,
    pub capability: String,
    pub external_id: Option<String>,
    pub exclusive: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExternalBindingRecord {
    pub external_id: String,
    pub code_sha3_256: String,
    pub exclusive_owner: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnforcedAccessSummary {
    pub exclusive_owners: BTreeMap<String, String>,
    pub used_externals: BTreeMap<String, ExternalBindingRecord>,
    pub granted_by_module: BTreeMap<String, BTreeSet<String>>,
}

/// Trust tier identifying how compilation confidentiality & integrity were attested.
///
/// Designed for agility: Tier 1 relies on GCP Confidential Space hardware TEEs;
/// Tier 2 replaces cloud-operator trust with practical cryptographic verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrustTier {
    /// Test-only local mock enclave (never accepted by production policies).
    DevInsecureMock = 0,
    /// GCP Confidential Space (AMD SEV-SNP / Intel TDX + vTPM OIDC attestation).
    Tier1GcpConfidentialSpace = 1,
    /// Cryptographic / trustless verifiable execution (ZK / VC / MPC) removing trust in GCP.
    Tier2CryptographicProof = 2,
}

impl TrustTier {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DevInsecureMock => "dev_insecure_mock",
            Self::Tier1GcpConfidentialSpace => "tier1_gcp_confidential_space",
            Self::Tier2CryptographicProof => "tier2_cryptographic_proof",
        }
    }
}

/// Normalized, backend-agnostic attestation claims injected into ESM verifiers
/// and attached to every compiled artifact.
///
/// ESM verifiers inspect these normalized fields so upgrading from Tier 1 (GCP)
/// to Tier 2 (cryptographic proof) requires zero source changes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompiledAttestationClaims {
    pub schema: String,
    pub trust_tier: TrustTier,
    pub compiler_measurement: String,
    pub entry_module: String,
    pub target: String,
    pub assumptions_digest: String,
    pub backend_plan_fingerprint: String,
    pub artifact_sha3_256: String,
    /// Verified module path -> module summary.
    pub modules: BTreeMap<String, VerifiedModuleSummary>,
    /// External ID -> code hash & exclusive owner.
    pub externals: BTreeMap<String, ExternalBindingRecord>,
    /// Exclusive capability -> sole owner module path.
    pub exclusive_owners: BTreeMap<String, String>,
    pub issued_at_unix: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifiedModuleSummary {
    pub content_sha3_256: String,
    pub signer_key_id: String,
    pub signer_key_fingerprint: String,
    pub capabilities: Vec<String>,
}

/// Tier-specific evidence authenticating [`CompiledAttestationClaims`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AttestationEvidence {
    DevMock {
        enclave_pubkey_hex: String,
        claims_sig_b64: String,
    },
    Tier1GcpConfidentialSpace {
        /// OIDC JWT returned by `/run/container_launcher/teeserver.sock` binding `pk_att || pk_enc`.
        oidc_jwt: String,
        /// Container image digest measured by Confidential Space.
        image_digest: String,
        /// Optional raw SEV-SNP/TDX hardware report bytes (base64).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        hardware_report_b64: Option<String>,
        /// Ephemeral enclave signing public key (Ed25519, base64url).
        enclave_signing_pk_b64: String,
        /// Signature by `enclave_signing_pk_b64` over canonical claims bytes.
        claims_sig_b64: String,
    },
    Tier2CryptographicProof {
        scheme_id: String,
        verifier_vk_hash: String,
        public_inputs_digest: String,
        proof_b64: String,
    },
}

/// Complete attestation envelope returned with a compiled artifact.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttestationEnvelope {
    pub claims: CompiledAttestationClaims,
    pub evidence: AttestationEvidence,
}

impl CompiledAttestationClaims {
    pub const SCHEMA_V1: &'static str = "dreamcomp.attestation.v1";

    pub fn canonical_bytes(&self) -> Result<Vec<u8>, AttestError> {
        let mut h = Vec::from(b"dreamcomp-compiled-attestation-v1\0".as_slice());
        h.extend_from_slice(&serde_json::to_vec(self)?);
        Ok(h)
    }

    pub fn digest_hex(&self) -> Result<String, AttestError> {
        let bytes = self.canonical_bytes()?;
        Ok(hex::encode(Sha3_256::digest(bytes)))
    }
}

/// Policy checked by the open-source client / verifier when validating an enclave
/// or a produced [`AttestationEnvelope`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerificationPolicy {
    pub min_trust_tier: TrustTier,
    #[serde(default)]
    pub allowed_compiler_measurements: BTreeSet<String>,
    #[serde(default)]
    pub allowed_gcp_image_digests: BTreeSet<String>,
    #[serde(default)]
    pub allowed_tier2_vk_hashes: BTreeSet<String>,
}

impl Default for VerificationPolicy {
    fn default() -> Self {
        Self {
            min_trust_tier: TrustTier::Tier1GcpConfidentialSpace,
            allowed_compiler_measurements: BTreeSet::new(),
            allowed_gcp_image_digests: BTreeSet::new(),
            allowed_tier2_vk_hashes: BTreeSet::new(),
        }
    }
}

/// Ephemeral public key bundle advertised by an attested compiler endpoint
/// before the client encrypts any source code.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttestedSessionKeyBundle {
    pub trust_tier: TrustTier,
    pub compiler_measurement: String,
    /// Ephemeral X25519 public key (32 bytes, base64url).
    pub enc_x25519_pk_b64: String,
    /// Optional X-Wing post-quantum KEM encapsulation key (1216 bytes, base64url).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enc_xwing_pk_b64: Option<String>,
    /// Ephemeral Ed25519 signing key for artifact claim signatures (32 bytes, base64url).
    pub enclave_signing_pk_b64: String,
    /// Tier-specific proof binding `(enc_x25519_pk, enc_xwing_pk, enclave_signing_pk)` to the TEE/proof.
    pub binding: SessionKeyBinding,
}

impl AttestedSessionKeyBundle {
    /// Canonical nonce/challenge bytes committed in the hardware quote / OIDC nonce / ZK public input.
    pub fn key_binding_digest_hex(&self) -> String {
        let mut h = Sha3_256::new();
        h.update(b"dreamcomp-session-key-binding-v1\0");
        h.update(self.compiler_measurement.as_bytes());
        h.update(b"\0");
        h.update(self.enc_x25519_pk_b64.as_bytes());
        h.update(b"\0");
        if let Some(xw) = &self.enc_xwing_pk_b64 {
            h.update(xw.as_bytes());
        }
        h.update(b"\0");
        h.update(self.enclave_signing_pk_b64.as_bytes());
        hex::encode(h.finalize())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SessionKeyBinding {
    DevMock {
        self_sig_b64: String,
    },
    Tier1GcpConfidentialSpace {
        oidc_jwt: String,
        image_digest: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        jwks_json: Option<String>,
    },
    Tier2CryptographicProof {
        scheme_id: String,
        verifier_vk_hash: String,
        proof_b64: String,
    },
}

/// Provider abstraction for enclave-side attestation emission and session key binding.
pub trait AttestationProvider: Send + Sync {
    fn trust_tier(&self) -> TrustTier;
    fn compiler_measurement(&self) -> &str;
    fn bind_session_keys(
        &self,
        enc_x25519_pk: &[u8; 32],
        enc_xwing_pk: Option<&[u8]>,
        signing_vk: &Ed25519Vk,
    ) -> Result<AttestedSessionKeyBundle, AttestError>;

    fn sign_claims(
        &self,
        claims: &CompiledAttestationClaims,
    ) -> Result<AttestationEnvelope, AttestError>;
}

/// Verifier abstraction used by the open-source client before releasing source
/// and after receiving compiled artifacts.
pub trait AttestationVerifier: Send + Sync {
    fn supported_tier(&self) -> TrustTier;

    fn verify_session_keys(
        &self,
        bundle: &AttestedSessionKeyBundle,
        policy: &VerificationPolicy,
    ) -> Result<(), AttestError>;

    fn verify_envelope(
        &self,
        envelope: &AttestationEnvelope,
        policy: &VerificationPolicy,
    ) -> Result<(), AttestError>;
}

/// Supported compilation output targets backed by `../jsaw/`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompileTarget {
    WasmGc,
    WasmCoreGc,
    WasmNanoMvp,
    CNano,
    CCoreGc,
    RustNano,
    RustCoreGc,
    MinibcNano,
    MinibcCoreGc,
}

impl CompileTarget {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::WasmGc => "wasm_gc",
            Self::WasmCoreGc => "wasm_coregc",
            Self::WasmNanoMvp => "wasm_nano_mvp",
            Self::CNano => "c_nano",
            Self::CCoreGc => "c_coregc",
            Self::RustNano => "rust_nano",
            Self::RustCoreGc => "rust_coregc",
            Self::MinibcNano => "minibc_nano",
            Self::MinibcCoreGc => "minibc_coregc",
        }
    }
}

/// Complete compilation request processed inside the confidential compiler.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AttestedCompileRequest {
    pub entry: String,
    /// Relative path -> UTF-8 ESM source.
    pub modules: BTreeMap<String, String>,
    /// Relative `.wasm` path -> raw wasm binary bytes.
    #[serde(default)]
    pub wasm_members: BTreeMap<String, Vec<u8>>,
    /// Relative module path (`.js`/`.ts`/`.mjs`/`.wasm`) -> detached signature.
    #[serde(default)]
    pub signatures: BTreeMap<String, ModuleSignature>,
    /// Policy enforced inside the TEE (trusted signers, exclusives, external hashes).
    pub policy: AccessControlPolicy,
    /// Caller-supplied external code hashes (`external_id` -> sha3-256 hex).
    #[serde(default)]
    pub supplied_external_hashes: BTreeMap<String, String>,
    /// Host FFI manifest passed through to `portal_jsc_waffle::ConvertOptions`.
    #[serde(default)]
    pub ffi: serde_json::Value,
    /// Named `jsaw` assumptions (`no-jit`, `no-monkeypatching`, etc.).
    #[serde(default)]
    pub assumptions: Vec<String>,
    pub target: CompileTarget,
    /// Optional explicit Unix timestamp for signature expiry checks.
    #[serde(default)]
    pub now_unix_secs: Option<u64>,
}

/// Compiled output produced by the enclave alongside its signed attestation envelope.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AttestedCompileResult {
    pub target: CompileTarget,
    pub artifact_bytes: Vec<u8>,
    /// Textual representation when emitting C or Rust (same bytes as `artifact_bytes` in UTF-8).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact_text: Option<String>,
    pub exports: Vec<String>,
    pub envelope: AttestationEnvelope,
    /// Diagnostic summary of `~attest` calls folded during compilation.
    pub folded_attestations: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ed25519_and_slh_dsa_module_signatures_verify_and_reject_tamper() {
        let mut rng = rand::rng();
        let ed_sk = ed25519_dalek::SigningKey::generate(&mut rng);
        let ed_vk = ed_sk.verifying_key();

        let slh_sk =
            SlhSigningKey::<Shake128f>::slh_keygen_internal(&[1u8; 16], &[2u8; 16], &[3u8; 16]);
        let slh_vk = slh_dsa::signature::Keypair::verifying_key(&slh_sk);

        let src = b"export function run() { return 42; }";
        let path = "main.js";
        let digest = hash_module_bytes(path, src);

        let claims = ModuleClaims {
            version: 1,
            module_path: path.into(),
            content_sha3_256: digest.clone(),
            capabilities: vec![CapabilitySpec {
                name: "hw:pio0".into(),
                exclusive: true,
            }],
            allowed_externals: BTreeMap::from([(
                "ffi:pio_load".into(),
                hash_external_bytes("ffi:pio_load", b"pio_v1"),
            )]),
            not_before: 0,
            exp: 0,
            subject: "test".into(),
        };

        let ed_sig = ModuleSignature::sign_ed25519("ed-1", &ed_sk, &claims).unwrap();
        let slh_sig = ModuleSignature::sign_slh_dsa("slh-1", &slh_sk, &claims).unwrap();
        let keys = vec![
            TrustedSignerKey::from_ed25519("ed-1", &ed_vk),
            TrustedSignerKey::from_slh_dsa("slh-1", &slh_vk),
        ];

        assert!(ed_sig.verify(path, src, &keys, 100).is_ok());
        assert!(slh_sig.verify(path, src, &keys, 100).is_ok());
        assert!(
            ed_sig
                .verify(path, b"export function run() { return 99; }", &keys, 100)
                .is_err()
        );
        assert!(ed_sig.verify("other.js", src, &keys, 100).is_err());
    }

    #[test]
    fn exclusive_access_and_external_hashing_enforced() {
        let mut rng = rand::rng();
        let sk = ed25519_dalek::SigningKey::generate(&mut rng);
        let vk = sk.verifying_key();
        let ext_hash = hash_external_bytes("wasm:env:gpio_write", b"gpio-driver-v1");

        let a_src = b"import { gpio_write } from 'wasm:env'; export function a() {}";
        let b_src = b"import { gpio_write } from 'wasm:env'; export function b() {}";

        let claims_a = ModuleClaims {
            version: 1,
            module_path: "a.js".into(),
            content_sha3_256: hash_module_bytes("a.js", a_src),
            capabilities: vec![CapabilitySpec {
                name: "wasm:env:gpio_write".into(),
                exclusive: true,
            }],
            allowed_externals: BTreeMap::from([("wasm:env:gpio_write".into(), ext_hash.clone())]),
            not_before: 0,
            exp: 0,
            subject: "a".into(),
        };
        let claims_b = ModuleClaims {
            version: 1,
            module_path: "b.js".into(),
            content_sha3_256: hash_module_bytes("b.js", b_src),
            capabilities: vec![CapabilitySpec {
                name: "wasm:env:gpio_write".into(),
                exclusive: true,
            }],
            allowed_externals: BTreeMap::from([("wasm:env:gpio_write".into(), ext_hash.clone())]),
            not_before: 0,
            exp: 0,
            subject: "b".into(),
        };

        let policy = AccessControlPolicy {
            trusted_signers: vec![TrustedSignerKey::from_ed25519("k1", &vk)],
            allow_unsigned_pure_modules: false,
            exclusive_capabilities: BTreeSet::new(),
            externals: BTreeMap::from([(
                "wasm:env:gpio_write".into(),
                ExternalCodeRecord {
                    external_id: "wasm:env:gpio_write".into(),
                    code_sha3_256: ext_hash.clone(),
                    exclusive: true,
                },
            )]),
            require_pinned_external_hashes: true,
        };

        let modules = BTreeMap::from([
            ("a.js".into(), a_src.to_vec()),
            ("b.js".into(), b_src.to_vec()),
        ]);
        let sigs = BTreeMap::from([
            (
                "a.js".into(),
                ModuleSignature::sign_ed25519("k1", &sk, &claims_a).unwrap(),
            ),
            (
                "b.js".into(),
                ModuleSignature::sign_ed25519("k1", &sk, &claims_b).unwrap(),
            ),
        ]);
        let verified = policy.verify_modules(&modules, &sigs, 100).unwrap();

        let single = vec![CapabilityUsage {
            module_path: "a.js".into(),
            capability: "wasm:env:gpio_write".into(),
            external_id: Some("wasm:env:gpio_write".into()),
            exclusive: false,
        }];
        let supplied = BTreeMap::from([("wasm:env:gpio_write".into(), ext_hash)]);
        assert!(policy.enforce_usages(&verified, &single, &supplied).is_ok());

        let conflict = vec![
            CapabilityUsage {
                module_path: "a.js".into(),
                capability: "wasm:env:gpio_write".into(),
                external_id: Some("wasm:env:gpio_write".into()),
                exclusive: false,
            },
            CapabilityUsage {
                module_path: "b.js".into(),
                capability: "wasm:env:gpio_write".into(),
                external_id: Some("wasm:env:gpio_write".into()),
                exclusive: false,
            },
        ];
        assert!(matches!(
            policy.enforce_usages(&verified, &conflict, &supplied),
            Err(AttestError::ExclusiveCapabilityConflict { .. })
        ));

        let bad_hash = BTreeMap::from([("wasm:env:gpio_write".into(), "deadbeef".into())]);
        assert!(matches!(
            policy.enforce_usages(&verified, &single, &bad_hash),
            Err(AttestError::ExternalHashMismatch { .. })
        ));
    }
}

// ============================================================================
// Post-Quantum Ecash & EVM Permit Payment Schema (Wire Contracts)
// ============================================================================

/// Pricing schedule advertised by a Mint / TEE compiler enclave.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PricingSchedule {
    /// Unit asset label (e.g. `"usdc_micro"` where 1 unit = 10^-6 USDC).
    pub unit_asset: String,
    pub unit_decimals: u8,
    /// Fixed base cost per compile job.
    pub base_units: u64,
    /// Incremental cost per 1 KiB (rounded up) of module + wasm source bytes.
    pub per_kib_units: u64,
    /// Incremental cost per module or `.wasm` member.
    pub per_module_units: u64,
    /// Target-specific multiplier in basis points (10_000 = 1.0x).
    #[serde(default)]
    pub target_bps: BTreeMap<String, u64>,
}

impl Default for PricingSchedule {
    fn default() -> Self {
        Self {
            unit_asset: "usdc_micro".into(),
            unit_decimals: 6,
            base_units: 1_000,       // $0.001 base
            per_kib_units: 100,      // $0.0001 / KiB
            per_module_units: 250,   // $0.00025 / module
            target_bps: BTreeMap::from([
                ("wasm_nano_mvp".into(), 10_000),
                ("wasm_gc".into(), 10_000),
                ("wasm_coregc".into(), 10_500),
                ("c_nano".into(), 12_500),
                ("c_coregc".into(), 13_000),
                ("rust_nano".into(), 12_500),
                ("rust_coregc".into(), 13_000),
                ("minibc_nano".into(), 11_000),
                ("minibc_coregc".into(), 11_500),
            ]),
        }
    }
}

impl PricingSchedule {
    pub fn quote(&self, req: &AttestedCompileRequest) -> u64 {
        let total_bytes: usize = req.modules.values().map(|s| s.len()).sum::<usize>()
            + req.wasm_members.values().map(|b| b.len()).sum::<usize>();
        let kib = (total_bytes as u64).div_ceil(1024);
        let mod_count = (req.modules.len() + req.wasm_members.len()) as u64;
        let raw = self
            .base_units
            .saturating_add(kib.saturating_mul(self.per_kib_units))
            .saturating_add(mod_count.saturating_mul(self.per_module_units));
        let bps = self
            .target_bps
            .get(req.target.as_str())
            .copied()
            .unwrap_or(10_000);
        raw.saturating_mul(bps).div_ceil(10_000).max(1)
    }
}

/// Supported EVM chain + settlement address advertised by the Mint.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MintSettlementEndpoint {
    pub chain_id: u64,
    pub caip2: String,
    pub token_address: String,
    pub recipient_address: String,
    /// Number of ecash units minted per 1 smallest token unit (e.g. `1` for USDC 10^-6).
    pub units_per_token_base_unit: u64,
    pub min_token_units: u64,
    pub max_token_units: u64,
}

/// Mint parameters & PQ ecash public keysets advertised before permit redemption.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MintParamsResponse {
    pub keysets: Vec<dreamcomp_ecash::EcashKeysetInfo>,
    pub settlement_endpoints: Vec<MintSettlementEndpoint>,
    pub pricing: PricingSchedule,
    pub min_confirmations: BTreeMap<u64, u64>,
}

/// Encrypted request sent by an agent to redeem an Ethereum/Base permit for PQ ecash.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RedeemPermitRequest {
    pub permit: dreamcomp_evm_permits::EvmPermitPayload,
    pub mint_request: dreamcomp_ecash::EcashMintRequest,
    #[serde(default)]
    pub now_unix_secs: Option<u64>,
}

/// Encrypted response returned by the Mint containing settlement receipt + blinded ecash response.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RedeemPermitResponse {
    pub settlement: dreamcomp_evm_permits::SettlementReceipt,
    pub mint_response: dreamcomp_ecash::EcashMintResponse,
}

/// Envelope for a paid encrypted compile request (`AttestedCompileRequest` + optional PQ ecash spend).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PaidCompileRequest {
    pub compile: AttestedCompileRequest,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub payment: Option<dreamcomp_ecash::EcashSpendAttachment>,
}

/// Envelope for a paid encrypted compile response (`AttestedCompileResult` + optional unlinkable refund).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PaidCompileResult {
    pub result: AttestedCompileResult,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub payment_receipt: Option<dreamcomp_ecash::EcashSpendReceipt>,
}

/// Canonical SHA3-256 digest of an [`AttestedCompileRequest`] used to bind `VOLE-ACT`/`PoMFRIT`
/// spend proofs to the exact compilation payload and prevent spend-proof substitution.
pub fn compute_compile_request_digest(req: &AttestedCompileRequest) -> [u8; 32] {
    let bytes = serde_json::to_vec(req).unwrap_or_default();
    let mut h = Sha3_256::new();
    h.update(b"dreamcomp-compile-req-v1\0");
    h.update(&bytes);
    h.finalize().into()
}
