//! Open-sourcable client library for DreamComp attested TEE compilation.
//!
//! Contains zero proprietary secrets, zero hidden network calls, and supports
//! swappable [`AttestationVerifier`] implementations across Tier 1 (GCP
//! Confidential Space) and Tier 2 (cryptographic / ZK proof verification).

use std::io::{BufRead, BufReader, Write};
use std::net::TcpStream;

use dreamcomp_attest_core::{
    AccessControlPolicy, AttestError, AttestationEnvelope, AttestationVerifier,
    AttestedCompileRequest, AttestedCompileResult, AttestedSessionKeyBundle, CapabilitySpec,
    CompileTarget, ModuleClaims, ModuleSignature, TrustTier, VerificationPolicy,
    hash_module_bytes,
};
use dreamcomp_crypto_transport::{
    ClientResponseKeypair, SealedPayload, TransportError, seal_to_enclave,
};
use serde::{Deserialize, Serialize};
use sha3::{Digest, Sha3_256};
use slh_dsa::{Shake128f, SigningKey as SlhSigningKey};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ClientError {
    #[error("attestation verification failed: {0}")]
    Attest(#[from] AttestError),

    #[error("transport encryption failed: {0}")]
    Transport(#[from] TransportError),

    #[error("enclave RPC error: {0}")]
    Rpc(String),

    #[error("artifact integrity mismatch: expected {expected}, got {actual}")]
    ArtifactDigestMismatch { expected: String, actual: String },

    #[error("no verifier registered for trust tier {0:?}")]
    UnsupportedTrustTier(TrustTier),

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
}

/// Wire RPC request (matches `dreamcomp-enclave-server` NDJSON protocol).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum WireRpcRequest {
    GetAttestation,
    CompileSealed { sealed: SealedPayload },
}

/// Wire RPC response.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum WireRpcResponse {
    Attestation { bundle: AttestedSessionKeyBundle },
    CompileResult { sealed: SealedPayload },
    Error { message: String },
}

/// Registry of tier-specific attestation verifiers so the client can swap or
/// upgrade seamlessly between GCP Confidential Space (Tier 1) and ZK/VC (Tier 2).
#[derive(Default)]
pub struct VerifierRegistry {
    verifiers: Vec<Box<dyn AttestationVerifier>>,
}

impl VerifierRegistry {
    pub fn new() -> Self {
        Self {
            verifiers: Vec::new(),
        }
    }

    pub fn register<V: AttestationVerifier + 'static>(&mut self, verifier: V) {
        self.verifiers.push(Box::new(verifier));
    }

    pub fn for_tier(&self, tier: TrustTier) -> Result<&dyn AttestationVerifier, ClientError> {
        self.verifiers
            .iter()
            .find(|v| v.supported_tier() == tier)
            .map(|v| v.as_ref())
            .ok_or(ClientError::UnsupportedTrustTier(tier))
    }

    pub fn verify_session_keys(
        &self,
        bundle: &AttestedSessionKeyBundle,
        policy: &VerificationPolicy,
    ) -> Result<(), ClientError> {
        if bundle.trust_tier < policy.min_trust_tier {
            return Err(AttestError::AttestationRejected(format!(
                "enclave tier {:?} below policy minimum {:?}",
                bundle.trust_tier, policy.min_trust_tier
            ))
            .into());
        }
        let verifier = self.for_tier(bundle.trust_tier)?;
        verifier.verify_session_keys(bundle, policy)?;
        Ok(())
    }

    pub fn verify_result(
        &self,
        result: &AttestedCompileResult,
        policy: &VerificationPolicy,
    ) -> Result<(), ClientError> {
        if result.envelope.claims.trust_tier < policy.min_trust_tier {
            return Err(AttestError::AttestationRejected(format!(
                "artifact attestation tier {:?} below policy minimum {:?}",
                result.envelope.claims.trust_tier, policy.min_trust_tier
            ))
            .into());
        }
        let verifier = self.for_tier(result.envelope.claims.trust_tier)?;
        verifier.verify_envelope(&result.envelope, policy)?;

        let actual_digest = hex::encode(Sha3_256::digest(&result.artifact_bytes));
        if actual_digest != result.envelope.claims.artifact_sha3_256 {
            return Err(ClientError::ArtifactDigestMismatch {
                expected: result.envelope.claims.artifact_sha3_256.clone(),
                actual: actual_digest,
            });
        }
        Ok(())
    }
}

/// Abstract transport endpoint so tests can run in-memory and CLI can run over TCP.
pub trait EnclaveEndpoint {
    fn fetch_attestation(&mut self) -> Result<AttestedSessionKeyBundle, ClientError>;
    fn submit_sealed_compile(
        &mut self,
        sealed: SealedPayload,
    ) -> Result<SealedPayload, ClientError>;
}

/// Plain TCP NDJSON endpoint client (intended over mTLS/TLS tunnel or localhost confidential proxy).
pub struct TcpEnclaveEndpoint {
    addr: String,
}

impl TcpEnclaveEndpoint {
    pub fn new(addr: impl Into<String>) -> Self {
        Self { addr: addr.into() }
    }

    fn call(&mut self, req: &WireRpcRequest) -> Result<WireRpcResponse, ClientError> {
        let mut stream = TcpStream::connect(&self.addr)?;
        let mut line = serde_json::to_string(req)?;
        line.push('\n');
        stream.write_all(line.as_bytes())?;
        stream.flush()?;

        let mut reader = BufReader::new(stream);
        let mut resp_line = String::new();
        reader.read_line(&mut resp_line)?;
        let resp: WireRpcResponse = serde_json::from_str(resp_line.trim())?;
        Ok(resp)
    }
}

impl EnclaveEndpoint for TcpEnclaveEndpoint {
    fn fetch_attestation(&mut self) -> Result<AttestedSessionKeyBundle, ClientError> {
        match self.call(&WireRpcRequest::GetAttestation)? {
            WireRpcResponse::Attestation { bundle } => Ok(bundle),
            WireRpcResponse::Error { message } => Err(ClientError::Rpc(message)),
            _ => Err(ClientError::Rpc(
                "unexpected response to GetAttestation".into(),
            )),
        }
    }

    fn submit_sealed_compile(
        &mut self,
        sealed: SealedPayload,
    ) -> Result<SealedPayload, ClientError> {
        match self.call(&WireRpcRequest::CompileSealed { sealed })? {
            WireRpcResponse::CompileResult { sealed } => Ok(sealed),
            WireRpcResponse::Error { message } => Err(ClientError::Rpc(message)),
            _ => Err(ClientError::Rpc(
                "unexpected response to CompileSealed".into(),
            )),
        }
    }
}

/// Open-source client flow:
/// 1. Fetch enclave attestation bundle.
/// 2. Verify attestation BEFORE encrypting any source plaintext.
/// 3. Encrypt [`AttestedCompileRequest`] using hybrid X25519 + X-Wing KEM.
/// 4. Decrypt [`AttestedCompileResult`] and verify [`AttestationEnvelope`] + artifact hash.
pub fn compile_via_enclave<E: EnclaveEndpoint>(
    endpoint: &mut E,
    verifiers: &VerifierRegistry,
    verification_policy: &VerificationPolicy,
    request: &AttestedCompileRequest,
) -> Result<AttestedCompileResult, ClientError> {
    let bundle = endpoint.fetch_attestation()?;
    verifiers.verify_session_keys(&bundle, verification_policy)?;

    let reply_kp = ClientResponseKeypair::generate();
    let sealed_req = seal_to_enclave(&bundle, request, &reply_kp)?;
    let sealed_resp = endpoint.submit_sealed_compile(sealed_req)?;

    let result: AttestedCompileResult = reply_kp.open_response(&sealed_resp)?;
    verifiers.verify_result(&result, verification_policy)?;
    Ok(result)
}

/// Helper for building and signing an ESM / `.wasm` module claim with Ed25519.
pub fn sign_module_ed25519(
    key_id: impl Into<String>,
    signing_key: &ed25519_dalek::SigningKey,
    module_path: &str,
    content_bytes: &[u8],
    capabilities: Vec<CapabilitySpec>,
    allowed_externals: std::collections::BTreeMap<String, String>,
) -> Result<ModuleSignature, ClientError> {
    let claims = ModuleClaims {
        version: 1,
        module_path: module_path.to_owned(),
        content_sha3_256: hash_module_bytes(module_path, content_bytes),
        capabilities,
        allowed_externals,
        not_before: 0,
        exp: 0,
        subject: String::new(),
    };
    Ok(ModuleSignature::sign_ed25519(key_id, signing_key, &claims)?)
}

/// Helper for building and signing an ESM / `.wasm` module claim with SLH-DSA-SHAKE-128f.
pub fn sign_module_slh_dsa(
    key_id: impl Into<String>,
    signing_key: &SlhSigningKey<Shake128f>,
    module_path: &str,
    content_bytes: &[u8],
    capabilities: Vec<CapabilitySpec>,
    allowed_externals: std::collections::BTreeMap<String, String>,
) -> Result<ModuleSignature, ClientError> {
    let claims = ModuleClaims {
        version: 1,
        module_path: module_path.to_owned(),
        content_sha3_256: hash_module_bytes(module_path, content_bytes),
        capabilities,
        allowed_externals,
        not_before: 0,
        exp: 0,
        subject: String::new(),
    };
    Ok(ModuleSignature::sign_slh_dsa(key_id, signing_key, &claims)?)
}

pub fn verify_detached_envelope(
    verifiers: &VerifierRegistry,
    policy: &VerificationPolicy,
    envelope: &AttestationEnvelope,
    artifact_bytes: &[u8],
) -> Result<(), ClientError> {
    let verifier = verifiers.for_tier(envelope.claims.trust_tier)?;
    verifier.verify_envelope(envelope, policy)?;
    let actual = hex::encode(Sha3_256::digest(artifact_bytes));
    if actual != envelope.claims.artifact_sha3_256 {
        return Err(ClientError::ArtifactDigestMismatch {
            expected: envelope.claims.artifact_sha3_256.clone(),
            actual,
        });
    }
    Ok(())
}

pub fn parse_target(s: &str) -> Option<CompileTarget> {
    match s {
        "wasm_gc" | "wasmgc" => Some(CompileTarget::WasmGc),
        "wasm_coregc" | "coregc" => Some(CompileTarget::WasmCoreGc),
        "wasm_nano_mvp" | "nano_mvp" | "nano" => Some(CompileTarget::WasmNanoMvp),
        "c_nano" | "c" => Some(CompileTarget::CNano),
        "c_coregc" => Some(CompileTarget::CCoreGc),
        "rust_nano" | "rust" => Some(CompileTarget::RustNano),
        "rust_coregc" => Some(CompileTarget::RustCoreGc),
        "minibc_nano" | "minibc" => Some(CompileTarget::MinibcNano),
        "minibc_coregc" => Some(CompileTarget::MinibcCoreGc),
        _ => None,
    }
}

/// Inspectable summary of an [`AccessControlPolicy`] for `--dry-run`.
pub fn summarize_policy_json(policy: &AccessControlPolicy) -> Result<String, ClientError> {
    Ok(serde_json::to_string_pretty(policy)?)
}
