//! Open-sourcable client library for DreamComp attested TEE compilation & PQ ecash payments.
//!
//! Contains zero proprietary secrets, zero hidden network calls, and supports
//! swappable [`AttestationVerifier`] implementations across Tier 1 (GCP
//! Confidential Space) and Tier 2 (cryptographic / ZK proof verification),
//! plus Ethereum/Base permit redemption and post-quantum `VOLE-ACT` / `PoMFRIT`
//! unlinkable ecash spending.

use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::net::TcpStream;
use std::path::Path;

use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use dreamcomp_attest_core::{
    AccessControlPolicy, AttestError, AttestationEnvelope, AttestationVerifier,
    AttestedCompileRequest, AttestedCompileResult, AttestedSessionKeyBundle, CapabilitySpec,
    CompileTarget, MintParamsResponse, ModuleClaims, ModuleSignature, PaidCompileRequest,
    PaidCompileResult, RedeemPermitRequest, RedeemPermitResponse, TrustTier, VerificationPolicy,
    compute_compile_request_digest, hash_module_bytes,
};
use dreamcomp_crypto_transport::{
    ClientResponseKeypair, SealedPayload, TransportError, seal_to_enclave,
};
use dreamcomp_ecash::{
    EcashError, EcashKeysetInfo, EcashSchemeId, EcashSpendAttachment, PendingPomfritCoin,
    PomfritClient, VoleActClient, act, compute_spend_challenge_digest,
};
use dreamcomp_evm_permits::{
    EvmPermitPayload, PayerSignatureKind, PermitError, derive_erc3009_mint_nonce, format_address,
    format_bytes32, parse_address,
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

    #[error("ecash error: {0}")]
    Ecash(#[from] EcashError),

    #[error("permit error: {0}")]
    Permit(#[from] PermitError),

    #[error("enclave RPC error: {0}")]
    Rpc(String),

    #[error("artifact integrity mismatch: expected {expected}, got {actual}")]
    ArtifactDigestMismatch { expected: String, actual: String },

    #[error("no verifier registered for trust tier {0:?}")]
    UnsupportedTrustTier(TrustTier),

    #[error("wallet error: {0}")]
    Wallet(String),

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
    GetMintParams,
    RedeemPermitSealed { sealed: SealedPayload },
    CompileSealed { sealed: SealedPayload },
    CompilePaidSealed { sealed: SealedPayload },
}

/// Wire RPC response.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum WireRpcResponse {
    Attestation { bundle: AttestedSessionKeyBundle },
    MintParams { params: MintParamsResponse },
    RedeemPermitResult { sealed: SealedPayload },
    CompileResult { sealed: SealedPayload },
    PaidCompileResult { sealed: SealedPayload },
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
        let actual = hex::encode(Sha3_256::digest(&result.artifact_bytes));
        if actual != result.envelope.claims.artifact_sha3_256 {
            return Err(ClientError::ArtifactDigestMismatch {
                expected: result.envelope.claims.artifact_sha3_256.clone(),
                actual,
            });
        }
        Ok(())
    }
}

pub trait EnclaveEndpoint {
    fn fetch_attestation(&mut self) -> Result<AttestedSessionKeyBundle, ClientError>;
    fn submit_sealed_compile(
        &mut self,
        sealed: SealedPayload,
    ) -> Result<SealedPayload, ClientError>;

    fn fetch_mint_params(&mut self) -> Result<MintParamsResponse, ClientError> {
        Err(ClientError::Rpc(
            "endpoint does not implement GetMintParams".into(),
        ))
    }

    fn submit_sealed_redeem_permit(
        &mut self,
        _sealed: SealedPayload,
    ) -> Result<SealedPayload, ClientError> {
        Err(ClientError::Rpc(
            "endpoint does not implement RedeemPermitSealed".into(),
        ))
    }

    fn submit_sealed_paid_compile(
        &mut self,
        _sealed: SealedPayload,
    ) -> Result<SealedPayload, ClientError> {
        Err(ClientError::Rpc(
            "endpoint does not implement CompilePaidSealed".into(),
        ))
    }
}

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
        if resp_line.trim().is_empty() {
            return Err(ClientError::Rpc("enclave closed connection without response".into()));
        }
        Ok(serde_json::from_str(&resp_line)?)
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

    fn fetch_mint_params(&mut self) -> Result<MintParamsResponse, ClientError> {
        match self.call(&WireRpcRequest::GetMintParams)? {
            WireRpcResponse::MintParams { params } => Ok(params),
            WireRpcResponse::Error { message } => Err(ClientError::Rpc(message)),
            _ => Err(ClientError::Rpc(
                "unexpected response to GetMintParams".into(),
            )),
        }
    }

    fn submit_sealed_redeem_permit(
        &mut self,
        sealed: SealedPayload,
    ) -> Result<SealedPayload, ClientError> {
        match self.call(&WireRpcRequest::RedeemPermitSealed { sealed })? {
            WireRpcResponse::RedeemPermitResult { sealed } => Ok(sealed),
            WireRpcResponse::Error { message } => Err(ClientError::Rpc(message)),
            _ => Err(ClientError::Rpc(
                "unexpected response to RedeemPermitSealed".into(),
            )),
        }
    }

    fn submit_sealed_paid_compile(
        &mut self,
        sealed: SealedPayload,
    ) -> Result<SealedPayload, ClientError> {
        match self.call(&WireRpcRequest::CompilePaidSealed { sealed })? {
            WireRpcResponse::PaidCompileResult { sealed } => Ok(sealed),
            WireRpcResponse::Error { message } => Err(ClientError::Rpc(message)),
            _ => Err(ClientError::Rpc(
                "unexpected response to CompilePaidSealed".into(),
            )),
        }
    }
}

/// Open-source client flow (unmetered/dev endpoint):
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

// ============================================================================
// Persistent Crash-Safe PQ Ecash Wallet & Paid Compile / Permit Mint Flow
// ============================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VoleActWalletEntry {
    pub keyset: EcashKeysetInfo,
    /// Serialized `act::Credential` (`CREDENTIAL_BYTES`, base64url).
    pub credential_b64: String,
    pub balance_units: u64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct EcashWalletFile {
    pub version: u32,
    #[serde(default)]
    pub vole_act_credentials: Vec<VoleActWalletEntry>,
    #[serde(default)]
    pub pomfrit_coins: Vec<PendingPomfritCoin>,
}

impl EcashWalletFile {
    pub fn new() -> Self {
        Self {
            version: 1,
            vole_act_credentials: Vec::new(),
            pomfrit_coins: Vec::new(),
        }
    }

    pub fn load_or_create(path: impl AsRef<Path>) -> Result<Self, ClientError> {
        let p = path.as_ref();
        if !p.exists() {
            return Ok(Self::new());
        }
        let data = fs::read(p)?;
        Ok(serde_json::from_slice(&data)?)
    }

    pub fn save_atomic(&self, path: impl AsRef<Path>) -> Result<(), ClientError> {
        let p = path.as_ref();
        if let Some(parent) = p.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let tmp = p.with_extension("tmp");
        let bytes = serde_json::to_vec_pretty(self)?;
        fs::write(&tmp, bytes)?;
        fs::rename(&tmp, p)?;
        Ok(())
    }

    pub fn total_vole_act_balance(&self) -> u64 {
        self.vole_act_credentials
            .iter()
            .fold(0u64, |acc, c| acc.saturating_add(c.balance_units))
    }

    pub fn total_pomfrit_balance(&self) -> u64 {
        self.pomfrit_coins
            .iter()
            .fold(0u64, |acc, c| acc.saturating_add(c.denomination))
    }
}

/// Mint a `VOLE-ACT` credential from an EVM permit (`ERC-3009` / `Permit2` / `EIP-2612`)
/// over the attested encrypted TEE channel.
pub fn mint_vole_act_with_permit<E: EnclaveEndpoint, F>(
    endpoint: &mut E,
    verifiers: &VerifierRegistry,
    verification_policy: &VerificationPolicy,
    wallet: &mut EcashWalletFile,
    chain_id: u64,
    payer_address: &str,
    amount_base_units: u64,
    valid_after: u64,
    valid_before: u64,
    sign_permit: F,
) -> Result<RedeemPermitResponse, ClientError>
where
    F: FnOnce(&mut EvmPermitPayload) -> Result<(), ClientError>,
{
    let bundle = endpoint.fetch_attestation()?;
    verifiers.verify_session_keys(&bundle, verification_policy)?;
    let params = endpoint.fetch_mint_params()?;

    let keyset = params
        .keysets
        .iter()
        .find(|k| k.scheme == EcashSchemeId::VoleActV1)
        .ok_or_else(|| ClientError::Wallet("mint does not advertise a VoleActV1 keyset".into()))?
        .clone();
    let ep = params
        .settlement_endpoints
        .iter()
        .find(|e| e.chain_id == chain_id)
        .ok_or_else(|| {
            ClientError::Wallet(format!("mint does not support chain_id {chain_id}"))
        })?
        .clone();

    let (pending, mint_request) = VoleActClient::begin_issue(&keyset)?;
    let commitment = mint_request.commitment_digest();
    let ctx_cred = keyset.ctx_cred()?;
    let recipient = parse_address(&ep.recipient_address)?;
    let mut salt = [0u8; 16];
    rand::Rng::fill_bytes(&mut rand::rng(), &mut salt);
    let nonce = derive_erc3009_mint_nonce(chain_id, &recipient, &commitment, &ctx_cred, &salt);

    let mut permit = EvmPermitPayload::Erc3009 {
        chain_id,
        token_address: ep.token_address,
        from: format_address(&parse_address(payer_address)?),
        to: format_address(&recipient),
        value: u128::from(amount_base_units),
        valid_after,
        valid_before,
        nonce_hex: format_bytes32(&nonce),
        client_salt_hex: format!("0x{}", hex::encode(salt)),
        signature_kind: PayerSignatureKind::EoaSecp256k1,
        signature_hex: String::new(),
    };
    sign_permit(&mut permit)?;

    let redeem_req = RedeemPermitRequest {
        permit,
        mint_request,
        now_unix_secs: Some(valid_after.saturating_add(1)),
    };

    let reply_kp = ClientResponseKeypair::generate();
    let sealed_req = seal_to_enclave(&bundle, &redeem_req, &reply_kp)?;
    let sealed_resp = endpoint.submit_sealed_redeem_permit(sealed_req)?;
    let redeem_resp: RedeemPermitResponse = reply_kp.open_response(&sealed_resp)?;

    let vk = keyset.decode_act_vk()?;
    let cred = VoleActClient::finalize_issue(&pending, &keyset, &vk, &redeem_resp.mint_response)?;
    let bal = cred.balance().unwrap_or(0);
    wallet.vole_act_credentials.push(VoleActWalletEntry {
        keyset,
        credential_b64: URL_SAFE_NO_PAD.encode(cred.to_bytes()),
        balance_units: bal,
    });
    Ok(redeem_resp)
}

/// Compile via the attested TEE paying seamlessly with the wallet's `VOLE-ACT` PQ ecash
/// (automatically computes the quoted cost, attaches an unlinkable spend proof bound to
/// `enclave_binding_digest || compile_req_digest`, verifies the attestation envelope, and
/// updates the wallet with the unlinkable change refund).
pub fn compile_paid_via_enclave<E: EnclaveEndpoint>(
    endpoint: &mut E,
    verifiers: &VerifierRegistry,
    verification_policy: &VerificationPolicy,
    wallet: &mut EcashWalletFile,
    request: &AttestedCompileRequest,
) -> Result<PaidCompileResult, ClientError> {
    let bundle = endpoint.fetch_attestation()?;
    verifiers.verify_session_keys(&bundle, verification_policy)?;
    let params = endpoint.fetch_mint_params()?;
    let quote = params.pricing.quote(request);

    let idx = wallet
        .vole_act_credentials
        .iter()
        .position(|c| c.balance_units >= quote)
        .ok_or_else(|| {
            ClientError::Wallet(format!(
                "no VOLE-ACT credential has balance >= quoted cost {quote} {} units",
                params.pricing.unit_asset
            ))
        })?;

    // Atomically remove credential from wallet in memory before creating spend proof.
    let entry = wallet.vole_act_credentials.remove(idx);
    let cred_bytes = URL_SAFE_NO_PAD
        .decode(&entry.credential_b64)
        .map_err(|e| ClientError::Wallet(format!("bad credential base64: {e}")))?;
    let cred = act::Credential::from_bytes(&cred_bytes).map_err(EcashError::from)?;
    let vk = entry.keyset.decode_act_vk()?;

    let req_digest = compute_compile_request_digest(request);
    let challenge = compute_spend_challenge_digest(&bundle.key_binding_digest_hex(), &req_digest);

    let (pending_spend, attachment) =
        VoleActClient::begin_spend(&cred, &entry.keyset, &vk, quote, &challenge)?;

    let paid_req = PaidCompileRequest {
        compile: request.clone(),
        payment: Some(attachment),
    };

    let reply_kp = ClientResponseKeypair::generate();
    let sealed_req = seal_to_enclave(&bundle, &paid_req, &reply_kp)?;
    let sealed_resp = endpoint.submit_sealed_paid_compile(sealed_req)?;

    let paid_res: PaidCompileResult = reply_kp.open_response(&sealed_resp)?;
    verifiers.verify_result(&paid_res.result, verification_policy)?;

    if let Some(receipt) = &paid_res.payment_receipt {
        let updated = VoleActClient::finalize_spend(&pending_spend, &entry.keyset, &vk, receipt)?;
        let bal = updated.balance().unwrap_or(0);
        wallet.vole_act_credentials.push(VoleActWalletEntry {
            keyset: entry.keyset,
            credential_b64: URL_SAFE_NO_PAD.encode(updated.to_bytes()),
            balance_units: bal,
        });
    }

    Ok(paid_res)
}

/// Mint fixed-denomination `PoMFRIT` bearer coins from a permit.
pub fn mint_pomfrit_with_permit<E: EnclaveEndpoint, F>(
    endpoint: &mut E,
    verifiers: &VerifierRegistry,
    verification_policy: &VerificationPolicy,
    wallet: &mut EcashWalletFile,
    chain_id: u64,
    payer_address: &str,
    denomination: u64,
    count: usize,
    valid_after: u64,
    valid_before: u64,
    sign_permit: F,
) -> Result<RedeemPermitResponse, ClientError>
where
    F: FnOnce(&mut EvmPermitPayload) -> Result<(), ClientError>,
{
    let bundle = endpoint.fetch_attestation()?;
    verifiers.verify_session_keys(&bundle, verification_policy)?;
    let params = endpoint.fetch_mint_params()?;

    let keyset = params
        .keysets
        .iter()
        .find(|k| {
            k.scheme == EcashSchemeId::VolePomfritV1 && k.fixed_denomination == Some(denomination)
        })
        .ok_or_else(|| {
            ClientError::Wallet(format!(
                "mint does not advertise PoMFRIT keyset for denomination {denomination}"
            ))
        })?
        .clone();
    let ep = params
        .settlement_endpoints
        .iter()
        .find(|e| e.chain_id == chain_id)
        .ok_or_else(|| {
            ClientError::Wallet(format!("mint does not support chain_id {chain_id}"))
        })?
        .clone();

    let vk = keyset.decode_pomfrit_vk()?;
    let (states, mint_request) = PomfritClient::begin_issue_coins(&keyset, &vk, count)?;
    let commitment = mint_request.commitment_digest();
    let ctx_cred = keyset.ctx_cred()?;
    let recipient = parse_address(&ep.recipient_address)?;
    let mut salt = [0u8; 16];
    rand::Rng::fill_bytes(&mut rand::rng(), &mut salt);
    let nonce = derive_erc3009_mint_nonce(chain_id, &recipient, &commitment, &ctx_cred, &salt);

    let total_units = denomination
        .checked_mul(count as u64)
        .ok_or_else(|| ClientError::Wallet("coin total overflow".into()))?;
    let mut permit = EvmPermitPayload::Erc3009 {
        chain_id,
        token_address: ep.token_address,
        from: format_address(&parse_address(payer_address)?),
        to: format_address(&recipient),
        value: u128::from(total_units),
        valid_after,
        valid_before,
        nonce_hex: format_bytes32(&nonce),
        client_salt_hex: format!("0x{}", hex::encode(salt)),
        signature_kind: PayerSignatureKind::EoaSecp256k1,
        signature_hex: String::new(),
    };
    sign_permit(&mut permit)?;

    let redeem_req = RedeemPermitRequest {
        permit,
        mint_request,
        now_unix_secs: Some(valid_after.saturating_add(1)),
    };

    let reply_kp = ClientResponseKeypair::generate();
    let sealed_req = seal_to_enclave(&bundle, &redeem_req, &reply_kp)?;
    let sealed_resp = endpoint.submit_sealed_redeem_permit(sealed_req)?;
    let redeem_resp: RedeemPermitResponse = reply_kp.open_response(&sealed_resp)?;

    let coins = PomfritClient::store_issued_coins(&keyset, states, &redeem_resp.mint_response)?;
    wallet.pomfrit_coins.extend(coins);
    Ok(redeem_resp)
}

/// Pay for a compile job using fixed-denomination `PoMFRIT` bearer coins (stateless; no change).
pub fn compile_paid_with_pomfrit_via_enclave<E: EnclaveEndpoint>(
    endpoint: &mut E,
    verifiers: &VerifierRegistry,
    verification_policy: &VerificationPolicy,
    wallet: &mut EcashWalletFile,
    request: &AttestedCompileRequest,
) -> Result<PaidCompileResult, ClientError> {
    let bundle = endpoint.fetch_attestation()?;
    verifiers.verify_session_keys(&bundle, verification_policy)?;
    let params = endpoint.fetch_mint_params()?;
    let quote = params.pricing.quote(request);

    let first_keyset_id = wallet
        .pomfrit_coins
        .first()
        .map(|c| c.keyset_id.clone())
        .ok_or_else(|| ClientError::Wallet("wallet holds no PoMFRIT coins".into()))?;
    let keyset = params
        .keysets
        .iter()
        .find(|k| k.keyset_id == first_keyset_id)
        .ok_or_else(|| ClientError::Wallet("mint no longer advertises coin keyset".into()))?
        .clone();
    let vk = keyset.decode_pomfrit_vk()?;

    let mut chosen = Vec::new();
    let mut sum = 0u64;
    let mut remaining = Vec::new();
    for coin in wallet.pomfrit_coins.drain(..) {
        if coin.keyset_id == keyset.keyset_id && sum < quote {
            sum = sum.saturating_add(coin.denomination);
            chosen.push(coin);
        } else {
            remaining.push(coin);
        }
    }
    wallet.pomfrit_coins = remaining;
    if sum < quote {
        // Put coins back since we haven't finalized them to any challenge yet.
        wallet.pomfrit_coins.extend(chosen);
        return Err(ClientError::Wallet(format!(
            "insufficient PoMFRIT coins: have {sum}, need {quote}"
        )));
    }

    let req_digest = compute_compile_request_digest(request);
    let challenge = compute_spend_challenge_digest(&bundle.key_binding_digest_hex(), &req_digest);
    let attachment: EcashSpendAttachment =
        PomfritClient::spend_coins(&keyset, &vk, chosen, &challenge)?;

    let paid_req = PaidCompileRequest {
        compile: request.clone(),
        payment: Some(attachment),
    };
    let reply_kp = ClientResponseKeypair::generate();
    let sealed_req = seal_to_enclave(&bundle, &paid_req, &reply_kp)?;
    let sealed_resp = endpoint.submit_sealed_paid_compile(sealed_req)?;
    let paid_res: PaidCompileResult = reply_kp.open_response(&sealed_resp)?;
    verifiers.verify_result(&paid_res.result, verification_policy)?;
    Ok(paid_res)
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
