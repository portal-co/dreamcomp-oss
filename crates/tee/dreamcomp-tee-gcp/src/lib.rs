//! Tier 1 Confidential Computing Provider & Verifier: **GCP Confidential Space**.
//!
//! Inside a GCP Confidential Space VM (AMD SEV-SNP / Intel TDX):
//! - The enclave generates an ephemeral Ed25519 attestation-claims signing keypair
//!   and ephemeral X25519 + X-Wing decryption keys strictly in memory.
//! - The launcher socket (`/run/container_launcher/teeserver.sock`) issues a
//!   hardware-rooted OIDC JWT binding `audience` and `nonces = [digest]` where
//!   `digest = bundle.key_binding_digest_hex()`.
//!
//! The open-source client verifies the OIDC JWT signature (using Google Confidential
//! Space JWKS / RSA-RS256 or Ed25519 test-harness keys), checks `swname ==
//! "CONFIDENTIAL_SPACE"`, `secboot == true`, `dbgstat == "disabled"`, the pinned
//! `submods.container.image_digest`, and the nonce binding before encrypting any
//! source code to the enclave.

use std::collections::BTreeSet;
use std::io::{Read, Write};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;

use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use dreamcomp_attest_core::{
    AttestError, AttestationEnvelope, AttestationEvidence, AttestationProvider,
    AttestationVerifier, AttestedSessionKeyBundle, CompiledAttestationClaims, SessionKeyBinding,
    TrustTier, VerificationPolicy,
};
use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Default Confidential Space launcher token Unix socket path.
pub const DEFAULT_LAUNCHER_SOCKET: &str = "/run/container_launcher/teeserver.sock";
pub const CONFIDENTIAL_SPACE_SWNAME: &str = "CONFIDENTIAL_SPACE";

/// Subset of claims embedded in a GCP Confidential Space OIDC attestation JWT.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConfidentialSpaceJwtClaims {
    pub iss: String,
    pub aud: String,
    #[serde(default)]
    pub eat_nonce: Vec<String>,
    pub swname: String,
    #[serde(default)]
    pub hwmodel: String,
    #[serde(default)]
    pub secboot: bool,
    #[serde(default)]
    pub dbgstat: String,
    pub submods: ConfidentialSpaceSubmods,
    #[serde(default)]
    pub exp: u64,
    #[serde(default)]
    pub iat: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConfidentialSpaceSubmods {
    pub container: ConfidentialSpaceContainer,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConfidentialSpaceContainer {
    pub image_digest: String,
    #[serde(default)]
    pub image_reference: String,
}

/// Source of GCP Confidential Space OIDC tokens (live socket or injected for testing/mocking).
pub trait OidcTokenFetcher: Send + Sync {
    fn fetch_token(&self, audience: &str, nonces: &[String]) -> Result<String, AttestError>;
}

/// Real launcher socket fetcher talking HTTP/1.1 over `/run/container_launcher/teeserver.sock`.
#[derive(Clone, Debug)]
pub struct LauncherSocketFetcher {
    pub socket_path: PathBuf,
    pub audience: String,
}

impl Default for LauncherSocketFetcher {
    fn default() -> Self {
        Self {
            socket_path: PathBuf::from(DEFAULT_LAUNCHER_SOCKET),
            audience: "https://dreamcomp.attest/tee".to_owned(),
        }
    }
}

impl OidcTokenFetcher for LauncherSocketFetcher {
    fn fetch_token(&self, audience: &str, nonces: &[String]) -> Result<String, AttestError> {
        let mut stream = UnixStream::connect(&self.socket_path).map_err(|e| {
            AttestError::AttestationRejected(format!(
                "cannot connect to Confidential Space launcher socket {}: {e}",
                self.socket_path.display()
            ))
        })?;
        let body = serde_json::json!({
            "audience": audience,
            "token_type": "OIDC",
            "nonces": nonces,
        })
        .to_string();
        let req = format!(
            "POST /v1/token HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        stream
            .write_all(req.as_bytes())
            .map_err(|e| AttestError::AttestationRejected(format!("launcher write failed: {e}")))?;

        let mut raw = String::new();
        stream
            .read_to_string(&mut raw)
            .map_err(|e| AttestError::AttestationRejected(format!("launcher read failed: {e}")))?;

        let (_head, resp_body) = raw.split_once("\r\n\r\n").ok_or_else(|| {
            AttestError::AttestationRejected("malformed HTTP response from launcher socket".into())
        })?;
        let token = resp_body.trim();
        if token.split('.').count() != 3 {
            return Err(AttestError::AttestationRejected(
                "launcher socket did not return a compact JWT".into(),
            ));
        }
        Ok(token.to_owned())
    }
}

/// Tier-1 enclave provider backed by GCP Confidential Space.
pub struct GcpConfidentialSpaceProvider {
    pub compiler_measurement: String,
    pub image_digest: String,
    pub audience: String,
    pub signing_sk: SigningKey,
    pub fetcher: Box<dyn OidcTokenFetcher>,
}

impl GcpConfidentialSpaceProvider {
    pub fn from_launcher_socket(
        compiler_measurement: impl Into<String>,
        image_digest: impl Into<String>,
    ) -> Self {
        let mut rng = rand_bytes_rng();
        Self {
            compiler_measurement: compiler_measurement.into(),
            image_digest: image_digest.into(),
            audience: "https://dreamcomp.attest/tee".to_owned(),
            signing_sk: SigningKey::from_bytes(&rng()),
            fetcher: Box::new(LauncherSocketFetcher::default()),
        }
    }

    pub fn with_fetcher(
        compiler_measurement: impl Into<String>,
        image_digest: impl Into<String>,
        audience: impl Into<String>,
        signing_sk: SigningKey,
        fetcher: Box<dyn OidcTokenFetcher>,
    ) -> Self {
        Self {
            compiler_measurement: compiler_measurement.into(),
            image_digest: image_digest.into(),
            audience: audience.into(),
            signing_sk,
            fetcher,
        }
    }
}

fn rand_bytes_rng() -> impl FnMut() -> [u8; 32] {
    || {
        let mut out = [0u8; 32];
        // Deterministic-free OS randomness via std::collections::hash_map::RandomState fallback?
        // No: callers pass explicit SigningKey in production or use EnclaveDecryptionKeys/rand.
        // Keep this crate lean without extra rand dep by reading /dev/urandom on Unix.
        if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
            let _ = f.read_exact(&mut out);
        }
        out
    }
}

impl AttestationProvider for GcpConfidentialSpaceProvider {
    fn trust_tier(&self) -> TrustTier {
        TrustTier::Tier1GcpConfidentialSpace
    }

    fn compiler_measurement(&self) -> &str {
        &self.compiler_measurement
    }

    fn bind_session_keys(
        &self,
        enc_x25519_pk: &[u8; 32],
        enc_xwing_pk: Option<&[u8]>,
        signing_vk: &VerifyingKey,
    ) -> Result<AttestedSessionKeyBundle, AttestError> {
        let mut bundle = AttestedSessionKeyBundle {
            trust_tier: TrustTier::Tier1GcpConfidentialSpace,
            compiler_measurement: self.compiler_measurement.clone(),
            enc_x25519_pk_b64: URL_SAFE_NO_PAD.encode(enc_x25519_pk),
            enc_xwing_pk_b64: enc_xwing_pk.map(|b| URL_SAFE_NO_PAD.encode(b)),
            enclave_signing_pk_b64: URL_SAFE_NO_PAD.encode(signing_vk.to_bytes()),
            binding: SessionKeyBinding::Tier1GcpConfidentialSpace {
                oidc_jwt: String::new(),
                image_digest: self.image_digest.clone(),
                jwks_json: None,
            },
        };
        let nonce = bundle.key_binding_digest_hex();
        let jwt = self.fetcher.fetch_token(&self.audience, &[nonce])?;
        bundle.binding = SessionKeyBinding::Tier1GcpConfidentialSpace {
            oidc_jwt: jwt,
            image_digest: self.image_digest.clone(),
            jwks_json: None,
        };
        Ok(bundle)
    }

    fn sign_claims(
        &self,
        claims: &CompiledAttestationClaims,
    ) -> Result<AttestationEnvelope, AttestError> {
        let canonical = claims.canonical_bytes()?;
        let sig = self.signing_sk.sign(&canonical);
        // Note: `oidc_jwt` on the artifact carries the launcher attestation proving the
        // ephemeral `signing_sk` was issued inside the measured Confidential Space image.
        let nonce = hex::encode(Sha256::digest(self.signing_sk.verifying_key().to_bytes()));
        let oidc_jwt = self.fetcher.fetch_token(&self.audience, &[nonce])?;
        Ok(AttestationEnvelope {
            claims: claims.clone(),
            evidence: AttestationEvidence::Tier1GcpConfidentialSpace {
                oidc_jwt,
                image_digest: self.image_digest.clone(),
                hardware_report_b64: None,
                enclave_signing_pk_b64: URL_SAFE_NO_PAD
                    .encode(self.signing_sk.verifying_key().to_bytes()),
                claims_sig_b64: URL_SAFE_NO_PAD.encode(sig.to_bytes()),
            },
        })
    }
}

/// Optional JWKS-like public key entry for verifying JWT signatures in tests or pinned EdDSA/HMAC roots.
/// Production RS256 Google OIDC JWKS verification can be plugged in via `JwtSignatureVerifier`.
pub trait JwtSignatureVerifier: Send + Sync {
    fn verify_jwt_signature(&self, jwt: &str) -> Result<ConfidentialSpaceJwtClaims, AttestError>;
}

/// Verifier checking EdDSA (`Ed25519` JWS) tokens signed by a trusted OIDC issuer public key.
#[derive(Clone, Debug)]
pub struct Ed25519OidcJwtVerifier {
    pub issuer_vk: VerifyingKey,
    pub expected_audience: String,
    pub require_secboot: bool,
    pub require_dbg_disabled: bool,
}

impl Ed25519OidcJwtVerifier {
    pub fn sign_test_jwt(
        sk: &SigningKey,
        claims: &ConfidentialSpaceJwtClaims,
    ) -> Result<String, AttestError> {
        let header = serde_json::json!({ "alg": "EdDSA", "typ": "JWT" });
        let h_b64 = URL_SAFE_NO_PAD.encode(serde_json::to_vec(&header)?);
        let p_b64 = URL_SAFE_NO_PAD.encode(serde_json::to_vec(claims)?);
        let signing_input = format!("{h_b64}.{p_b64}");
        let sig = sk.sign(signing_input.as_bytes());
        let s_b64 = URL_SAFE_NO_PAD.encode(sig.to_bytes());
        Ok(format!("{signing_input}.{s_b64}"))
    }
}

impl JwtSignatureVerifier for Ed25519OidcJwtVerifier {
    fn verify_jwt_signature(&self, jwt: &str) -> Result<ConfidentialSpaceJwtClaims, AttestError> {
        let parts: Vec<&str> = jwt.split('.').collect();
        if parts.len() != 3 {
            return Err(AttestError::AttestationRejected(
                "invalid JWT structure (expected 3 segments)".into(),
            ));
        }
        let signing_input = format!("{}.{}", parts[0], parts[1]);
        let sig_bytes = URL_SAFE_NO_PAD.decode(parts[2])?;
        let sig = Signature::from_slice(&sig_bytes).map_err(|_| {
            AttestError::AttestationRejected("malformed Ed25519 JWT signature".into())
        })?;
        self.issuer_vk
            .verify_strict(signing_input.as_bytes(), &sig)
            .map_err(|_| AttestError::AttestationRejected("invalid OIDC JWT signature".into()))?;

        let payload_bytes = URL_SAFE_NO_PAD.decode(parts[1])?;
        let claims: ConfidentialSpaceJwtClaims = serde_json::from_slice(&payload_bytes)?;
        if claims.aud != self.expected_audience {
            return Err(AttestError::AttestationRejected(format!(
                "JWT audience mismatch: expected {:?}, got {:?}",
                self.expected_audience, claims.aud
            )));
        }
        if claims.swname != CONFIDENTIAL_SPACE_SWNAME {
            return Err(AttestError::AttestationRejected(format!(
                "unexpected swname {:?} (expected {CONFIDENTIAL_SPACE_SWNAME:?})",
                claims.swname
            )));
        }
        if self.require_secboot && !claims.secboot {
            return Err(AttestError::AttestationRejected(
                "Confidential Space secboot is false".into(),
            ));
        }
        if self.require_dbg_disabled && claims.dbgstat != "disabled" {
            return Err(AttestError::AttestationRejected(format!(
                "Confidential Space dbgstat must be 'disabled', got {:?}",
                claims.dbgstat
            )));
        }
        Ok(claims)
    }
}

/// Client-side Tier-1 attestation verifier for GCP Confidential Space.
pub struct GcpConfidentialSpaceVerifier {
    pub jwt_verifier: Box<dyn JwtSignatureVerifier>,
    pub pinned_image_digests: BTreeSet<String>,
}

impl GcpConfidentialSpaceVerifier {
    pub fn new(
        jwt_verifier: Box<dyn JwtSignatureVerifier>,
        pinned_image_digests: impl IntoIterator<Item = String>,
    ) -> Self {
        Self {
            jwt_verifier,
            pinned_image_digests: pinned_image_digests.into_iter().collect(),
        }
    }

    fn check_image_digest(
        &self,
        digest: &str,
        policy: &VerificationPolicy,
    ) -> Result<(), AttestError> {
        if !self.pinned_image_digests.is_empty() && !self.pinned_image_digests.contains(digest) {
            return Err(AttestError::AttestationRejected(format!(
                "image digest {digest:?} is not in verifier pinned set"
            )));
        }
        if !policy.allowed_gcp_image_digests.is_empty()
            && !policy.allowed_gcp_image_digests.contains(digest)
        {
            return Err(AttestError::AttestationRejected(format!(
                "image digest {digest:?} is not in VerificationPolicy allowlist"
            )));
        }
        Ok(())
    }
}

impl AttestationVerifier for GcpConfidentialSpaceVerifier {
    fn supported_tier(&self) -> TrustTier {
        TrustTier::Tier1GcpConfidentialSpace
    }

    fn verify_session_keys(
        &self,
        bundle: &AttestedSessionKeyBundle,
        policy: &VerificationPolicy,
    ) -> Result<(), AttestError> {
        if bundle.trust_tier < policy.min_trust_tier {
            return Err(AttestError::AttestationRejected(format!(
                "bundle trust tier {:?} below required {:?}",
                bundle.trust_tier, policy.min_trust_tier
            )));
        }
        if !policy.allowed_compiler_measurements.is_empty()
            && !policy
                .allowed_compiler_measurements
                .contains(&bundle.compiler_measurement)
        {
            return Err(AttestError::AttestationRejected(format!(
                "compiler measurement {:?} not allowed",
                bundle.compiler_measurement
            )));
        }
        let SessionKeyBinding::Tier1GcpConfidentialSpace {
            oidc_jwt,
            image_digest,
            ..
        } = &bundle.binding
        else {
            return Err(AttestError::AttestationRejected(
                "expected Tier1GcpConfidentialSpace session key binding".into(),
            ));
        };

        let jwt_claims = self.jwt_verifier.verify_jwt_signature(oidc_jwt)?;
        if jwt_claims.submods.container.image_digest != *image_digest {
            return Err(AttestError::AttestationRejected(
                "image digest mismatch between bundle and JWT".into(),
            ));
        }
        self.check_image_digest(image_digest, policy)?;

        let expected_nonce = bundle.key_binding_digest_hex();
        if !jwt_claims.eat_nonce.iter().any(|n| n == &expected_nonce) {
            return Err(AttestError::AttestationRejected(
                "OIDC eat_nonce does not commit to session public keys".into(),
            ));
        }
        Ok(())
    }

    fn verify_envelope(
        &self,
        envelope: &AttestationEnvelope,
        policy: &VerificationPolicy,
    ) -> Result<(), AttestError> {
        if envelope.claims.trust_tier < policy.min_trust_tier {
            return Err(AttestError::AttestationRejected(
                "envelope trust tier below policy minimum".into(),
            ));
        }
        let AttestationEvidence::Tier1GcpConfidentialSpace {
            oidc_jwt,
            image_digest,
            enclave_signing_pk_b64,
            claims_sig_b64,
            ..
        } = &envelope.evidence
        else {
            return Err(AttestError::AttestationRejected(
                "expected Tier1GcpConfidentialSpace evidence".into(),
            ));
        };

        let jwt_claims = self.jwt_verifier.verify_jwt_signature(oidc_jwt)?;
        if jwt_claims.submods.container.image_digest != *image_digest {
            return Err(AttestError::AttestationRejected(
                "envelope image digest mismatch with OIDC JWT".into(),
            ));
        }
        self.check_image_digest(image_digest, policy)?;

        let vk_bytes: [u8; 32] = URL_SAFE_NO_PAD
            .decode(enclave_signing_pk_b64)?
            .try_into()
            .map_err(|_| {
                AttestError::AttestationRejected("enclave signing pk must be 32 bytes".into())
            })?;
        let expected_pk_hash = hex::encode(Sha256::digest(vk_bytes));
        if !jwt_claims.eat_nonce.iter().any(|n| n == &expected_pk_hash) {
            return Err(AttestError::AttestationRejected(
                "OIDC JWT eat_nonce does not bind enclave signing key".into(),
            ));
        }

        let vk = VerifyingKey::from_bytes(&vk_bytes)
            .map_err(|_| AttestError::AttestationRejected("invalid enclave signing pk".into()))?;
        let sig_bytes = URL_SAFE_NO_PAD.decode(claims_sig_b64)?;
        let sig = Signature::from_slice(&sig_bytes)
            .map_err(|_| AttestError::AttestationRejected("malformed claims signature".into()))?;
        let canonical = envelope.claims.canonical_bytes()?;
        vk.verify_strict(&canonical, &sig)
            .map_err(|_| AttestError::AttestationRejected("claims signature invalid".into()))?;
        Ok(())
    }
}

/// Test/dev-only local mock provider (strictly rejected when `min_trust_tier >= Tier1`).
pub struct DevMockTeeProvider {
    pub compiler_measurement: String,
    pub signing_sk: SigningKey,
}

impl DevMockTeeProvider {
    pub fn new(compiler_measurement: impl Into<String>, signing_sk: SigningKey) -> Self {
        Self {
            compiler_measurement: compiler_measurement.into(),
            signing_sk,
        }
    }
}

impl AttestationProvider for DevMockTeeProvider {
    fn trust_tier(&self) -> TrustTier {
        TrustTier::DevInsecureMock
    }

    fn compiler_measurement(&self) -> &str {
        &self.compiler_measurement
    }

    fn bind_session_keys(
        &self,
        enc_x25519_pk: &[u8; 32],
        enc_xwing_pk: Option<&[u8]>,
        signing_vk: &VerifyingKey,
    ) -> Result<AttestedSessionKeyBundle, AttestError> {
        let mut bundle = AttestedSessionKeyBundle {
            trust_tier: TrustTier::DevInsecureMock,
            compiler_measurement: self.compiler_measurement.clone(),
            enc_x25519_pk_b64: URL_SAFE_NO_PAD.encode(enc_x25519_pk),
            enc_xwing_pk_b64: enc_xwing_pk.map(|b| URL_SAFE_NO_PAD.encode(b)),
            enclave_signing_pk_b64: URL_SAFE_NO_PAD.encode(signing_vk.to_bytes()),
            binding: SessionKeyBinding::DevMock {
                self_sig_b64: String::new(),
            },
        };
        let digest = bundle.key_binding_digest_hex();
        let sig = self.signing_sk.sign(digest.as_bytes());
        bundle.binding = SessionKeyBinding::DevMock {
            self_sig_b64: URL_SAFE_NO_PAD.encode(sig.to_bytes()),
        };
        Ok(bundle)
    }

    fn sign_claims(
        &self,
        claims: &CompiledAttestationClaims,
    ) -> Result<AttestationEnvelope, AttestError> {
        let canonical = claims.canonical_bytes()?;
        let sig = self.signing_sk.sign(&canonical);
        Ok(AttestationEnvelope {
            claims: claims.clone(),
            evidence: AttestationEvidence::DevMock {
                enclave_pubkey_hex: hex::encode(self.signing_sk.verifying_key().to_bytes()),
                claims_sig_b64: URL_SAFE_NO_PAD.encode(sig.to_bytes()),
            },
        })
    }
}

/// Verifier for [`DevMockTeeProvider`] — fails closed unless policy allows `DevInsecureMock`.
pub struct DevMockTeeVerifier;

impl AttestationVerifier for DevMockTeeVerifier {
    fn supported_tier(&self) -> TrustTier {
        TrustTier::DevInsecureMock
    }

    fn verify_session_keys(
        &self,
        bundle: &AttestedSessionKeyBundle,
        policy: &VerificationPolicy,
    ) -> Result<(), AttestError> {
        if bundle.trust_tier < policy.min_trust_tier {
            return Err(AttestError::AttestationRejected(
                "dev mock rejected by policy requiring hardware/cryptographic tier".into(),
            ));
        }
        let SessionKeyBinding::DevMock { self_sig_b64 } = &bundle.binding else {
            return Err(AttestError::AttestationRejected(
                "expected DevMock binding".into(),
            ));
        };
        let vk_bytes: [u8; 32] = URL_SAFE_NO_PAD
            .decode(&bundle.enclave_signing_pk_b64)?
            .try_into()
            .map_err(|_| AttestError::AttestationRejected("bad signing pk".into()))?;
        let vk = VerifyingKey::from_bytes(&vk_bytes)
            .map_err(|_| AttestError::AttestationRejected("invalid signing pk".into()))?;
        let sig_bytes = URL_SAFE_NO_PAD.decode(self_sig_b64)?;
        let sig = Signature::from_slice(&sig_bytes)
            .map_err(|_| AttestError::AttestationRejected("bad sig".into()))?;
        vk.verify_strict(bundle.key_binding_digest_hex().as_bytes(), &sig)
            .map_err(|_| AttestError::AttestationRejected("invalid dev mock sig".into()))?;
        Ok(())
    }

    fn verify_envelope(
        &self,
        envelope: &AttestationEnvelope,
        policy: &VerificationPolicy,
    ) -> Result<(), AttestError> {
        if envelope.claims.trust_tier < policy.min_trust_tier {
            return Err(AttestError::AttestationRejected(
                "dev mock rejected by policy requiring hardware/cryptographic tier".into(),
            ));
        }
        let AttestationEvidence::DevMock {
            enclave_pubkey_hex,
            claims_sig_b64,
        } = &envelope.evidence
        else {
            return Err(AttestError::AttestationRejected(
                "expected DevMock evidence".into(),
            ));
        };
        let vk_vec = hex::decode(enclave_pubkey_hex)
            .map_err(|_| AttestError::AttestationRejected("bad pubkey hex".into()))?;
        let vk_bytes: [u8; 32] = vk_vec
            .try_into()
            .map_err(|_| AttestError::AttestationRejected("pubkey must be 32 bytes".into()))?;
        let vk = VerifyingKey::from_bytes(&vk_bytes)
            .map_err(|_| AttestError::AttestationRejected("invalid vk".into()))?;
        let sig_bytes = URL_SAFE_NO_PAD.decode(claims_sig_b64)?;
        let sig = Signature::from_slice(&sig_bytes)
            .map_err(|_| AttestError::AttestationRejected("bad sig".into()))?;
        let canonical = envelope.claims.canonical_bytes()?;
        vk.verify_strict(&canonical, &sig)
            .map_err(|_| AttestError::AttestationRejected("invalid dev mock claims sig".into()))?;
        Ok(())
    }
}
