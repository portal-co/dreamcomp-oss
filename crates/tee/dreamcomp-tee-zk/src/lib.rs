//! Tier 2 Trust-Tier Agility Seam: Cryptographic / ZK Attestation Provider & Verifier.
//!
//! Replaces trust in GCP Confidential Space hardware & cloud operators with
//! verifiable cryptographic proof schemes (ZK proofs, verifiable computation, or
//! threshold/MPC proofs) over the exact same [`CompiledAttestationClaims`] and
//! [`AttestedSessionKeyBundle`] contracts.
//!
//! Concrete proving backends (e.g., Volar / RISC0 / Halo2) plug into [`ZkProofBackend`].

use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use dreamcomp_attest_core::{
    AttestError, AttestationEnvelope, AttestationEvidence, AttestationProvider,
    AttestationVerifier, AttestedSessionKeyBundle, CompiledAttestationClaims, SessionKeyBinding,
    TrustTier, VerificationPolicy, domain_sha3_256,
};
use ed25519_dalek::VerifyingKey;
use sha3::{Digest, Sha3_256};

/// Abstract cryptographic proof generator/verifier for Tier-2 trustless attestation.
pub trait ZkProofBackend: Send + Sync {
    fn scheme_id(&self) -> &str;
    fn verifier_vk_hash(&self) -> &str;

    /// Produce a proof committing to `public_inputs` (session key binding or claims digest).
    fn prove(&self, public_inputs: &[u8]) -> Result<Vec<u8>, AttestError>;

    /// Verify a proof against `public_inputs` and `verifier_vk_hash`.
    fn verify(
        &self,
        verifier_vk_hash: &str,
        public_inputs: &[u8],
        proof_bytes: &[u8],
    ) -> Result<(), AttestError>;
}

/// Tier-2 provider implementing [`AttestationProvider`] with zero GCP dependency.
pub struct Tier2ZkProvider<B: ZkProofBackend> {
    pub compiler_measurement: String,
    pub backend: B,
}

impl<B: ZkProofBackend> Tier2ZkProvider<B> {
    pub fn new(compiler_measurement: impl Into<String>, backend: B) -> Self {
        Self {
            compiler_measurement: compiler_measurement.into(),
            backend,
        }
    }
}

impl<B: ZkProofBackend> AttestationProvider for Tier2ZkProvider<B> {
    fn trust_tier(&self) -> TrustTier {
        TrustTier::Tier2CryptographicProof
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
            trust_tier: TrustTier::Tier2CryptographicProof,
            compiler_measurement: self.compiler_measurement.clone(),
            enc_x25519_pk_b64: URL_SAFE_NO_PAD.encode(enc_x25519_pk),
            enc_xwing_pk_b64: enc_xwing_pk.map(|b| URL_SAFE_NO_PAD.encode(b)),
            enclave_signing_pk_b64: URL_SAFE_NO_PAD.encode(signing_vk.to_bytes()),
            binding: SessionKeyBinding::Tier2CryptographicProof {
                scheme_id: self.backend.scheme_id().to_owned(),
                verifier_vk_hash: self.backend.verifier_vk_hash().to_owned(),
                proof_b64: String::new(),
            },
        };
        let digest = bundle.key_binding_digest_hex();
        let proof = self.backend.prove(digest.as_bytes())?;
        bundle.binding = SessionKeyBinding::Tier2CryptographicProof {
            scheme_id: self.backend.scheme_id().to_owned(),
            verifier_vk_hash: self.backend.verifier_vk_hash().to_owned(),
            proof_b64: URL_SAFE_NO_PAD.encode(proof),
        };
        Ok(bundle)
    }

    fn sign_claims(
        &self,
        claims: &CompiledAttestationClaims,
    ) -> Result<AttestationEnvelope, AttestError> {
        let canonical = claims.canonical_bytes()?;
        let public_inputs_digest = hex::encode(Sha3_256::digest(&canonical));
        let proof = self.backend.prove(public_inputs_digest.as_bytes())?;
        Ok(AttestationEnvelope {
            claims: claims.clone(),
            evidence: AttestationEvidence::Tier2CryptographicProof {
                scheme_id: self.backend.scheme_id().to_owned(),
                verifier_vk_hash: self.backend.verifier_vk_hash().to_owned(),
                public_inputs_digest,
                proof_b64: URL_SAFE_NO_PAD.encode(proof),
            },
        })
    }
}

/// Tier-2 client verifier consuming [`ZkProofBackend`].
pub struct Tier2ZkVerifier<B: ZkProofBackend> {
    pub backend: B,
}

impl<B: ZkProofBackend> AttestationVerifier for Tier2ZkVerifier<B> {
    fn supported_tier(&self) -> TrustTier {
        TrustTier::Tier2CryptographicProof
    }

    fn verify_session_keys(
        &self,
        bundle: &AttestedSessionKeyBundle,
        policy: &VerificationPolicy,
    ) -> Result<(), AttestError> {
        if bundle.trust_tier < policy.min_trust_tier {
            return Err(AttestError::AttestationRejected(
                "bundle trust tier below policy minimum".into(),
            ));
        }
        let SessionKeyBinding::Tier2CryptographicProof {
            scheme_id,
            verifier_vk_hash,
            proof_b64,
        } = &bundle.binding
        else {
            return Err(AttestError::AttestationRejected(
                "expected Tier2CryptographicProof session binding".into(),
            ));
        };
        if scheme_id != self.backend.scheme_id() {
            return Err(AttestError::AttestationRejected(format!(
                "unexpected Tier-2 scheme {scheme_id:?}"
            )));
        }
        if !policy.allowed_tier2_vk_hashes.is_empty()
            && !policy.allowed_tier2_vk_hashes.contains(verifier_vk_hash)
        {
            return Err(AttestError::AttestationRejected(format!(
                "Tier-2 verifier VK {verifier_vk_hash:?} not in allowlist"
            )));
        }
        let proof = URL_SAFE_NO_PAD.decode(proof_b64)?;
        let digest = bundle.key_binding_digest_hex();
        self.backend
            .verify(verifier_vk_hash, digest.as_bytes(), &proof)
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
        let AttestationEvidence::Tier2CryptographicProof {
            scheme_id,
            verifier_vk_hash,
            public_inputs_digest,
            proof_b64,
        } = &envelope.evidence
        else {
            return Err(AttestError::AttestationRejected(
                "expected Tier2CryptographicProof evidence".into(),
            ));
        };
        if scheme_id != self.backend.scheme_id() {
            return Err(AttestError::AttestationRejected(format!(
                "unexpected Tier-2 scheme {scheme_id:?}"
            )));
        }
        if !policy.allowed_tier2_vk_hashes.is_empty()
            && !policy.allowed_tier2_vk_hashes.contains(verifier_vk_hash)
        {
            return Err(AttestError::AttestationRejected(format!(
                "Tier-2 verifier VK {verifier_vk_hash:?} not in allowlist"
            )));
        }
        let expected_digest = hex::encode(Sha3_256::digest(&envelope.claims.canonical_bytes()?));
        if &expected_digest != public_inputs_digest {
            return Err(AttestError::AttestationRejected(
                "Tier-2 public inputs digest mismatch".into(),
            ));
        }
        let proof = URL_SAFE_NO_PAD.decode(proof_b64)?;
        self.backend
            .verify(verifier_vk_hash, public_inputs_digest.as_bytes(), &proof)
    }
}

/// Deterministic commitment-based test backend demonstrating the Tier-2 seam.
/// Real deployments replace this with a real ZK/VC backend.
#[derive(Clone, Debug)]
pub struct DeterministicCommitmentStubBackend {
    pub vk_hash: String,
    pub secret_seed: [u8; 32],
}

impl DeterministicCommitmentStubBackend {
    pub fn new(secret_seed: [u8; 32]) -> Self {
        let vk_hash = hex::encode(domain_sha3_256(b"dreamcomp-tier2-stub-vk\0", &secret_seed));
        Self {
            vk_hash,
            secret_seed,
        }
    }
}

impl ZkProofBackend for DeterministicCommitmentStubBackend {
    fn scheme_id(&self) -> &str {
        "stub-commitment-v1"
    }

    fn verifier_vk_hash(&self) -> &str {
        &self.vk_hash
    }

    fn prove(&self, public_inputs: &[u8]) -> Result<Vec<u8>, AttestError> {
        let mut h = Sha3_256::new();
        h.update(b"dreamcomp-tier2-stub-proof\0");
        h.update(self.secret_seed);
        h.update(public_inputs);
        Ok(h.finalize().to_vec())
    }

    fn verify(
        &self,
        verifier_vk_hash: &str,
        public_inputs: &[u8],
        proof_bytes: &[u8],
    ) -> Result<(), AttestError> {
        if verifier_vk_hash != self.vk_hash {
            return Err(AttestError::AttestationRejected("VK hash mismatch".into()));
        }
        let expected = self.prove(public_inputs)?;
        if proof_bytes != expected.as_slice() {
            return Err(AttestError::AttestationRejected(
                "Tier-2 proof verification failed".into(),
            ));
        }
        Ok(())
    }
}
