//! End-to-end encrypted transport between the open-source client and the
//! confidential compiler enclave (`X25519` + optional `X-Wing` hybrid KEM,
//! `HKDF-SHA256`, and `ChaCha20-Poly1305`).
//!
//! Ensures compilation source plaintext is unreadable to host operators,
//! build caches, and network onlookers.

use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use chacha20poly1305::aead::{Aead, KeyInit as AeadKeyInit, Payload};
use chacha20poly1305::{ChaCha20Poly1305, Key as AeadKey, Nonce as AeadNonce};
use dreamcomp_attest_core::{AttestError, AttestedSessionKeyBundle};
use hkdf::Hkdf;
use rand::Rng as _;
use serde::{Deserialize, Serialize};
use sha2::Sha256;
use sha3::{Digest, Sha3_256};
use thiserror::Error;
use x_wing::kem::{Decapsulate, Decapsulator, Encapsulate, Generate, KeyExport, TryKeyInit};
use x_wing::{
    Ciphertext as XWingCiphertext, DecapsulationKey as XWingSk, EncapsulationKey as XWingPk,
};
use x25519_dalek::{PublicKey as X25519Pk, StaticSecret as X25519Sk};
use zeroize::{Zeroize, ZeroizeOnDrop};

const REQUEST_INFO: &[u8] = b"dreamcomp-tee-seal-request-v1";
const RESPONSE_INFO: &[u8] = b"dreamcomp-tee-seal-response-v1";

#[derive(Debug, Error)]
pub enum TransportError {
    #[error("attestation error: {0}")]
    Attest(#[from] AttestError),

    #[error("base64 decode failed: {0}")]
    Base64(#[from] base64::DecodeError),

    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("invalid key material: {0}")]
    InvalidKey(String),

    #[error("AEAD encryption/decryption failed")]
    AeadFailed,
}

/// Ephemeral enclave decryption keys held strictly in enclave RAM.
#[derive(Zeroize, ZeroizeOnDrop)]
pub struct EnclaveDecryptionKeys {
    x25519_sk: [u8; 32],
    x25519_pk: [u8; 32],
    #[zeroize(skip)]
    xwing_sk: XWingSk,
}

impl EnclaveDecryptionKeys {
    pub fn generate() -> Self {
        let mut rng = rand::rng();
        let x_sk = X25519Sk::random_from_rng(&mut rng);
        let x_pk = X25519Pk::from(&x_sk).to_bytes();
        let xwing_sk = XWingSk::try_generate_from_rng(&mut rng).expect("OS RNG cannot fail");
        Self {
            x25519_sk: x_sk.to_bytes(),
            x25519_pk: x_pk,
            xwing_sk,
        }
    }

    pub fn x25519_public_bytes(&self) -> [u8; 32] {
        self.x25519_pk
    }

    pub fn xwing_public_bytes(&self) -> Vec<u8> {
        self.xwing_sk.encapsulation_key().to_bytes().to_vec()
    }
}

/// Client-side ephemeral decryption key for the compiled response.
#[derive(Zeroize, ZeroizeOnDrop)]
pub struct ClientResponseKeypair {
    x25519_sk: [u8; 32],
    x25519_pk: [u8; 32],
}

impl ClientResponseKeypair {
    pub fn generate() -> Self {
        let mut rng = rand::rng();
        let x_sk = X25519Sk::random_from_rng(&mut rng);
        let x_pk = X25519Pk::from(&x_sk).to_bytes();
        Self {
            x25519_sk: x_sk.to_bytes(),
            x25519_pk: x_pk,
        }
    }

    pub fn public_b64(&self) -> String {
        URL_SAFE_NO_PAD.encode(self.x25519_pk)
    }

    pub fn open_response<T: serde::de::DeserializeOwned>(
        &self,
        sealed: &SealedPayload,
    ) -> Result<T, TransportError> {
        let sender_pk_bytes: [u8; 32] = URL_SAFE_NO_PAD
            .decode(&sealed.ephemeral_x25519_pk_b64)?
            .try_into()
            .map_err(|_| TransportError::InvalidKey("x25519 pk must be 32 bytes".into()))?;
        let sender_pk = X25519Pk::from(sender_pk_bytes);
        let sk = X25519Sk::from(self.x25519_sk);
        let ss_x = sk.diffie_hellman(&sender_pk);

        let aad = sealed_aad(&sealed.binding_digest_hex, &sealed.nonce_b64);
        let key = derive_hybrid_key(
            RESPONSE_INFO,
            ss_x.as_bytes(),
            None,
            &sealed.binding_digest_hex,
        );
        let plaintext = aead_open(&key, &sealed.nonce_b64, &sealed.ciphertext_b64, &aad)?;
        Ok(serde_json::from_slice(&plaintext)?)
    }
}

/// Encrypted envelope transmitted between client and enclave.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SealedPayload {
    pub version: u32,
    /// Binding digest from [`AttestedSessionKeyBundle::key_binding_digest_hex`] used as AAD.
    pub binding_digest_hex: String,
    pub ephemeral_x25519_pk_b64: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xwing_ciphertext_b64: Option<String>,
    /// Client's response X25519 public key (present on sealed requests).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reply_x25519_pk_b64: Option<String>,
    pub nonce_b64: String,
    pub ciphertext_b64: String,
}

/// Seal any serializable request to an attested enclave key bundle.
pub fn seal_to_enclave<T: Serialize>(
    bundle: &AttestedSessionKeyBundle,
    payload: &T,
    reply_keypair: &ClientResponseKeypair,
) -> Result<SealedPayload, TransportError> {
    let enclave_x_bytes: [u8; 32] = URL_SAFE_NO_PAD
        .decode(&bundle.enc_x25519_pk_b64)?
        .try_into()
        .map_err(|_| TransportError::InvalidKey("enclave x25519 pk must be 32 bytes".into()))?;
    let enclave_x_pk = X25519Pk::from(enclave_x_bytes);

    let mut rng = rand::rng();
    let eph_sk = X25519Sk::random_from_rng(&mut rng);
    let eph_pk = X25519Pk::from(&eph_sk);
    let ss_x = eph_sk.diffie_hellman(&enclave_x_pk);

    let (xwing_ct_b64, ss_pq) = if let Some(xw_pk_b64) = &bundle.enc_xwing_pk_b64 {
        let xw_bytes = URL_SAFE_NO_PAD.decode(xw_pk_b64)?;
        let xw_pk = XWingPk::new_from_slice(&xw_bytes)
            .map_err(|_| TransportError::InvalidKey("invalid x-wing public key".into()))?;
        let (ct, ss) = xw_pk.encapsulate_with_rng(&mut rng);
        (Some(URL_SAFE_NO_PAD.encode(&*ct)), Some(ss.0))
    } else {
        (None, None)
    };

    let binding_digest_hex = bundle.key_binding_digest_hex();
    let mut nonce = [0u8; 12];
    rng.fill_bytes(&mut nonce);
    let nonce_b64 = URL_SAFE_NO_PAD.encode(nonce);
    let aad = sealed_aad(&binding_digest_hex, &nonce_b64);

    let key = derive_hybrid_key(
        REQUEST_INFO,
        ss_x.as_bytes(),
        ss_pq.as_ref().map(|a| a.as_slice()),
        &binding_digest_hex,
    );

    let plaintext = serde_json::to_vec(payload)?;
    let ciphertext_b64 = aead_seal(&key, &nonce, &plaintext, &aad)?;

    Ok(SealedPayload {
        version: 1,
        binding_digest_hex,
        ephemeral_x25519_pk_b64: URL_SAFE_NO_PAD.encode(eph_pk.as_bytes()),
        xwing_ciphertext_b64: xwing_ct_b64,
        reply_x25519_pk_b64: Some(reply_keypair.public_b64()),
        nonce_b64,
        ciphertext_b64,
    })
}

/// Unseal an incoming client request inside the enclave.
pub fn unseal_request<T: serde::de::DeserializeOwned>(
    keys: &EnclaveDecryptionKeys,
    expected_binding_digest_hex: &str,
    sealed: &SealedPayload,
) -> Result<(T, [u8; 32]), TransportError> {
    if sealed.binding_digest_hex != expected_binding_digest_hex {
        return Err(TransportError::InvalidKey(
            "binding digest mismatch (possible key-confusion or stale session)".into(),
        ));
    }

    let client_eph_bytes: [u8; 32] = URL_SAFE_NO_PAD
        .decode(&sealed.ephemeral_x25519_pk_b64)?
        .try_into()
        .map_err(|_| {
            TransportError::InvalidKey("client ephemeral x25519 pk must be 32 bytes".into())
        })?;
    let client_eph_pk = X25519Pk::from(client_eph_bytes);
    let x_sk = X25519Sk::from(keys.x25519_sk);
    let ss_x = x_sk.diffie_hellman(&client_eph_pk);

    let ss_pq = if let Some(ct_b64) = &sealed.xwing_ciphertext_b64 {
        let ct_bytes = URL_SAFE_NO_PAD.decode(ct_b64)?;
        let ct = XWingCiphertext::try_from(ct_bytes.as_slice())
            .map_err(|_| TransportError::InvalidKey("invalid x-wing ciphertext".into()))?;
        let ss = keys.xwing_sk.decapsulate(&ct);
        Some(ss.0)
    } else {
        None
    };

    let reply_pk: [u8; 32] = sealed
        .reply_x25519_pk_b64
        .as_deref()
        .ok_or_else(|| TransportError::InvalidKey("missing reply_x25519_pk_b64".into()))
        .and_then(|s| {
            let v = URL_SAFE_NO_PAD.decode(s)?;
            v.try_into()
                .map_err(|_| TransportError::InvalidKey("reply x25519 pk must be 32 bytes".into()))
        })?;

    let aad = sealed_aad(&sealed.binding_digest_hex, &sealed.nonce_b64);
    let key = derive_hybrid_key(
        REQUEST_INFO,
        ss_x.as_bytes(),
        ss_pq.as_ref().map(|a| a.as_slice()),
        &sealed.binding_digest_hex,
    );
    let plaintext = aead_open(&key, &sealed.nonce_b64, &sealed.ciphertext_b64, &aad)?;
    let decoded: T = serde_json::from_slice(&plaintext)?;
    Ok((decoded, reply_pk))
}

/// Seal the compiled artifact + attestation envelope back to the client's ephemeral reply key.
pub fn seal_response<T: Serialize>(
    client_reply_x25519_pk: &[u8; 32],
    binding_digest_hex: &str,
    payload: &T,
) -> Result<SealedPayload, TransportError> {
    let mut rng = rand::rng();
    let eph_sk = X25519Sk::random_from_rng(&mut rng);
    let eph_pk = X25519Pk::from(&eph_sk);
    let ss_x = eph_sk.diffie_hellman(&X25519Pk::from(*client_reply_x25519_pk));

    let mut nonce = [0u8; 12];
    rng.fill_bytes(&mut nonce);
    let nonce_b64 = URL_SAFE_NO_PAD.encode(nonce);
    let aad = sealed_aad(binding_digest_hex, &nonce_b64);

    let key = derive_hybrid_key(RESPONSE_INFO, ss_x.as_bytes(), None, binding_digest_hex);
    let plaintext = serde_json::to_vec(payload)?;
    let ciphertext_b64 = aead_seal(&key, &nonce, &plaintext, &aad)?;

    Ok(SealedPayload {
        version: 1,
        binding_digest_hex: binding_digest_hex.to_owned(),
        ephemeral_x25519_pk_b64: URL_SAFE_NO_PAD.encode(eph_pk.as_bytes()),
        xwing_ciphertext_b64: None,
        reply_x25519_pk_b64: None,
        nonce_b64,
        ciphertext_b64,
    })
}

fn sealed_aad(binding_digest_hex: &str, nonce_b64: &str) -> Vec<u8> {
    let mut h = Sha3_256::new();
    h.update(b"dreamcomp-aad-v1\0");
    h.update(binding_digest_hex.as_bytes());
    h.update(b"\0");
    h.update(nonce_b64.as_bytes());
    h.finalize().to_vec()
}

fn derive_hybrid_key(
    info_prefix: &[u8],
    ss_x25519: &[u8; 32],
    ss_xwing: Option<&[u8]>,
    binding_digest_hex: &str,
) -> [u8; 32] {
    let mut ikm = Vec::with_capacity(64);
    ikm.extend_from_slice(ss_x25519);
    if let Some(pq) = ss_xwing {
        ikm.extend_from_slice(pq);
    }
    let hk = Hkdf::<Sha256>::new(Some(binding_digest_hex.as_bytes()), &ikm);
    let mut out = [0u8; 32];
    hk.expand(info_prefix, &mut out)
        .expect("32-byte HKDF output is always valid");
    ikm.zeroize();
    out
}

fn aead_seal(
    key_bytes: &[u8; 32],
    nonce_bytes: &[u8; 12],
    plaintext: &[u8],
    aad: &[u8],
) -> Result<String, TransportError> {
    let cipher = ChaCha20Poly1305::new(AeadKey::from_slice(key_bytes));
    let ct = cipher
        .encrypt(
            AeadNonce::from_slice(nonce_bytes),
            Payload {
                msg: plaintext,
                aad,
            },
        )
        .map_err(|_| TransportError::AeadFailed)?;
    Ok(URL_SAFE_NO_PAD.encode(ct))
}

fn aead_open(
    key_bytes: &[u8; 32],
    nonce_b64: &str,
    ciphertext_b64: &str,
    aad: &[u8],
) -> Result<Vec<u8>, TransportError> {
    let nonce_bytes: [u8; 12] = URL_SAFE_NO_PAD
        .decode(nonce_b64)?
        .try_into()
        .map_err(|_| TransportError::AeadFailed)?;
    let ct = URL_SAFE_NO_PAD.decode(ciphertext_b64)?;
    let cipher = ChaCha20Poly1305::new(AeadKey::from_slice(key_bytes));
    cipher
        .decrypt(
            AeadNonce::from_slice(&nonce_bytes),
            Payload { msg: &ct, aad },
        )
        .map_err(|_| TransportError::AeadFailed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use dreamcomp_attest_core::{SessionKeyBinding, TrustTier};

    #[test]
    fn hybrid_x25519_xwing_roundtrip_and_tamper_rejected() {
        let enclave_keys = EnclaveDecryptionKeys::generate();
        let signing_pk = ed25519_dalek::SigningKey::generate(&mut rand::rng()).verifying_key();

        let bundle = AttestedSessionKeyBundle {
            trust_tier: TrustTier::DevInsecureMock,
            compiler_measurement: "test-meas".into(),
            enc_x25519_pk_b64: URL_SAFE_NO_PAD.encode(enclave_keys.x25519_public_bytes()),
            enc_xwing_pk_b64: Some(URL_SAFE_NO_PAD.encode(enclave_keys.xwing_public_bytes())),
            enclave_signing_pk_b64: URL_SAFE_NO_PAD.encode(signing_pk.to_bytes()),
            binding: SessionKeyBinding::DevMock {
                self_sig_b64: String::new(),
            },
        };

        let reply_kp = ClientResponseKeypair::generate();
        let secret_msg =
            serde_json::json!({ "source": "export function secret() { return 123; }" });
        let sealed_req = seal_to_enclave(&bundle, &secret_msg, &reply_kp).unwrap();

        let expected_binding = bundle.key_binding_digest_hex();
        let (unsealed, reply_pk): (serde_json::Value, [u8; 32]) =
            unseal_request(&enclave_keys, &expected_binding, &sealed_req).unwrap();
        assert_eq!(unsealed, secret_msg);

        // Wrong binding digest rejected.
        assert!(
            unseal_request::<serde_json::Value>(&enclave_keys, "bad-digest", &sealed_req).is_err()
        );

        // Response roundtrip.
        let resp_msg = serde_json::json!({ "artifact": "compiled-ok" });
        let sealed_resp = seal_response(&reply_pk, &expected_binding, &resp_msg).unwrap();
        let got_resp: serde_json::Value = reply_kp.open_response(&sealed_resp).unwrap();
        assert_eq!(got_resp, resp_msg);
    }
}
