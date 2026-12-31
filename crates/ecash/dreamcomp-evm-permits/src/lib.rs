//! Open-source Ethereum & Base permit/authorization builders and verifiers for DreamComp.
//!
//! Supports:
//! - **ERC-3009** (`TransferWithAuthorization`) for USDC on Base (`eip155:8453`),
//!   Ethereum (`eip155:1`), Base Sepolia (`84532`), and Ethereum Sepolia (`11155111`),
//!   with deterministic `nonce` commitment binding to the blinded PQ ecash `mint_commitment`.
//! - **Permit2** (`PermitWitnessTransferFrom` at canonical `0x000000000022D473030F116dDEE9F6B43aC78BA3`)
//!   with `DreamcompMintWitness(bytes32 mintCommitment,bytes32 ctxCred,uint64 maxUnitAmount)`
//!   for any ERC-20 token on Ethereum or Base.
//! - **EIP-2612** (`Permit`) fallback for legacy tokens without ERC-3009/Permit2.
//! - **Post-Quantum Smart Account Readiness (`ERC-1271` / `EIP-8141`):**
//!   Signature payloads are opaque byte vectors (`signature_hex`) rather than fixed 65-byte ECDSA,
//!   allowing both EOA secp256k1 signatures (default feature `secp256k1`) and arbitrary-length
//!   `ERC-1271` PQ contract wallet signatures (`SLH-DSA`, `ETHFALCON`, `ETHDILITHIUM`, Lamport).

use std::collections::BTreeSet;
use std::sync::Mutex;

use serde::{Deserialize, Serialize};
use sha3::{Digest, Sha3_256};
use thiserror::Error;
use tiny_keccak::{Hasher as _, Keccak};

pub const PERMIT2_CANONICAL_ADDRESS: [u8; 20] = [
    0x00, 0x00, 0x00, 0x00, 0x00, 0x22, 0xd4, 0x73, 0x03, 0x0f, 0x11, 0x6d, 0xde, 0xe9, 0xf6, 0xb4,
    0x3a, 0xc7, 0x8b, 0xa3,
];

pub const CHAIN_ETHEREUM_MAINNET: u64 = 1;
pub const CHAIN_BASE_MAINNET: u64 = 8453;
pub const CHAIN_ETHEREUM_SEPOLIA: u64 = 11155111;
pub const CHAIN_BASE_SEPOLIA: u64 = 84532;

#[derive(Debug, Error)]
pub enum PermitError {
    #[error("unsupported chain_id {0}")]
    UnsupportedChain(u64),

    #[error("unknown token {token} on chain {chain_id}")]
    UnknownToken { chain_id: u64, token: String },

    #[error("invalid hex value: {0}")]
    InvalidHex(String),

    #[error("invalid address length or format: {0}")]
    InvalidAddress(String),

    #[error("invalid bytes32 length: expected 32, got {0}")]
    InvalidBytes32(usize),

    #[error("permit expired: valid_before {valid_before} <= now {now}")]
    Expired { valid_before: u64, now: u64 },

    #[error("permit not yet active: valid_after {valid_after} > now {now}")]
    NotYetActive { valid_after: u64, now: u64 },

    #[error("permit recipient mismatch: expected {expected}, got {actual}")]
    RecipientMismatch { expected: String, actual: String },

    #[error("permit commitment binding mismatch")]
    CommitmentMismatch,

    #[error("permit amount must be greater than zero")]
    ZeroAmount,

    #[error("permit replay detected: {0}")]
    ReplayDetected(String),

    #[error("signature verification failed: {0}")]
    InvalidSignature(String),

    #[error("on-chain settlement failed: {0}")]
    SettlementFailed(String),
}

pub fn keccak256(data: &[u8]) -> [u8; 32] {
    let mut k = Keccak::v256();
    let mut out = [0u8; 32];
    k.update(data);
    k.finalize(&mut out);
    out
}

pub fn parse_address(s: &str) -> Result<[u8; 20], PermitError> {
    let clean = s
        .strip_prefix("0x")
        .or_else(|| s.strip_prefix("0X"))
        .unwrap_or(s);
    let raw = hex::decode(clean).map_err(|e| PermitError::InvalidHex(e.to_string()))?;
    raw.try_into().map_err(|v: Vec<u8>| {
        PermitError::InvalidAddress(format!("expected 20 bytes, got {}", v.len()))
    })
}

pub fn format_address(addr: &[u8; 20]) -> String {
    format!("0x{}", hex::encode(addr))
}

pub fn parse_bytes32(s: &str) -> Result<[u8; 32], PermitError> {
    let clean = s
        .strip_prefix("0x")
        .or_else(|| s.strip_prefix("0X"))
        .unwrap_or(s);
    let raw = hex::decode(clean).map_err(|e| PermitError::InvalidHex(e.to_string()))?;
    let len = raw.len();
    raw.try_into().map_err(|_| PermitError::InvalidBytes32(len))
}

pub fn format_bytes32(b: &[u8; 32]) -> String {
    format!("0x{}", hex::encode(b))
}

pub fn encode_u64_word(v: u64) -> [u8; 32] {
    let mut w = [0u8; 32];
    w[24..32].copy_from_slice(&v.to_be_bytes());
    w
}

pub fn encode_u128_word(v: u128) -> [u8; 32] {
    let mut w = [0u8; 32];
    w[16..32].copy_from_slice(&v.to_be_bytes());
    w
}

pub fn encode_address_word(addr: &[u8; 20]) -> [u8; 32] {
    let mut w = [0u8; 32];
    w[12..32].copy_from_slice(addr);
    w
}

/// Pinned EIP-712 domain metadata for known USDC & Permit2 contracts.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvmAssetDescriptor {
    pub chain_id: u64,
    pub caip2: String,
    pub symbol: String,
    pub decimals: u8,
    pub token_address: String,
    pub eip712_name: String,
    pub eip712_version: String,
    pub supports_erc3009: bool,
}

/// Trusted pinned chain/token registry (never trust EIP-712 domain names sent by an untrusted HTTP server).
pub fn pinned_usdc_registry() -> Vec<EvmAssetDescriptor> {
    vec![
        EvmAssetDescriptor {
            chain_id: CHAIN_BASE_MAINNET,
            caip2: "eip155:8453".into(),
            symbol: "USDC".into(),
            decimals: 6,
            token_address: "0x833589fcd6edb6e08f4c7c32d4f71b54bda02913".into(),
            eip712_name: "USD Coin".into(),
            eip712_version: "2".into(),
            supports_erc3009: true,
        },
        EvmAssetDescriptor {
            chain_id: CHAIN_ETHEREUM_MAINNET,
            caip2: "eip155:1".into(),
            symbol: "USDC".into(),
            decimals: 6,
            token_address: "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48".into(),
            eip712_name: "USD Coin".into(),
            eip712_version: "2".into(),
            supports_erc3009: true,
        },
        EvmAssetDescriptor {
            chain_id: CHAIN_BASE_SEPOLIA,
            caip2: "eip155:84532".into(),
            symbol: "USDC".into(),
            decimals: 6,
            token_address: "0x036cbd53842c5426634e7929541ec2318f3dcf7e".into(),
            eip712_name: "USDC".into(),
            eip712_version: "2".into(),
            supports_erc3009: true,
        },
        EvmAssetDescriptor {
            chain_id: CHAIN_ETHEREUM_SEPOLIA,
            caip2: "eip155:11155111".into(),
            symbol: "USDC".into(),
            decimals: 6,
            token_address: "0x1c7d4b196cb0c7b01d743fbc6116a902379c7238".into(),
            eip712_name: "USDC".into(),
            eip712_version: "2".into(),
            supports_erc3009: true,
        },
    ]
}

pub fn lookup_pinned_usdc(chain_id: u64) -> Result<EvmAssetDescriptor, PermitError> {
    pinned_usdc_registry()
        .into_iter()
        .find(|d| d.chain_id == chain_id)
        .ok_or(PermitError::UnsupportedChain(chain_id))
}

pub fn lookup_pinned_asset(
    chain_id: u64,
    token_address: &str,
) -> Result<EvmAssetDescriptor, PermitError> {
    let norm = format_address(&parse_address(token_address)?);
    pinned_usdc_registry()
        .into_iter()
        .find(|d| d.chain_id == chain_id && d.token_address.eq_ignore_ascii_case(&norm))
        .ok_or_else(|| PermitError::UnknownToken {
            chain_id,
            token: norm,
        })
}

/// EIP-712 domain separator for standard token contracts `(name, version, chainId, verifyingContract)`.
pub fn eip712_domain_separator(
    name: &str,
    version: &str,
    chain_id: u64,
    verifying_contract: &[u8; 20],
) -> [u8; 32] {
    let type_hash = keccak256(
        b"EIP712Domain(string name,string version,uint256 chainId,address verifyingContract)",
    );
    let mut buf = Vec::with_capacity(32 * 5);
    buf.extend_from_slice(&type_hash);
    buf.extend_from_slice(&keccak256(name.as_bytes()));
    buf.extend_from_slice(&keccak256(version.as_bytes()));
    buf.extend_from_slice(&encode_u64_word(chain_id));
    buf.extend_from_slice(&encode_address_word(verifying_contract));
    keccak256(&buf)
}

/// Canonical Uniswap Permit2 EIP-712 domain separator `(name="Permit2", chainId, verifyingContract)` (no `version` field!).
pub fn permit2_domain_separator(chain_id: u64, permit2_contract: &[u8; 20]) -> [u8; 32] {
    let type_hash =
        keccak256(b"EIP712Domain(string name,uint256 chainId,address verifyingContract)");
    let mut buf = Vec::with_capacity(32 * 4);
    buf.extend_from_slice(&type_hash);
    buf.extend_from_slice(&keccak256(b"Permit2"));
    buf.extend_from_slice(&encode_u64_word(chain_id));
    buf.extend_from_slice(&encode_address_word(permit2_contract));
    keccak256(&buf)
}

pub fn eip712_digest(domain_separator: &[u8; 32], struct_hash: &[u8; 32]) -> [u8; 32] {
    let mut buf = [0u8; 66];
    buf[0] = 0x19;
    buf[1] = 0x01;
    buf[2..34].copy_from_slice(domain_separator);
    buf[34..66].copy_from_slice(struct_hash);
    keccak256(&buf)
}

/// Deterministic `ERC-3009` nonce binding the payment to the blinded ecash issuance commitment.
/// Prevents front-running or redirecting an authorization to another mint request.
pub fn derive_erc3009_mint_nonce(
    chain_id: u64,
    recipient: &[u8; 20],
    mint_commitment: &[u8; 32],
    ctx_cred: &[u8; 32],
    client_salt: &[u8; 16],
) -> [u8; 32] {
    let mut h = Sha3_256::new();
    h.update(b"dreamcomp-erc3009-mint-v1\0");
    h.update(chain_id.to_le_bytes());
    h.update(recipient);
    h.update(mint_commitment);
    h.update(ctx_cred);
    h.update(client_salt);
    h.finalize().into()
}

// ============================================================================
// Permit Data Models
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PayerSignatureKind {
    /// 65-byte `(r, s, v)` EOA secp256k1 signature.
    EoaSecp256k1,
    /// Arbitrary-byte `ERC-1271` contract wallet signature (supports PQ smart accounts: SLH-DSA, ETHFALCON, etc.).
    Erc1271ContractWallet,
}

mod u128_decimal {
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(v: &u128, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&v.to_string())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<u128, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum StrOrU64 {
            Str(String),
            U64(u64),
        }
        match StrOrU64::deserialize(d)? {
            StrOrU64::Str(text) => text.parse::<u128>().map_err(serde::de::Error::custom),
            StrOrU64::U64(n) => Ok(u128::from(n)),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum EvmPermitPayload {
    /// USDC `ERC-3009` `transferWithAuthorization` (gasless, zero prior approval needed).
    Erc3009 {
        chain_id: u64,
        token_address: String,
        from: String,
        to: String,
        #[serde(with = "u128_decimal")]
        value: u128,
        valid_after: u64,
        valid_before: u64,
        nonce_hex: String,
        client_salt_hex: String,
        signature_kind: PayerSignatureKind,
        signature_hex: String,
    },
    /// Canonical `Permit2` `permitWitnessTransferFrom` binding `DreamcompMintWitness`.
    Permit2Witness {
        chain_id: u64,
        permit2_address: String,
        token_address: String,
        owner: String,
        spender: String,
        to: String,
        #[serde(with = "u128_decimal")]
        amount: u128,
        nonce: u64,
        deadline: u64,
        mint_commitment_hex: String,
        ctx_cred_hex: String,
        max_unit_amount: u64,
        signature_kind: PayerSignatureKind,
        signature_hex: String,
    },
    /// Legacy `EIP-2612` `permit` (non-witness; `Permit2` or `ERC-3009` preferred).
    Eip2612 {
        chain_id: u64,
        token_address: String,
        eip712_name: String,
        eip712_version: String,
        owner: String,
        spender: String,
        #[serde(with = "u128_decimal")]
        value: u128,
        nonce: u64,
        deadline: u64,
        signature_kind: PayerSignatureKind,
        signature_hex: String,
    },
}

impl EvmPermitPayload {
    pub fn chain_id(&self) -> u64 {
        match self {
            Self::Erc3009 { chain_id, .. }
            | Self::Permit2Witness { chain_id, .. }
            | Self::Eip2612 { chain_id, .. } => *chain_id,
        }
    }

    pub fn token_address(&self) -> &str {
        match self {
            Self::Erc3009 { token_address, .. }
            | Self::Permit2Witness { token_address, .. }
            | Self::Eip2612 { token_address, .. } => token_address,
        }
    }

    pub fn amount(&self) -> u128 {
        match self {
            Self::Erc3009 { value, .. } | Self::Eip2612 { value, .. } => *value,
            Self::Permit2Witness { amount, .. } => *amount,
        }
    }

    pub fn recipient(&self) -> &str {
        match self {
            Self::Erc3009 { to, .. } | Self::Permit2Witness { to, .. } => to,
            Self::Eip2612 { spender, .. } => spender,
        }
    }

    pub fn payer(&self) -> &str {
        match self {
            Self::Erc3009 { from, .. } => from,
            Self::Permit2Witness { owner, .. } | Self::Eip2612 { owner, .. } => owner,
        }
    }

    pub fn signature_kind(&self) -> &PayerSignatureKind {
        match self {
            Self::Erc3009 { signature_kind, .. }
            | Self::Permit2Witness { signature_kind, .. }
            | Self::Eip2612 { signature_kind, .. } => signature_kind,
        }
    }

    pub fn signature_bytes(&self) -> Result<Vec<u8>, PermitError> {
        let hex_str = match self {
            Self::Erc3009 { signature_hex, .. }
            | Self::Permit2Witness { signature_hex, .. }
            | Self::Eip2612 { signature_hex, .. } => signature_hex,
        };
        let clean = hex_str
            .strip_prefix("0x")
            .or_else(|| hex_str.strip_prefix("0X"))
            .unwrap_or(hex_str);
        hex::decode(clean).map_err(|e| PermitError::InvalidHex(e.to_string()))
    }

    /// Unique replay key for Mint-side permit deduplication.
    pub fn replay_key(&self) -> Result<String, PermitError> {
        match self {
            Self::Erc3009 {
                chain_id,
                token_address,
                from,
                nonce_hex,
                ..
            } => Ok(format!(
                "erc3009:{chain_id}:{}:{}:{}",
                format_address(&parse_address(token_address)?),
                format_address(&parse_address(from)?),
                format_bytes32(&parse_bytes32(nonce_hex)?)
            )),
            Self::Permit2Witness {
                chain_id,
                token_address,
                owner,
                nonce,
                ..
            } => Ok(format!(
                "permit2:{chain_id}:{}:{}:{nonce}",
                format_address(&parse_address(token_address)?),
                format_address(&parse_address(owner)?),
            )),
            Self::Eip2612 {
                chain_id,
                token_address,
                owner,
                nonce,
                ..
            } => Ok(format!(
                "eip2612:{chain_id}:{}:{}:{nonce}",
                format_address(&parse_address(token_address)?),
                format_address(&parse_address(owner)?),
            )),
        }
    }

    /// Compute the canonical EIP-712 signing digest for this permit.
    /// For `ERC-3009`, uses the trusted pinned USDC registry domain rather than any untrusted input.
    pub fn eip712_signing_digest(&self) -> Result<[u8; 32], PermitError> {
        match self {
            Self::Erc3009 {
                chain_id,
                token_address,
                from,
                to,
                value,
                valid_after,
                valid_before,
                nonce_hex,
                ..
            } => {
                let asset = lookup_pinned_asset(*chain_id, token_address)?;
                let token = parse_address(&asset.token_address)?;
                let domain = eip712_domain_separator(
                    &asset.eip712_name,
                    &asset.eip712_version,
                    *chain_id,
                    &token,
                );
                let type_hash = keccak256(
                    b"TransferWithAuthorization(address from,address to,uint256 value,uint256 validAfter,uint256 validBefore,bytes32 nonce)",
                );
                let mut buf = Vec::with_capacity(32 * 7);
                buf.extend_from_slice(&type_hash);
                buf.extend_from_slice(&encode_address_word(&parse_address(from)?));
                buf.extend_from_slice(&encode_address_word(&parse_address(to)?));
                buf.extend_from_slice(&encode_u128_word(*value));
                buf.extend_from_slice(&encode_u64_word(*valid_after));
                buf.extend_from_slice(&encode_u64_word(*valid_before));
                buf.extend_from_slice(&parse_bytes32(nonce_hex)?);
                Ok(eip712_digest(&domain, &keccak256(&buf)))
            }
            Self::Permit2Witness {
                chain_id,
                permit2_address,
                token_address,
                spender,
                amount,
                nonce,
                deadline,
                mint_commitment_hex,
                ctx_cred_hex,
                max_unit_amount,
                ..
            } => {
                let p2 = parse_address(permit2_address)?;
                let domain = permit2_domain_separator(*chain_id, &p2);
                let witness_type_hash = keccak256(
                    b"DreamcompMintWitness(bytes32 mintCommitment,bytes32 ctxCred,uint64 maxUnitAmount)",
                );
                let mut wbuf = Vec::with_capacity(32 * 4);
                wbuf.extend_from_slice(&witness_type_hash);
                wbuf.extend_from_slice(&parse_bytes32(mint_commitment_hex)?);
                wbuf.extend_from_slice(&parse_bytes32(ctx_cred_hex)?);
                wbuf.extend_from_slice(&encode_u64_word(*max_unit_amount));
                let witness_hash = keccak256(&wbuf);

                let token_perm_type_hash =
                    keccak256(b"TokenPermissions(address token,uint256 amount)");
                let mut tbuf = Vec::with_capacity(32 * 3);
                tbuf.extend_from_slice(&token_perm_type_hash);
                tbuf.extend_from_slice(&encode_address_word(&parse_address(token_address)?));
                tbuf.extend_from_slice(&encode_u128_word(*amount));
                let permitted_hash = keccak256(&tbuf);

                let outer_type_hash = keccak256(
                    b"PermitWitnessTransferFrom(TokenPermissions permitted,address spender,uint256 nonce,uint256 deadline,DreamcompMintWitness witness)DreamcompMintWitness(bytes32 mintCommitment,bytes32 ctxCred,uint64 maxUnitAmount)TokenPermissions(address token,uint256 amount)",
                );
                let mut obuf = Vec::with_capacity(32 * 6);
                obuf.extend_from_slice(&outer_type_hash);
                obuf.extend_from_slice(&permitted_hash);
                obuf.extend_from_slice(&encode_address_word(&parse_address(spender)?));
                obuf.extend_from_slice(&encode_u64_word(*nonce));
                obuf.extend_from_slice(&encode_u64_word(*deadline));
                obuf.extend_from_slice(&witness_hash);
                Ok(eip712_digest(&domain, &keccak256(&obuf)))
            }
            Self::Eip2612 {
                chain_id,
                token_address,
                eip712_name,
                eip712_version,
                owner,
                spender,
                value,
                nonce,
                deadline,
                ..
            } => {
                let token = parse_address(token_address)?;
                let domain =
                    eip712_domain_separator(eip712_name, eip712_version, *chain_id, &token);
                let type_hash = keccak256(
                    b"Permit(address owner,address spender,uint256 value,uint256 nonce,uint256 deadline)",
                );
                let mut buf = Vec::with_capacity(32 * 6);
                buf.extend_from_slice(&type_hash);
                buf.extend_from_slice(&encode_address_word(&parse_address(owner)?));
                buf.extend_from_slice(&encode_address_word(&parse_address(spender)?));
                buf.extend_from_slice(&encode_u128_word(*value));
                buf.extend_from_slice(&encode_u64_word(*nonce));
                buf.extend_from_slice(&encode_u64_word(*deadline));
                Ok(eip712_digest(&domain, &keccak256(&buf)))
            }
        }
    }

    /// Validate structural invariants, expiry window, recipient address, and ecash commitment binding.
    pub fn validate_binding(
        &self,
        expected_recipient: &[u8; 20],
        expected_mint_commitment: &[u8; 32],
        expected_ctx_cred: &[u8; 32],
        now_unix_secs: u64,
    ) -> Result<(), PermitError> {
        if self.amount() == 0 {
            return Err(PermitError::ZeroAmount);
        }
        let rec = parse_address(self.recipient())?;
        if &rec != expected_recipient {
            return Err(PermitError::RecipientMismatch {
                expected: format_address(expected_recipient),
                actual: format_address(&rec),
            });
        }
        match self {
            Self::Erc3009 {
                chain_id,
                valid_after,
                valid_before,
                nonce_hex,
                client_salt_hex,
                ..
            } => {
                if now_unix_secs < *valid_after {
                    return Err(PermitError::NotYetActive {
                        valid_after: *valid_after,
                        now: now_unix_secs,
                    });
                }
                if now_unix_secs >= *valid_before {
                    return Err(PermitError::Expired {
                        valid_before: *valid_before,
                        now: now_unix_secs,
                    });
                }
                let salt_clean = client_salt_hex
                    .strip_prefix("0x")
                    .or_else(|| client_salt_hex.strip_prefix("0X"))
                    .unwrap_or(client_salt_hex);
                let salt_raw =
                    hex::decode(salt_clean).map_err(|e| PermitError::InvalidHex(e.to_string()))?;
                let salt: [u8; 16] = salt_raw
                    .try_into()
                    .map_err(|_| PermitError::CommitmentMismatch)?;
                let expected_nonce = derive_erc3009_mint_nonce(
                    *chain_id,
                    expected_recipient,
                    expected_mint_commitment,
                    expected_ctx_cred,
                    &salt,
                );
                let actual_nonce = parse_bytes32(nonce_hex)?;
                if actual_nonce != expected_nonce {
                    return Err(PermitError::CommitmentMismatch);
                }
            }
            Self::Permit2Witness {
                deadline,
                mint_commitment_hex,
                ctx_cred_hex,
                ..
            } => {
                if now_unix_secs > *deadline {
                    return Err(PermitError::Expired {
                        valid_before: *deadline,
                        now: now_unix_secs,
                    });
                }
                if parse_bytes32(mint_commitment_hex)? != *expected_mint_commitment {
                    return Err(PermitError::CommitmentMismatch);
                }
                if parse_bytes32(ctx_cred_hex)? != *expected_ctx_cred {
                    return Err(PermitError::CommitmentMismatch);
                }
            }
            Self::Eip2612 { deadline, .. } => {
                if now_unix_secs > *deadline {
                    return Err(PermitError::Expired {
                        valid_before: *deadline,
                        now: now_unix_secs,
                    });
                }
            }
        }
        Ok(())
    }
}

// ============================================================================
// Optional secp256k1 EOA Signing / Recovery (Classical EOA Bridge)
// ============================================================================

#[cfg(feature = "secp256k1")]
pub mod eoa {
    use super::*;
    use k256::ecdsa::{RecoveryId, Signature, SigningKey, VerifyingKey};

    pub fn address_from_verifying_key(vk: &VerifyingKey) -> [u8; 20] {
        let encoded = vk.to_encoded_point(false);
        let hash = keccak256(&encoded.as_bytes()[1..]);
        let mut addr = [0u8; 20];
        addr.copy_from_slice(&hash[12..32]);
        addr
    }

    pub fn sign_digest_eoa(sk: &SigningKey, digest: &[u8; 32]) -> Result<Vec<u8>, PermitError> {
        let (sig, recid) = sk
            .sign_prehash_recoverable(digest)
            .map_err(|e| PermitError::InvalidSignature(e.to_string()))?;
        let mut out = Vec::with_capacity(65);
        out.extend_from_slice(&sig.to_bytes());
        out.push(recid.to_byte() + 27);
        Ok(out)
    }

    pub fn verify_eoa_digest(
        expected_signer: &[u8; 20],
        digest: &[u8; 32],
        sig_bytes: &[u8],
    ) -> Result<(), PermitError> {
        if sig_bytes.len() != 65 {
            return Err(PermitError::InvalidSignature(format!(
                "expected 65-byte ECDSA signature, got {}",
                sig_bytes.len()
            )));
        }
        let sig = Signature::from_slice(&sig_bytes[..64])
            .map_err(|e| PermitError::InvalidSignature(e.to_string()))?;
        let v = match sig_bytes[64] {
            0 | 1 => sig_bytes[64],
            27 | 28 => sig_bytes[64] - 27,
            other => {
                return Err(PermitError::InvalidSignature(format!(
                    "invalid recovery id {other}"
                )));
            }
        };
        let recid = RecoveryId::from_byte(v)
            .ok_or_else(|| PermitError::InvalidSignature("invalid recovery byte".into()))?;
        let recovered = VerifyingKey::recover_from_prehash(digest, &sig, recid)
            .map_err(|e| PermitError::InvalidSignature(e.to_string()))?;
        let actual = address_from_verifying_key(&recovered);
        if &actual != expected_signer {
            return Err(PermitError::InvalidSignature(format!(
                "recovered signer {} != expected {}",
                format_address(&actual),
                format_address(expected_signer)
            )));
        }
        Ok(())
    }

    /// Sign an unsigned `EvmPermitPayload` with an EOA `k256::ecdsa::SigningKey`.
    pub fn sign_permit_eoa(
        sk: &SigningKey,
        permit: &mut EvmPermitPayload,
    ) -> Result<(), PermitError> {
        let digest = permit.eip712_signing_digest()?;
        let sig = sign_digest_eoa(sk, &digest)?;
        let hex_sig = format!("0x{}", hex::encode(sig));
        match permit {
            EvmPermitPayload::Erc3009 {
                signature_kind,
                signature_hex,
                ..
            }
            | EvmPermitPayload::Permit2Witness {
                signature_kind,
                signature_hex,
                ..
            }
            | EvmPermitPayload::Eip2612 {
                signature_kind,
                signature_hex,
                ..
            } => {
                *signature_kind = PayerSignatureKind::EoaSecp256k1;
                *signature_hex = hex_sig;
            }
        }
        Ok(())
    }
}

// ============================================================================
// Settlement Engine Trait + Offline Mock & Live Alloy RPC Adapter
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SettlementReceipt {
    pub chain_id: u64,
    pub tx_hash: String,
    pub settled_units: u64,
    pub payer: String,
    pub token_address: String,
}

/// Pluggable EVM permit verification & settlement backend.
pub trait OnChainSettler: Send + Sync {
    fn verify_and_settle(
        &self,
        permit: &EvmPermitPayload,
    ) -> Result<SettlementReceipt, PermitError>;
}

/// Deterministic offline mock settler for CI and enclave unit tests.
/// Verifies EOA ECDSA signatures (when `signature_kind == EoaSecp256k1`), accepts
/// custom `ERC-1271` verifiers via callback, and rejects replayed permits.
pub struct MockEvmSettler {
    seen_replays: Mutex<BTreeSet<String>>,
    #[allow(clippy::type_complexity)]
    erc1271_verifier: Option<Box<dyn Fn(&str, &[u8; 32], &[u8]) -> bool + Send + Sync>>,
}

impl Default for MockEvmSettler {
    fn default() -> Self {
        Self::new()
    }
}

impl MockEvmSettler {
    pub fn new() -> Self {
        Self {
            seen_replays: Mutex::new(BTreeSet::new()),
            erc1271_verifier: None,
        }
    }

    pub fn with_erc1271_verifier<F>(mut self, f: F) -> Self
    where
        F: Fn(&str, &[u8; 32], &[u8]) -> bool + Send + Sync + 'static,
    {
        self.erc1271_verifier = Some(Box::new(f));
        self
    }
}

impl OnChainSettler for MockEvmSettler {
    fn verify_and_settle(
        &self,
        permit: &EvmPermitPayload,
    ) -> Result<SettlementReceipt, PermitError> {
        let digest = permit.eip712_signing_digest()?;
        let sig_bytes = permit.signature_bytes()?;
        match permit.signature_kind() {
            PayerSignatureKind::EoaSecp256k1 => {
                #[cfg(feature = "secp256k1")]
                {
                    let payer = parse_address(permit.payer())?;
                    eoa::verify_eoa_digest(&payer, &digest, &sig_bytes)?;
                }
                #[cfg(not(feature = "secp256k1"))]
                {
                    return Err(PermitError::InvalidSignature(
                        "secp256k1 feature disabled".into(),
                    ));
                }
            }
            PayerSignatureKind::Erc1271ContractWallet => {
                let ok = self
                    .erc1271_verifier
                    .as_ref()
                    .map(|f| f(permit.payer(), &digest, &sig_bytes))
                    .unwrap_or(!sig_bytes.is_empty());
                if !ok {
                    return Err(PermitError::InvalidSignature(
                        "ERC-1271 isValidSignature returned false".into(),
                    ));
                }
            }
        }

        let replay = permit.replay_key()?;
        {
            let mut seen = self.seen_replays.lock().expect("replay mutex poisoned");
            if !seen.insert(replay.clone()) {
                return Err(PermitError::ReplayDetected(replay));
            }
        }

        let settled_units = u64::try_from(permit.amount())
            .map_err(|_| PermitError::SettlementFailed("amount overflows u64".into()))?;
        let tx_hash = format!("0x{}", hex::encode(keccak256(replay.as_bytes())));
        Ok(SettlementReceipt {
            chain_id: permit.chain_id(),
            tx_hash,
            settled_units,
            payer: format_address(&parse_address(permit.payer())?),
            token_address: format_address(&parse_address(permit.token_address())?),
        })
    }
}

/// Live EVM RPC settler (`rpc` feature) using `alloy` HTTP providers on Ethereum & Base.
#[cfg(feature = "rpc")]
pub mod rpc_settler {
    use super::*;
    use alloy::network::EthereumWallet;
    use alloy::primitives::{Address, Bytes, FixedBytes, U256};
    use alloy::providers::ProviderBuilder;
    use alloy::signers::local::PrivateKeySigner;
    use alloy::sol;
    use std::collections::BTreeMap;

    sol! {
        #[sol(rpc)]
        interface IERC3009Usdc {
            function transferWithAuthorization(
                address from,
                address to,
                uint256 value,
                uint256 validAfter,
                uint256 validBefore,
                bytes32 nonce,
                bytes signature
            ) external;
        }

        #[sol(rpc)]
        interface IERC1271Wallet {
            function isValidSignature(bytes32 hash, bytes signature) external view returns (bytes4 magicValue);
        }
    }

    pub struct AlloyEvmSettler {
        relayer_signer: PrivateKeySigner,
        rpc_urls: BTreeMap<u64, String>,
        seen_replays: Mutex<BTreeSet<String>>,
    }

    impl AlloyEvmSettler {
        pub fn new(relayer_signer: PrivateKeySigner, rpc_urls: BTreeMap<u64, String>) -> Self {
            Self {
                relayer_signer,
                rpc_urls,
                seen_replays: Mutex::new(BTreeSet::new()),
            }
        }

        pub async fn settle_async(
            &self,
            permit: &EvmPermitPayload,
        ) -> Result<SettlementReceipt, PermitError> {
            let chain_id = permit.chain_id();
            let url = self
                .rpc_urls
                .get(&chain_id)
                .ok_or(PermitError::UnsupportedChain(chain_id))?;
            let replay = permit.replay_key()?;
            {
                let seen = self.seen_replays.lock().expect("replay mutex poisoned");
                if seen.contains(&replay) {
                    return Err(PermitError::ReplayDetected(replay));
                }
            }

            let wallet = EthereumWallet::from(self.relayer_signer.clone());
            let provider = ProviderBuilder::new().wallet(wallet).connect_http(
                url.parse()
                    .map_err(|e| PermitError::SettlementFailed(format!("invalid rpc url: {e}")))?,
            );

            let tx_hash = match permit {
                EvmPermitPayload::Erc3009 {
                    token_address,
                    from,
                    to,
                    value,
                    valid_after,
                    valid_before,
                    nonce_hex,
                    ..
                } => {
                    let token_addr = Address::from(parse_address(token_address)?);
                    let contract = IERC3009Usdc::new(token_addr, &provider);
                    let sig = Bytes::from(permit.signature_bytes()?);
                    let pending = contract
                        .transferWithAuthorization(
                            Address::from(parse_address(from)?),
                            Address::from(parse_address(to)?),
                            U256::from(*value),
                            U256::from(*valid_after),
                            U256::from(*valid_before),
                            FixedBytes::from(parse_bytes32(nonce_hex)?),
                            sig,
                        )
                        .send()
                        .await
                        .map_err(|e| PermitError::SettlementFailed(e.to_string()))?;
                    let receipt = pending
                        .get_receipt()
                        .await
                        .map_err(|e| PermitError::SettlementFailed(e.to_string()))?;
                    format!("{:#x}", receipt.transaction_hash)
                }
                _ => {
                    return Err(PermitError::SettlementFailed(
                        "live RPC settler currently executes ERC-3009; Permit2/EIP-2612 planned"
                            .into(),
                    ));
                }
            };

            self.seen_replays
                .lock()
                .expect("replay mutex poisoned")
                .insert(replay);
            let settled_units = u64::try_from(permit.amount())
                .map_err(|_| PermitError::SettlementFailed("amount overflows u64".into()))?;
            Ok(SettlementReceipt {
                chain_id,
                tx_hash,
                settled_units,
                payer: format_address(&parse_address(permit.payer())?),
                token_address: format_address(&parse_address(permit.token_address())?),
            })
        }
    }

    impl OnChainSettler for AlloyEvmSettler {
        fn verify_and_settle(
            &self,
            permit: &EvmPermitPayload,
        ) -> Result<SettlementReceipt, PermitError> {
            tokio::task::block_in_place(|| {
                tokio::runtime::Handle::current().block_on(self.settle_async(permit))
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use k256::ecdsa::SigningKey;

    #[test]
    fn base_and_ethereum_usdc_erc3009_sign_verify_and_replay_protection() {
        let sk_bytes = [0x42u8; 32];
        let sk = SigningKey::from_bytes((&sk_bytes).into()).unwrap();
        let payer_addr = eoa::address_from_verifying_key(sk.verifying_key());
        let recipient = [0x99u8; 20];
        let mint_commitment = [0x12u8; 32];
        let ctx_cred = [0x34u8; 32];
        let salt = [0x56u8; 16];

        let base_usdc = lookup_pinned_usdc(CHAIN_BASE_MAINNET).unwrap();
        assert_eq!(base_usdc.eip712_name, "USD Coin");
        assert_eq!(base_usdc.eip712_version, "2");

        let nonce = derive_erc3009_mint_nonce(
            CHAIN_BASE_MAINNET,
            &recipient,
            &mint_commitment,
            &ctx_cred,
            &salt,
        );
        let mut permit = EvmPermitPayload::Erc3009 {
            chain_id: CHAIN_BASE_MAINNET,
            token_address: base_usdc.token_address,
            from: format_address(&payer_addr),
            to: format_address(&recipient),
            value: 1_000_000,
            valid_after: 100,
            valid_before: 200,
            nonce_hex: format_bytes32(&nonce),
            client_salt_hex: format!("0x{}", hex::encode(salt)),
            signature_kind: PayerSignatureKind::EoaSecp256k1,
            signature_hex: String::new(),
        };
        eoa::sign_permit_eoa(&sk, &mut permit).unwrap();
        permit
            .validate_binding(&recipient, &mint_commitment, &ctx_cred, 150)
            .unwrap();

        let settler = MockEvmSettler::new();
        let receipt = settler.verify_and_settle(&permit).unwrap();
        assert_eq!(receipt.settled_units, 1_000_000);
        assert_eq!(receipt.chain_id, CHAIN_BASE_MAINNET);

        // Replay must fail.
        assert!(matches!(
            settler.verify_and_settle(&permit),
            Err(PermitError::ReplayDetected(_))
        ));

        // Front-running to a different mint_commitment must fail binding validation.
        let other_commitment = [0xABu8; 32];
        assert!(matches!(
            permit.validate_binding(&recipient, &other_commitment, &ctx_cred, 150),
            Err(PermitError::CommitmentMismatch)
        ));
    }

    #[test]
    fn permit2_witness_supports_pq_erc1271_smart_account_signatures() {
        let recipient = [0x77u8; 20];
        let wallet_addr = [0x55u8; 20];
        let usdc_eth = lookup_pinned_usdc(CHAIN_ETHEREUM_MAINNET).unwrap();
        let mint_commitment = [0xAAu8; 32];
        let ctx_cred = [0xBBu8; 32];

        // Arbitrary PQ ERC-1271 signature payload (e.g. SLH-DSA / ETHFALCON bytes).
        let pq_sig = vec![0xDEu8; 256];
        let permit = EvmPermitPayload::Permit2Witness {
            chain_id: CHAIN_ETHEREUM_MAINNET,
            permit2_address: format_address(&PERMIT2_CANONICAL_ADDRESS),
            token_address: usdc_eth.token_address,
            owner: format_address(&wallet_addr),
            spender: format_address(&recipient),
            to: format_address(&recipient),
            amount: 5_000_000,
            nonce: 7,
            deadline: 1_000,
            mint_commitment_hex: format_bytes32(&mint_commitment),
            ctx_cred_hex: format_bytes32(&ctx_cred),
            max_unit_amount: 5_000_000,
            signature_kind: PayerSignatureKind::Erc1271ContractWallet,
            signature_hex: format!("0x{}", hex::encode(&pq_sig)),
        };

        permit
            .validate_binding(&recipient, &mint_commitment, &ctx_cred, 500)
            .unwrap();
        let digest = permit.eip712_signing_digest().unwrap();

        let settler = MockEvmSettler::new().with_erc1271_verifier(move |addr, d, sig| {
            addr == format_address(&wallet_addr) && d == &digest && sig.len() == 256
        });
        let receipt = settler.verify_and_settle(&permit).unwrap();
        assert_eq!(receipt.settled_units, 5_000_000);
        assert_eq!(receipt.chain_id, CHAIN_ETHEREUM_MAINNET);
    }
}
