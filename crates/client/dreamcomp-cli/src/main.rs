use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;

use anyhow::{Context, bail};
use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use clap::{Parser, Subcommand};
use dreamcomp_attest_core::{
    AccessControlPolicy, AttestationEnvelope, AttestedCompileRequest, CapabilitySpec,
    CompileTarget, ModuleSignature, SignatureAlgorithm, TrustTier, TrustedSignerKey,
    VerificationPolicy, hash_external_bytes,
};
use dreamcomp_client::{
    EcashWalletFile, TcpEnclaveEndpoint, VerifierRegistry, compile_paid_via_enclave,
    compile_via_enclave, mint_vole_act_with_permit, parse_target, sign_module_ed25519,
    verify_detached_envelope,
};
use dreamcomp_ecash::research;
use dreamcomp_evm_permits::eoa;
use dreamcomp_tee_gcp::{DevMockTeeVerifier, Ed25519OidcJwtVerifier, GcpConfidentialSpaceVerifier};
use dreamcomp_tee_zk::{DeterministicCommitmentStubBackend, Tier2ZkVerifier};
use ed25519_dalek::{SigningKey, VerifyingKey};

#[derive(Parser)]
#[command(name = "dreamcomp")]
#[command(about = "Open-source client CLI for jsaw-backed attested TEE compilation & PQ ecash")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Generate an Ed25519 module-signing keypair JSON.
    Keygen {
        #[arg(long)]
        key_id: String,
        #[arg(long)]
        secret_out: PathBuf,
        #[arg(long)]
        trusted_out: PathBuf,
    },

    /// Sign an ESM or `.wasm` module file into a detached `.sig.json`.
    SignModule {
        #[arg(long)]
        key_id: String,
        #[arg(long)]
        secret_key: PathBuf,
        #[arg(long)]
        module_path: String,
        #[arg(long)]
        file: PathBuf,
        #[arg(long = "cap")]
        capabilities: Vec<String>,
        #[arg(long = "exclusive-cap")]
        exclusive_capabilities: Vec<String>,
        #[arg(long = "ext")]
        allowed_externals: Vec<String>,
        #[arg(short, long)]
        output: PathBuf,
    },

    /// Hash an external artifact file with domain separation (`<external_id>`).
    HashExternal {
        #[arg(long)]
        external_id: String,
        #[arg(long)]
        file: PathBuf,
    },

    /// Inspect or initialize a local post-quantum ecash wallet JSON.
    Wallet {
        #[arg(long, default_value = "dreamcomp-wallet.json")]
        wallet: PathBuf,
        #[arg(long)]
        init: bool,
    },

    /// Print the open-source post-quantum ecash scheme research comparison table.
    EcashSchemes,

    /// Mint unlinkable PQ VOLE-ACT ecash from an Ethereum or Base USDC ERC-3009 permit.
    Mint {
        #[arg(long)]
        enclave: String,
        #[arg(long, default_value = "dreamcomp-wallet.json")]
        wallet: PathBuf,
        /// EVM chain ID (`8453` Base, `1` Ethereum, `84532` Base Sepolia, `11155111` Sepolia).
        #[arg(long, default_value_t = 8453)]
        chain_id: u64,
        /// Amount in USDC micro-units (`1_000_000` = 1.00 USDC).
        #[arg(long)]
        amount_units: u64,
        /// Hex-encoded 32-byte EVM EOA private key (for signing ERC-3009 TransferWithAuthorization).
        #[arg(long)]
        evm_secret_key_hex: String,
        #[arg(long, default_value_t = 0)]
        valid_after: u64,
        #[arg(long, default_value_t = 4_000_000_000)]
        valid_before: u64,
        #[arg(long)]
        gcp_issuer_vk_b64: Option<String>,
        #[arg(long, default_value = "https://dreamcomp.attest/tee")]
        gcp_audience: String,
        #[arg(long = "image-digest")]
        image_digests: Vec<String>,
        #[arg(long)]
        allow_dev_mock: bool,
    },

    /// Encrypt and compile a module bundle via an attested enclave endpoint.
    Compile {
        #[arg(long)]
        enclave: String,
        #[arg(long)]
        entry: String,
        /// Module mappings in `<rel_path>=<disk_path>` form.
        #[arg(long = "module")]
        modules: Vec<String>,
        /// Detached signature mappings in `<rel_path>=<sig.json>` form.
        #[arg(long = "sig")]
        signatures: Vec<String>,
        #[arg(long)]
        policy: PathBuf,
        #[arg(long, default_value = "wasm_nano_mvp")]
        target: String,
        #[arg(long = "assumption")]
        assumptions: Vec<String>,
        #[arg(long)]
        ffi: Option<PathBuf>,
        /// Optional PQ ecash wallet file to pay metered compilation fees unlinkably.
        #[arg(long)]
        wallet: Option<PathBuf>,
        #[arg(long)]
        output: PathBuf,
        #[arg(long)]
        attestation_out: PathBuf,
        #[arg(long)]
        gcp_issuer_vk_b64: Option<String>,
        #[arg(long, default_value = "https://dreamcomp.attest/tee")]
        gcp_audience: String,
        #[arg(long = "image-digest")]
        image_digests: Vec<String>,
        #[arg(long)]
        allow_dev_mock: bool,
    },

    /// Verify an artifact against a saved AttestationEnvelope JSON.
    VerifyArtifact {
        #[arg(long)]
        artifact: PathBuf,
        #[arg(long)]
        attestation: PathBuf,
        #[arg(long)]
        gcp_issuer_vk_b64: Option<String>,
        #[arg(long, default_value = "https://dreamcomp.attest/tee")]
        gcp_audience: String,
        #[arg(long = "image-digest")]
        image_digests: Vec<String>,
        #[arg(long)]
        allow_dev_mock: bool,
    },
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Keygen {
            key_id,
            secret_out,
            trusted_out,
        } => {
            let mut rng = rand::rng();
            let sk = SigningKey::generate(&mut rng);
            let vk = sk.verifying_key();
            let sk_b64 = URL_SAFE_NO_PAD.encode(sk.to_bytes());
            fs::write(&secret_out, format!("{sk_b64}\n"))?;
            let trusted = TrustedSignerKey::from_ed25519(key_id, &vk);
            fs::write(&trusted_out, serde_json::to_string_pretty(&trusted)?)?;
            println!(
                "wrote secret key to {} and trusted public key to {}",
                secret_out.display(),
                trusted_out.display()
            );
        }
        Commands::SignModule {
            key_id,
            secret_key,
            module_path,
            file,
            capabilities,
            exclusive_capabilities,
            allowed_externals,
            output,
        } => {
            let sk_b64 = fs::read_to_string(&secret_key)?;
            let sk_bytes: [u8; 32] = URL_SAFE_NO_PAD
                .decode(sk_b64.trim())?
                .try_into()
                .map_err(|_| anyhow::anyhow!("secret key must be 32 bytes"))?;
            let sk = SigningKey::from_bytes(&sk_bytes);
            let content = fs::read(&file)?;

            let mut caps = Vec::new();
            for c in capabilities {
                caps.push(CapabilitySpec {
                    name: c,
                    exclusive: false,
                });
            }
            for c in exclusive_capabilities {
                caps.push(CapabilitySpec {
                    name: c,
                    exclusive: true,
                });
            }
            let mut ext_map = BTreeMap::new();
            for pair in allowed_externals {
                let (id, hash) = pair
                    .split_once('=')
                    .context("--ext expects <external_id>=<sha3_256_hex>")?;
                ext_map.insert(id.to_owned(), hash.to_owned());
            }

            let sig = sign_module_ed25519(key_id, &sk, &module_path, &content, caps, ext_map)?;
            fs::write(&output, serde_json::to_string_pretty(&sig)?)?;
            println!("signed {} -> {}", module_path, output.display());
        }
        Commands::HashExternal { external_id, file } => {
            let bytes = fs::read(&file)?;
            println!("{}", hash_external_bytes(&external_id, &bytes));
        }
        Commands::Wallet { wallet, init } => {
            let w = EcashWalletFile::load_or_create(&wallet)?;
            if init || !wallet.exists() {
                w.save_atomic(&wallet)?;
            }
            println!(
                "wallet={} vole_act_credentials={} vole_act_balance_units={} pomfrit_coins={} pomfrit_balance_units={}",
                wallet.display(),
                w.vole_act_credentials.len(),
                w.total_vole_act_balance(),
                w.pomfrit_coins.len(),
                w.total_pomfrit_balance()
            );
        }
        Commands::EcashSchemes => {
            println!("{}", serde_json::to_string_pretty(&research::catalog())?);
        }
        Commands::Mint {
            enclave,
            wallet,
            chain_id,
            amount_units,
            evm_secret_key_hex,
            valid_after,
            valid_before,
            gcp_issuer_vk_b64,
            gcp_audience,
            image_digests,
            allow_dev_mock,
        } => {
            let clean = evm_secret_key_hex
                .strip_prefix("0x")
                .or_else(|| evm_secret_key_hex.strip_prefix("0X"))
                .unwrap_or(&evm_secret_key_hex);
            let sk_raw: [u8; 32] = hex::decode(clean)?
                .try_into()
                .map_err(|_| anyhow::anyhow!("evm secret key must be 32 bytes"))?;
            let evm_sk = k256::ecdsa::SigningKey::from_bytes((&sk_raw).into())?;
            let payer_addr = eoa::address_from_verifying_key(evm_sk.verifying_key());
            let payer_hex = format!("0x{}", hex::encode(payer_addr));

            let (registry, ver_policy) = build_verifiers(
                gcp_issuer_vk_b64.as_deref(),
                &gcp_audience,
                &image_digests,
                allow_dev_mock,
            )?;
            let mut endpoint = TcpEnclaveEndpoint::new(enclave);
            let mut w = EcashWalletFile::load_or_create(&wallet)?;

            let resp = mint_vole_act_with_permit(
                &mut endpoint,
                &registry,
                &ver_policy,
                &mut w,
                chain_id,
                &payer_hex,
                amount_units,
                valid_after,
                valid_before,
                |permit| Ok(eoa::sign_permit_eoa(&evm_sk, permit)?),
            )?;
            w.save_atomic(&wallet)?;
            println!(
                "minted chain={} tx={} settled_units={} wallet_balance_units={}",
                resp.settlement.chain_id,
                resp.settlement.tx_hash,
                resp.settlement.settled_units,
                w.total_vole_act_balance()
            );
        }
        Commands::Compile {
            enclave,
            entry,
            modules,
            signatures,
            policy,
            target,
            assumptions,
            ffi,
            wallet,
            output,
            attestation_out,
            gcp_issuer_vk_b64,
            gcp_audience,
            image_digests,
            allow_dev_mock,
        } => {
            let target_enum: CompileTarget = parse_target(&target)
                .with_context(|| format!("unknown compile target {target:?}"))?;
            let policy_val: AccessControlPolicy = serde_json::from_slice(&fs::read(&policy)?)?;
            let ffi_manifest: serde_json::Value = match ffi {
                Some(p) => serde_json::from_slice(&fs::read(p)?)?,
                None => serde_json::Value::Null,
            };

            let mut js_modules = BTreeMap::new();
            let mut wasm_members = BTreeMap::new();
            for spec in modules {
                let (rel, disk) = spec
                    .split_once('=')
                    .context("--module expects <rel_path>=<disk_path>")?;
                if rel.ends_with(".wasm") {
                    wasm_members.insert(rel.to_owned(), fs::read(disk)?);
                } else {
                    js_modules.insert(rel.to_owned(), fs::read_to_string(disk)?);
                }
            }

            let mut sigs: BTreeMap<String, ModuleSignature> = BTreeMap::new();
            for spec in signatures {
                let (rel, disk) = spec
                    .split_once('=')
                    .context("--sig expects <rel_path>=<sig.json>")?;
                let sig: ModuleSignature = serde_json::from_slice(&fs::read(disk)?)?;
                let _ = SignatureAlgorithm::Ed25519;
                sigs.insert(rel.to_owned(), sig);
            }

            let req = AttestedCompileRequest {
                entry,
                modules: js_modules,
                wasm_members,
                signatures: sigs,
                policy: policy_val,
                supplied_external_hashes: BTreeMap::new(),
                ffi: ffi_manifest,
                assumptions,
                target: target_enum,
                now_unix_secs: None,
            };

            let (registry, ver_policy) = build_verifiers(
                gcp_issuer_vk_b64.as_deref(),
                &gcp_audience,
                &image_digests,
                allow_dev_mock,
            )?;
            let mut endpoint = TcpEnclaveEndpoint::new(enclave);

            let res = if let Some(wallet_path) = wallet {
                let mut w = EcashWalletFile::load_or_create(&wallet_path)?;
                let paid =
                    compile_paid_via_enclave(&mut endpoint, &registry, &ver_policy, &mut w, &req)?;
                w.save_atomic(&wallet_path)?;
                if let Some(rcpt) = &paid.payment_receipt {
                    eprintln!(
                        "ecash paid charged_units={} refunded_units={} remaining_wallet_units={}",
                        rcpt.charged_units,
                        rcpt.refunded_units,
                        w.total_vole_act_balance()
                    );
                }
                paid.result
            } else {
                compile_via_enclave(&mut endpoint, &registry, &ver_policy, &req)?
            };

            fs::write(&output, &res.artifact_bytes)?;
            fs::write(
                &attestation_out,
                serde_json::to_string_pretty(&res.envelope)?,
            )?;
            println!(
                "compiled target={} bytes={} folded_attestations={} exports={:?}",
                res.target.as_str(),
                res.artifact_bytes.len(),
                res.folded_attestations,
                res.exports
            );
        }
        Commands::VerifyArtifact {
            artifact,
            attestation,
            gcp_issuer_vk_b64,
            gcp_audience,
            image_digests,
            allow_dev_mock,
        } => {
            let bytes = fs::read(&artifact)?;
            let envelope: AttestationEnvelope = serde_json::from_slice(&fs::read(&attestation)?)?;
            let (registry, ver_policy) = build_verifiers(
                gcp_issuer_vk_b64.as_deref(),
                &gcp_audience,
                &image_digests,
                allow_dev_mock,
            )?;
            verify_detached_envelope(&registry, &ver_policy, &envelope, &bytes)?;
            println!(
                "verified artifact={} tier={} measurement={}",
                envelope.claims.artifact_sha3_256,
                envelope.claims.trust_tier.as_str(),
                envelope.claims.compiler_measurement
            );
        }
    }
    Ok(())
}

fn build_verifiers(
    gcp_issuer_vk_b64: Option<&str>,
    gcp_audience: &str,
    image_digests: &[String],
    allow_dev_mock: bool,
) -> anyhow::Result<(VerifierRegistry, VerificationPolicy)> {
    let mut registry = VerifierRegistry::new();
    let mut min_tier = TrustTier::Tier1GcpConfidentialSpace;

    if let Some(vk_b64) = gcp_issuer_vk_b64 {
        let vk_bytes: [u8; 32] = URL_SAFE_NO_PAD
            .decode(vk_b64)?
            .try_into()
            .map_err(|_| anyhow::anyhow!("--gcp-issuer-vk-b64 must be 32 bytes"))?;
        let issuer_vk = VerifyingKey::from_bytes(&vk_bytes)?;
        registry.register(GcpConfidentialSpaceVerifier::new(
            Box::new(Ed25519OidcJwtVerifier {
                issuer_vk,
                expected_audience: gcp_audience.to_owned(),
                require_secboot: true,
                require_dbg_disabled: true,
            }),
            image_digests.iter().cloned(),
        ));
    } else if !allow_dev_mock {
        bail!("--gcp-issuer-vk-b64 is required unless --allow-dev-mock is passed");
    }

    if allow_dev_mock {
        registry.register(DevMockTeeVerifier);
        min_tier = TrustTier::DevInsecureMock;
    }

    registry.register(Tier2ZkVerifier {
        backend: DeterministicCommitmentStubBackend::new([0u8; 32]),
    });

    let policy = VerificationPolicy {
        min_trust_tier: min_tier,
        allowed_compiler_measurements: BTreeSet::new(),
        allowed_gcp_image_digests: image_digests.iter().cloned().collect(),
        allowed_tier2_vk_hashes: BTreeSet::new(),
    };
    Ok((registry, policy))
}
