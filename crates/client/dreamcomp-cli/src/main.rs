use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;

use anyhow::{Context, bail};
use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use clap::{Parser, Subcommand};
use dreamcomp_attest_core::{
    AccessControlPolicy, AttestationEnvelope, AttestedCompileRequest, CapabilitySpec, CompileTarget,
    ModuleSignature, SignatureAlgorithm, TrustedSignerKey, TrustTier, VerificationPolicy,
    hash_external_bytes,
};
use dreamcomp_client::{
    TcpEnclaveEndpoint, VerifierRegistry, compile_via_enclave, parse_target, sign_module_ed25519,
    verify_detached_envelope,
};
use dreamcomp_tee_gcp::{
    DevMockTeeVerifier, Ed25519OidcJwtVerifier, GcpConfidentialSpaceVerifier,
};
use dreamcomp_tee_zk::{DeterministicCommitmentStubBackend, Tier2ZkVerifier};
use ed25519_dalek::{SigningKey, VerifyingKey};

#[derive(Parser)]
#[command(name = "dreamcomp")]
#[command(about = "Open-source client CLI for jsaw-backed attested TEE compilation")]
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
            println!("wrote secret key to {} and trusted public key to {}", secret_out.display(), trusted_out.display());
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
        Commands::Compile {
            enclave,
            entry,
            modules,
            signatures,
            policy,
            target,
            assumptions,
            ffi,
            output,
            attestation_out,
            gcp_issuer_vk_b64,
            gcp_audience,
            image_digests,
            allow_dev_mock,
        } => {
            let target_enum: CompileTarget = parse_target(&target)
                .with_context(|| format!("unknown compile target {target:?}"))?;
            let policy_val: AccessControlPolicy =
                serde_json::from_slice(&fs::read(&policy)?)?;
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
            let res = compile_via_enclave(&mut endpoint, &registry, &ver_policy, &req)?;

            fs::write(&output, &res.artifact_bytes)?;
            fs::write(&attestation_out, serde_json::to_string_pretty(&res.envelope)?)?;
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
    if allow_dev_mock {
        registry.register(DevMockTeeVerifier);
    }
    if let Some(vk_b64) = gcp_issuer_vk_b64 {
        let vk_bytes: [u8; 32] = URL_SAFE_NO_PAD
            .decode(vk_b64.trim())?
            .try_into()
            .map_err(|_| anyhow::anyhow!("GCP issuer VK must be 32 bytes"))?;
        let vk = VerifyingKey::from_bytes(&vk_bytes)?;
        let jwt_v = Ed25519OidcJwtVerifier {
            issuer_vk: vk,
            expected_audience: gcp_audience.to_owned(),
            require_secboot: true,
            require_dbg_disabled: true,
        };
        registry.register(GcpConfidentialSpaceVerifier::new(
            Box::new(jwt_v),
            image_digests.iter().cloned(),
        ));
    }
    // Tier 2 stub verifier registration hook (zero trust in GCP when real backend wired).
    let _ = std::marker::PhantomData::<Tier2ZkVerifier<DeterministicCommitmentStubBackend>>;

    let min_trust_tier = if allow_dev_mock {
        TrustTier::DevInsecureMock
    } else {
        TrustTier::Tier1GcpConfidentialSpace
    };
    let mut allowed_gcp_image_digests = BTreeSet::new();
    for d in image_digests {
        allowed_gcp_image_digests.insert(d.clone());
    }
    if !allow_dev_mock && gcp_issuer_vk_b64.is_none() {
        bail!("must supply --gcp-issuer-vk-b64 (or --allow-dev-mock for insecure dev testing)");
    }

    Ok((
        registry,
        VerificationPolicy {
            min_trust_tier,
            allowed_compiler_measurements: BTreeSet::new(),
            allowed_gcp_image_digests,
            allowed_tier2_vk_hashes: BTreeSet::new(),
        },
    ))
}
