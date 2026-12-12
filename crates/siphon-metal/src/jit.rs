//! Runtime MSL JIT override loader and SHA-256 provenance registry for `siphon-metal`.
//!
//! Mirrors `siphon-cuda`'s Phase 1 JIT override system for Apple Silicon Metal:
//! - `SIPHON_METAL_JIT_DIR`: points directly at a directory containing per-function `.metal`
//!   overrides (and optional `manifest.json`).
//! - `SIPHON_METAL_JIT_CACHE=1`: loads overrides from `$HOME/.cache/siphon/kernels/metal/`.
//!
//! Single-function `.metal` files named `<kernel_name>.metal` (e.g. `siphon_linear_f32.metal`)
//! are discovered automatically, or declared explicitly in `manifest.json` with optional
//! `source_sha256` verification.

use std::{
    collections::BTreeMap,
    env,
    fmt::Write as _,
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context as _, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

/// Environment variable pointing directly at a Metal kernel override directory.
pub const ENV_METAL_JIT_DIR: &str = "SIPHON_METAL_JIT_DIR";

/// Environment variable enabling `$HOME/.cache/siphon/kernels/metal/`.
pub const ENV_METAL_JIT_CACHE: &str = "SIPHON_METAL_JIT_CACHE";

/// Current `manifest.json` schema version.
pub const MANIFEST_SCHEMA_VERSION: u32 = 1;

const fn default_schema_version() -> u32 {
    MANIFEST_SCHEMA_VERSION
}

/// Per-function override entry inside `manifest.json`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MetalFunctionOverrideEntry {
    /// Path to the `.metal` source file relative to the override directory (or absolute).
    pub source: String,
    /// Optional SHA-256 hex digest verified against the `.metal` source bytes.
    #[serde(default)]
    pub source_sha256: Option<String>,
}

/// Optional `manifest.json` placed in a Metal JIT override directory.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MetalJitManifest {
    /// Schema version (must equal [`MANIFEST_SCHEMA_VERSION`]).
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    /// Per-function overrides keyed by Metal kernel symbol name.
    #[serde(default)]
    pub functions: BTreeMap<String, MetalFunctionOverrideEntry>,
}

impl Default for MetalJitManifest {
    fn default() -> Self {
        Self {
            schema_version: MANIFEST_SCHEMA_VERSION,
            functions: BTreeMap::new(),
        }
    }
}

impl MetalJitManifest {
    /// Parses and validates a Metal JIT `manifest.json`.
    pub fn parse(json: &str) -> anyhow::Result<Self> {
        let manifest: Self =
            serde_json::from_str(json).context("failed to parse Metal JIT manifest.json")?;
        ensure!(
            manifest.schema_version == MANIFEST_SCHEMA_VERSION,
            "unsupported Metal JIT manifest schema_version {} (expected {MANIFEST_SCHEMA_VERSION})",
            manifest.schema_version
        );
        Ok(manifest)
    }
}

/// Resolved single-function `.metal` source override with SHA-256 provenance.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MetalSourceOverride {
    /// Metal kernel symbol name (e.g. `"siphon_linear_f32"`).
    pub function: String,
    /// Path to the override `.metal` file on disk.
    pub path: PathBuf,
    /// Full UTF-8 MSL source text.
    pub source: String,
    /// Lowercase hex SHA-256 digest of `source.as_bytes()`.
    pub sha256: String,
}

/// Metadata recorded after successfully compiling and binding a Metal JIT override.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoadedOverride {
    /// Metal kernel symbol name.
    pub function: String,
    /// Override `.metal` file path.
    pub path: PathBuf,
    /// SHA-256 hex digest of the compiled MSL source.
    pub sha256: String,
}

/// Computes a lowercase hexadecimal SHA-256 digest of `bytes`.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        let _ = write!(out, "{b:02x}");
    }
    out
}

/// Resolves the active Metal JIT override directory from `SIPHON_METAL_JIT_DIR` or
/// `SIPHON_METAL_JIT_CACHE=1` (`$HOME/.cache/siphon/kernels/metal/`).
#[must_use]
pub fn resolve_override_dir_from_env() -> Option<PathBuf> {
    if let Ok(dir) = env::var(ENV_METAL_JIT_DIR)
        && !dir.trim().is_empty()
    {
        return Some(PathBuf::from(dir));
    }
    if let Ok(flag) = env::var(ENV_METAL_JIT_CACHE)
        && matches!(flag.trim(), "1" | "true" | "TRUE" | "yes" | "YES")
        && let Ok(home) = env::var("HOME")
    {
        return Some(
            PathBuf::from(home)
                .join(".cache")
                .join("siphon")
                .join("kernels")
                .join("metal"),
        );
    }
    None
}

/// Discovers and loads single-function `.metal` overrides from `dir`.
///
/// If `manifest.json` exists in `dir`, entries declared in `manifest.functions` are loaded and
/// verified against `source_sha256` (when present). Any standalone `<fn_name>.metal` files in
/// `dir` not already listed in `manifest.json` are also discovered automatically.
pub fn load_overrides_from_dir(
    dir: &Path,
) -> anyhow::Result<BTreeMap<String, MetalSourceOverride>> {
    let mut overrides = BTreeMap::new();
    if !dir.exists() {
        return Ok(overrides);
    }

    let manifest_path = dir.join("manifest.json");
    if manifest_path.is_file() {
        let raw = fs::read_to_string(&manifest_path)
            .with_context(|| format!("failed to read {}", manifest_path.display()))?;
        let manifest = MetalJitManifest::parse(&raw)?;
        for (func, entry) in manifest.functions {
            let src_path = {
                let p = PathBuf::from(&entry.source);
                if p.is_absolute() { p } else { dir.join(p) }
            };
            let source = fs::read_to_string(&src_path)
                .with_context(|| format!("failed to read override {}", src_path.display()))?;
            let digest = sha256_hex(source.as_bytes());
            if let Some(expected) = &entry.source_sha256 {
                ensure!(
                    digest.eq_ignore_ascii_case(expected),
                    "SHA-256 mismatch for Metal override '{func}' ({}): expected {expected}, got {digest}",
                    src_path.display()
                );
            }
            overrides.insert(
                func.clone(),
                MetalSourceOverride {
                    function: func,
                    path: src_path,
                    source,
                    sha256: digest,
                },
            );
        }
    }

    for entry in fs::read_dir(dir).with_context(|| format!("failed to scan {}", dir.display()))? {
        let entry = entry?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let is_metal = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("metal"));
        if !is_metal {
            continue;
        }
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        if overrides.contains_key(stem) {
            continue;
        }
        let source = fs::read_to_string(&path)
            .with_context(|| format!("failed to read {}", path.display()))?;
        let digest = sha256_hex(source.as_bytes());
        overrides.insert(
            stem.to_owned(),
            MetalSourceOverride {
                function: stem.to_owned(),
                path,
                source,
                sha256: digest,
            },
        );
    }

    Ok(overrides)
}
