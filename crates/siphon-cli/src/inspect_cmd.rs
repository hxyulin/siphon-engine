//! `siphon inspect <MODEL_DIR_OR_URL>`: fast (< 0.5s) checkpoint preflight inspection over
//! local directories or remote `http://` servers using `config.json`/`params.json` +
//! `ShardIndex` headers only (zero tensor reads), plus `--graph` IR & arena planning.

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    time::Instant,
};

use anyhow::{Context as _, Result};
use clap::{Arg, ArgAction, ArgMatches, Command, ValueHint, value_parser};
use laminar_core::graph;
use serde::Serialize;
use siphon::{
    DecoderArchSpec, Dfly2Spec, FfnSpec, MixerSpec, ModelConfig, ResidualSpec, SpeculatorSpec,
};
use siphon_runtime::weight_loader::ShardIndex;

/// Builds the clap command definition for `siphon inspect`.
pub(crate) fn command() -> Command {
    Command::new("inspect")
        .about("Fast checkpoint preflight: architecture, dtype/family breakdown, backend checks, or --graph IR")
        .args_override_self(true)
        .arg(
            Arg::new("model_dir")
                .value_name("MODEL_DIR_OR_URL")
                .value_hint(ValueHint::DirPath)
                .value_parser(value_parser!(PathBuf))
                .help("Local checkpoint directory or http://host:port URL")
                .required(true),
        )
        .arg(
            Arg::new("all")
                .long("all")
                .action(ArgAction::SetTrue)
                .help("List each tensor individually"),
        )
        .arg(
            Arg::new("patterns")
                .long("patterns")
                .action(ArgAction::SetTrue)
                .help("List grouped tensor name patterns (with layer/expert indices collapsed to *)"),
        )
        .arg(
            Arg::new("graph")
                .long("graph")
                .action(ArgAction::SetTrue)
                .help("Lower config.json into siphon-graph IR, run fusion passes, and plan the activation arena"),
        )
        .arg(
            Arg::new("backend")
                .long("backend")
                .value_name("PROFILE")
                .default_value(default_backend_profile_str())
                .value_parser(value_parser!(graph::BackendProfile))
                .help("Target backend profile for preflight and --graph (cuda-sm120, cuda-sm89, metal, cpu, vulkan)"),
        )
        .arg(
            Arg::new("batch")
                .long("batch")
                .value_name("N")
                .default_value("1")
                .value_parser(value_parser!(usize))
                .help("Batch size for --graph activation arena planning"),
        )
        .arg(
            Arg::new("seq_len")
                .long("seq-len")
                .value_name("N")
                .default_value("1")
                .value_parser(value_parser!(usize))
                .help("Sequence length per stream for --graph planning (1 for decode)"),
        )
        .arg(
            Arg::new("kv_len")
                .long("kv-len")
                .value_name("N")
                .default_value("4096")
                .value_parser(value_parser!(usize))
                .help("Per-stream KV cache length in tokens for --graph sizing"),
        )
        .arg(
            Arg::new("offload_experts")
                .long("offload-experts")
                .value_name("N")
                .default_value("0")
                .value_parser(value_parser!(usize))
                .help("Number of MoE layers to offload to CPU SIMD for --graph"),
        )
        .arg(
            Arg::new("json")
                .long("json")
                .action(ArgAction::SetTrue)
                .help("Emit structured JSON output (preflight report or --graph IR)"),
        )
}

const fn default_backend_profile_str() -> &'static str {
    if cfg!(target_os = "macos") {
        "metal"
    } else {
        "cuda-sm120"
    }
}

const fn default_backend_profile() -> graph::BackendProfile {
    if cfg!(target_os = "macos") {
        graph::BackendProfile::Metal
    } else {
        graph::BackendProfile::CudaSm120
    }
}

#[derive(Clone, Copy)]
struct GraphInspectOptions {
    backend: graph::BackendProfile,
    batch: usize,
    seq_len: usize,
    kv_len: usize,
    offload_experts: usize,
    json: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
enum WeightFamily {
    EmbedLmHead,
    AttentionMla,
    RoutedMoe,
    SharedDenseFfn,
    Engram,
    Drafter,
    NormsOther,
}

impl WeightFamily {
    const fn label(self) -> &'static str {
        match self {
            Self::EmbedLmHead => "Embed / LM Head",
            Self::AttentionMla => "Attention / MLA / SSM",
            Self::RoutedMoe => "Routed MoE",
            Self::SharedDenseFfn => "Shared / Dense FFN",
            Self::Engram => "Engram",
            Self::Drafter => "Drafter / MTP",
            Self::NormsOther => "Norms / Vision / Other",
        }
    }
}

/// Classifies a safetensors weight key into a logical parameter family.
fn classify_weight_family(name: &str) -> WeightFamily {
    let lower = name.to_ascii_lowercase();
    if lower.contains("engram") || lower.contains("hash_embed") {
        return WeightFamily::Engram;
    }
    if lower.contains("dfly")
        || lower.contains("dflash")
        || lower.contains("drafter")
        || lower.contains("dspark")
        || lower.starts_with("mtp.")
        || lower.contains(".mtp.")
        || lower.contains("nextn")
    {
        return WeightFamily::Drafter;
    }
    if lower.contains("embed_tokens")
        || lower.contains("tok_embeddings")
        || lower.contains("word_embeddings")
        || lower.ends_with("embeddings.weight")
        || lower.contains("lm_head")
        || lower.contains("output.weight")
        || lower.starts_with("output.")
    {
        return WeightFamily::EmbedLmHead;
    }
    if lower.contains("shared_experts")
        || lower.contains("shared_expert")
        || lower.contains("mlp.shared")
        || lower.contains("ffn_shared")
    {
        return WeightFamily::SharedDenseFfn;
    }
    if lower.contains(".experts.")
        || lower.contains("block_sparse_moe")
        || lower.contains(".moe.")
        || lower.contains("routed_experts")
        || lower.contains("mixer.experts")
        || lower.contains("mixer.gate.")
        || lower.contains("mlp.gate.")
        || lower.contains("mlp.router")
        || lower.contains("e_score_correction_bias")
        || lower.contains("expert_bias")
    {
        return WeightFamily::RoutedMoe;
    }
    if lower.contains("self_attn")
        || lower.contains(".attention.")
        || lower.contains(".attn.")
        || lower.contains(".mla.")
        || lower.contains("q_proj")
        || lower.contains("k_proj")
        || lower.contains("v_proj")
        || lower.contains("o_proj")
        || lower.contains("q_a_proj")
        || lower.contains("q_b_proj")
        || lower.contains("kv_a_proj")
        || lower.contains("kv_b_proj")
        || lower.contains("qkv_proj")
        || lower.contains("indexer")
        || lower.contains("mamba")
        || lower.contains("linear_attn")
        || lower.contains("conv1d")
        || lower.contains("in_proj")
        || lower.contains("out_proj")
        || lower.contains(".ssm.")
        || lower.contains("a_log")
        || lower.contains("dt_bias")
    {
        return WeightFamily::AttentionMla;
    }
    if lower.contains(".mlp.")
        || lower.contains("feed_forward")
        || lower.contains(".ffn.")
        || lower.contains("gate_proj")
        || lower.contains("up_proj")
        || lower.contains("down_proj")
        || lower.contains("gate_up_proj")
        || lower.contains(".fc1.")
        || lower.contains(".fc2.")
        || lower.contains(".w1.")
        || lower.contains(".w2.")
        || lower.contains(".w3.")
    {
        return WeightFamily::SharedDenseFfn;
    }
    WeightFamily::NormsOther
}

#[derive(Debug, Clone, Serialize)]
struct BucketStat {
    label: String,
    tensors: usize,
    bytes: u64,
    gib: f64,
    pct: f64,
}

#[derive(Debug, Clone, Serialize)]
struct PreflightNote {
    severity: String,
    message: String,
}

#[derive(Debug, Clone, Serialize)]
struct InspectReport {
    source: String,
    elapsed_ms: f64,
    backend: String,
    arch_name: String,
    summary_line: String,
    generic_decoder_supported: bool,
    layers: usize,
    hidden: usize,
    vocab: usize,
    max_position_embeddings: usize,
    residual: String,
    mixers: Vec<String>,
    ffns: Vec<String>,
    engram: Option<String>,
    speculator: String,
    total_tensors: usize,
    total_bytes: u64,
    total_gib: f64,
    by_dtype: Vec<BucketStat>,
    by_family: Vec<BucketStat>,
    preflight: Vec<PreflightNote>,
}

fn summarize_mixers(spec: &DecoderArchSpec) -> Vec<String> {
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for layer in &spec.layers {
        let label = match &layer.mixer {
            MixerSpec::None => "None (FFN-only)".to_owned(),
            MixerSpec::GqaAttn {
                n_q,
                n_kv,
                head_dim,
                window,
                kv_enc,
                ..
            } => match window {
                Some(w) => {
                    format!("SWA-GQA (n_q={n_q}, n_kv={n_kv}, d={head_dim}, w={w}, kv={kv_enc:?})")
                }
                None => format!("GQA (n_q={n_q}, n_kv={n_kv}, d={head_dim}, kv={kv_enc:?})"),
            },
            MixerSpec::Mla {
                n_q,
                kv_lora_rank,
                qk_nope_head_dim,
                qk_rope_head_dim,
                v_head_dim,
                window,
                indexer,
                ..
            } => {
                let win = window.map_or_else(|| "global".to_owned(), |w| format!("swa={w}"));
                let idx = if indexer.is_some() { "+indexer" } else { "" };
                format!(
                    "MLA (n_q={n_q}, kv_lora={kv_lora_rank}, d={qk_nope_head_dim}+{qk_rope_head_dim}/{v_head_dim}, {win}{idx})"
                )
            }
            MixerSpec::SparseAttn {
                kind,
                n_q,
                n_kv,
                head_dim,
                top_k,
                ..
            } => format!("Sparse-{kind:?} (n_q={n_q}, n_kv={n_kv}, d={head_dim}, top_k={top_k})"),
            MixerSpec::Mamba2 {
                num_heads,
                head_dim,
                ssm_state_size,
                ..
            } => format!("Mamba-2 (h={num_heads}, d={head_dim}, state={ssm_state_size})"),
            MixerSpec::Gdn {
                n_qk_heads,
                n_v_heads,
                qk_head_dim,
                ..
            } => format!("GDN (qk={n_qk_heads}, v={n_v_heads}, d={qk_head_dim})"),
            MixerSpec::Gdp {
                n_qk_heads,
                n_v_heads,
                num_householder,
                ..
            } => format!("GDP (qk={n_qk_heads}, v={n_v_heads}, hh={num_householder})"),
        };
        *counts.entry(label).or_insert(0) += 1;
    }
    counts
        .into_iter()
        .map(|(k, n)| format!("{n}x {k}"))
        .collect()
}

fn summarize_ffns(spec: &DecoderArchSpec) -> Vec<String> {
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for layer in &spec.layers {
        let label = match &layer.ffn {
            None => "None (mixer-only)".to_owned(),
            Some(FfnSpec::DenseSwiGlu { intermediate_size }) => {
                format!("Dense SwiGLU (inter={intermediate_size})")
            }
            Some(FfnSpec::DenseRelu2 {
                intermediate_size,
                tanh_clamp,
            }) => match tanh_clamp {
                Some(c) => format!("Dense Clamped-ReLU2 (inter={intermediate_size}, clamp={c})"),
                None => format!("Dense ReLU2 (inter={intermediate_size})"),
            },
            Some(FfnSpec::Moe {
                num_experts,
                top_k,
                expert_intermediate_size,
                shared_experts,
                shared_intermediate_size,
                latent_dim,
                activation,
                ..
            }) => {
                let lat = latent_dim.map_or_else(String::new, |d| format!(", latent={d}"));
                let shared = if *shared_experts > 0 {
                    format!(", shared={shared_experts}x{shared_intermediate_size}")
                } else {
                    String::new()
                };
                format!(
                    "MoE ({num_experts}E top-{top_k}, inter={expert_intermediate_size}{shared}{lat}, act={activation:?})"
                )
            }
        };
        *counts.entry(label).or_insert(0) += 1;
    }
    counts
        .into_iter()
        .map(|(k, n)| format!("{n}x {k}"))
        .collect()
}

fn summarize_residual(residual: ResidualSpec) -> String {
    match residual {
        ResidualSpec::Standard => "Standard (1 stream)".to_owned(),
        ResidualSpec::Wide { streams } => format!("Wide ({streams} streams)"),
        ResidualSpec::Mhc {
            streams,
            sinkhorn_iters,
        } => format!("mHC ({streams} streams, sinkhorn={sinkhorn_iters})"),
        ResidualSpec::Ihc {
            streams, magnitude, ..
        } => format!("iHC ({streams} streams, mag={magnitude})"),
        ResidualSpec::HyperConnections { streams } => {
            format!("HyperConnections ({streams} streams)")
        }
    }
}

fn summarize_speculator(dir: &Path, spec: &DecoderArchSpec) -> String {
    let mut parts = Vec::new();
    match &spec.speculator {
        SpeculatorSpec::None => {}
        SpeculatorSpec::DFlash2 {
            block_size,
            num_layers,
            target_layer_ids,
        } => parts.push(format!(
            "DFlash-2 (block={block_size}, layers={num_layers}, taps={target_layer_ids:?})"
        )),
        SpeculatorSpec::Mtp {
            num_layers,
            depth,
            is_moe,
        } => parts.push(format!(
            "MTP (layers={num_layers}, depth={depth}, moe={is_moe})"
        )),
        SpeculatorSpec::DSpark {
            block_size,
            num_layers,
            markov_rank,
            ..
        } => parts.push(format!(
            "DSpark (block={block_size}, layers={num_layers}, markov_rank={markov_rank})"
        )),
        SpeculatorSpec::DFly2 {
            block_size,
            num_layers,
            index_topk,
            ..
        } => parts.push(format!(
            "DFly2 (block={block_size}, layers={num_layers}, index_topk={index_topk})"
        )),
    }
    if Dfly2Spec::is_dfly2_dir(dir) {
        if let Ok(df) = Dfly2Spec::load(dir) {
            parts.push(format!(
                "Bundled DFly2.1 (block={}, layers={}, lc_rank={})",
                df.block_size, df.num_layers, df.logit_correction_rank
            ));
        } else {
            parts.push("Bundled DFly2.1".to_owned());
        }
    } else if let Some(sib) = crate::discover_sibling_dflash_dir(dir) {
        parts.push(format!("Sibling drafter ({})", sib.display()));
    }
    if parts.is_empty() {
        "None".to_owned()
    } else {
        parts.join(" + ")
    }
}

/// Checks whether a routed-expert tensor key follows a recognized Siphon weight naming scheme.
fn is_recognized_expert_key(name: &str) -> bool {
    const KNOWN_SUBSTRINGS: &[&str] = &[
        "gate_proj",
        "up_proj",
        "down_proj",
        "gate_up_proj",
        "w1",
        "w2",
        "w3",
        "fc1",
        "fc2",
        "weight_packed",
        "weight_scale",
        "weight_scale_inv",
        "weight_zero_point",
        "qweight",
        "qzeros",
        "scales",
        "g_idx",
        "input_scale",
        "router",
        "gate.weight",
        "gate.e_score_correction_bias",
        "e_score_correction_bias",
        "expert_bias",
        "latent",
        "absvq",
        "t16",
        "codebook",
        "indices",
    ];
    let lower = name.to_ascii_lowercase();
    KNOWN_SUBSTRINGS.iter().any(|pat| lower.contains(pat))
}

#[expect(
    clippy::too_many_lines,
    reason = "backend-specific preflight rules for dtypes, quantization formats, and expert keys"
)]
fn run_preflight_checks(
    spec: Option<&DecoderArchSpec>,
    shard_index: &ShardIndex,
    backend: graph::BackendProfile,
    dtype_bytes: &BTreeMap<String, (usize, u64)>,
) -> Vec<PreflightNote> {
    let mut notes = Vec::new();
    let is_metal = matches!(backend, graph::BackendProfile::Metal);
    let is_generic = spec.is_some_and(DecoderArchSpec::is_generic_decoder_supported);

    if let Some(sp) = spec {
        if sp.is_generic_decoder_supported() {
            notes.push(PreflightNote {
                severity: "OK".to_owned(),
                message: format!(
                    "Architecture `{}` is supported by GenericDecoderEngine on {backend}.",
                    sp.arch_name
                ),
            });
        } else {
            notes.push(PreflightNote {
                severity: "WARN".to_owned(),
                message: format!(
                    "Architecture `{}` is outside GenericDecoderEngine; relies on a dedicated runtime engine (if available).",
                    sp.arch_name
                ),
            });
        }
    } else {
        notes.push(PreflightNote {
            severity: "WARN".to_owned(),
            message: "Could not lower config.json into DecoderArchSpec; check model_type support."
                .to_owned(),
        });
    }

    // Track per-family dtypes and check expert key naming in one header-only pass.
    let mut i8_dense_examples = Vec::new();
    let mut fp8_tensors = 0usize;
    let mut i32_packed_tensors = 0usize;
    let mut u8_packed_tensors = 0usize;
    let mut unrecognized_expert_keys = Vec::new();

    for (name, entry) in shard_index.tensors() {
        let fam = classify_weight_family(name);
        let dtype_s = format!("{:?}", entry.dtype);
        if dtype_s == "I8"
            && matches!(
                fam,
                WeightFamily::AttentionMla
                    | WeightFamily::SharedDenseFfn
                    | WeightFamily::EmbedLmHead
            )
            && i8_dense_examples.len() < 3
        {
            i8_dense_examples.push(name.to_owned());
        }
        if dtype_s.starts_with("F8_") {
            fp8_tensors += 1;
        }
        if dtype_s == "I32" {
            i32_packed_tensors += 1;
        }
        if dtype_s == "U8" && !name.contains("scale") {
            u8_packed_tensors += 1;
        }
        if fam == WeightFamily::RoutedMoe
            && !is_recognized_expert_key(name)
            && unrecognized_expert_keys.len() < 3
        {
            unrecognized_expert_keys.push(name.to_owned());
        }
    }

    if is_metal && is_generic && !i8_dense_examples.is_empty() {
        notes.push(PreflightNote {
            severity: "UNSUPPORTED".to_owned(),
            message: format!(
                "Metal GenericDecoderEngine does not execute raw I8 dense weights natively (found e.g. {}); repack to BF16, NVFP4, or INT4-group.",
                i8_dense_examples.join(", ")
            ),
        });
    } else if dtype_bytes.contains_key("I8") && !is_metal {
        notes.push(PreflightNote {
            severity: "INFO".to_owned(),
            message: format!(
                "Contains {} I8 tensors; verify backend supports INT8 dequant/GEMM for this model.",
                dtype_bytes["I8"].0
            ),
        });
    }

    if is_metal && fp8_tensors > 0 {
        notes.push(PreflightNote {
            severity: "WARN".to_owned(),
            message: format!(
                "Contains {fp8_tensors} FP8 tensors on Metal; ensure checkpoint uses BF16/NVFP4/INT4 or runtime FP8->BF16 load conversion (higher unified RAM footprint)."
            ),
        });
    }

    if i32_packed_tensors > 0 {
        let has_scales = shard_index.tensors().any(|(n, _)| {
            n.contains("weight_scale") || n.contains(".scales") || n.contains("qzeros")
        });
        if !has_scales {
            notes.push(PreflightNote {
                severity: "WARN".to_owned(),
                message: format!(
                    "Found {i32_packed_tensors} I32 tensors without companion `weight_scale`/`scales` tensors; verify packed INT4 metadata."
                ),
            });
        }
    }

    if u8_packed_tensors > 0
        && !shard_index
            .tensors()
            .any(|(n, _)| n.contains("scale") || n.contains("absvq") || n.contains("codebook"))
    {
        notes.push(PreflightNote {
            severity: "INFO".to_owned(),
            message: format!(
                "Found {u8_packed_tensors} U8 data tensors without `scale`/`absvq` companion keys; verify quantization layout."
            ),
        });
    }

    if !unrecognized_expert_keys.is_empty() {
        notes.push(PreflightNote {
            severity: "UNSUPPORTED".to_owned(),
            message: format!(
                "Unrecognized routed MoE expert weight key(s) on {backend}: {} — check WeightNameScheme aliases before loading.",
                unrecognized_expert_keys.join(", ")
            ),
        });
    }

    if notes
        .iter()
        .all(|n| n.severity == "OK" || n.severity == "INFO")
    {
        notes.push(PreflightNote {
            severity: "OK".to_owned(),
            message: format!(
                "Preflight passed with zero incompatible dtypes or keys for {backend}."
            ),
        });
    }

    notes
}

fn to_bucket_stats(map: BTreeMap<String, (usize, u64)>, total_bytes: u64) -> Vec<BucketStat> {
    let denom = total_bytes.max(1) as f64;
    let mut rows: Vec<BucketStat> = map
        .into_iter()
        .map(|(label, (tensors, bytes))| BucketStat {
            label,
            tensors,
            bytes,
            gib: bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            pct: 100.0 * bytes as f64 / denom,
        })
        .collect();
    rows.sort_by_key(|a| std::cmp::Reverse(a.bytes));
    rows
}

fn inspect_graph(dir: &Path, opts: GraphInspectOptions) -> Result<()> {
    let config = laminar_core::ModelConfig::load(dir)?;
    let mut build_opts = graph::GraphBuildOptions::for_model(&config);
    build_opts.kv_cache_len = opts.kv_len;

    let raw_graph = graph::build_model_graph(&config, &build_opts)?;
    let mut caps = opts.backend.caps();
    if opts.offload_experts > 0 {
        caps = caps.with_offload_experts(opts.offload_experts);
    }
    let report = graph::optimize_graph(&raw_graph, &caps);
    let plan = graph::plan_memory(
        &report.graph,
        opts.batch,
        opts.seq_len,
        graph::DEFAULT_BUFFER_ALIGN,
    )?;

    if opts.json {
        println!("{}", report.graph.to_json_pretty()?);
        return Ok(());
    }

    println!("{}", config.summary_line());
    println!(
        "backend {} | nodes {} -> {} (-{} fused rewrites, {} offloaded MoE layers, pdl={})",
        caps.profile,
        report.original_nodes,
        report.optimized_nodes,
        report.fused_count,
        report.offloaded_moe_layers,
        caps.pdl_overlap
    );
    print!("{}", report.graph.format_summary());
    print!("{}", plan.format_summary());
    Ok(())
}

/// Replaces decimal path components like `.12.` with `.*.` so repeated layers group together.
fn pattern(name: &str) -> String {
    name.split('.')
        .map(|part| {
            if !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit()) {
                "*"
            } else {
                part
            }
        })
        .collect::<Vec<_>>()
        .join(".")
}

/// Executes `siphon inspect`.
#[expect(
    clippy::too_many_lines,
    reason = "renders compact preflight report, dtype/family breakdowns, and optional tensor listings"
)]
pub(crate) fn run(mut matches: ArgMatches) -> Result<()> {
    let dir = matches
        .remove_one::<PathBuf>("model_dir")
        .expect("a model directory or URL is required");
    let backend = matches
        .remove_one::<graph::BackendProfile>("backend")
        .unwrap_or_else(default_backend_profile);
    let as_json = matches.get_flag("json");

    if matches.get_flag("graph") {
        let opts = GraphInspectOptions {
            backend,
            batch: matches.remove_one::<usize>("batch").unwrap_or(1),
            seq_len: matches.remove_one::<usize>("seq_len").unwrap_or(1),
            kv_len: matches.remove_one::<usize>("kv_len").unwrap_or(4096),
            offload_experts: matches.remove_one::<usize>("offload_experts").unwrap_or(0),
            json: as_json,
        };
        return inspect_graph(&dir, opts);
    }

    let list_all = matches.get_flag("all");
    let list_patterns = matches.get_flag("patterns");
    let t0 = Instant::now();

    let spec = DecoderArchSpec::from_hf_config_json(&dir).ok();
    let model_cfg = ModelConfig::load(&dir).ok();
    if spec.is_none() && model_cfg.is_none() {
        // Trigger the descriptive config error.
        let _ = ModelConfig::load(&dir)
            .with_context(|| format!("loading config from {}", dir.display()))?;
    }

    let shard_index = ShardIndex::open(&dir)
        .with_context(|| format!("indexing shards from {}", dir.display()))?;

    let mut total_bytes: u64 = 0;
    let mut total_tensors: usize = 0;
    let mut dtype_map: BTreeMap<String, (usize, u64)> = BTreeMap::new();
    let mut family_map: BTreeMap<String, (usize, u64)> = BTreeMap::new();
    let mut groups: BTreeMap<(String, String), (usize, usize, Vec<usize>)> = BTreeMap::new();

    for (name, entry) in shard_index.tensors() {
        let b = entry.byte_len() as u64;
        total_bytes = total_bytes.saturating_add(b);
        total_tensors += 1;

        let dt = format!("{:?}", entry.dtype);
        let de = dtype_map.entry(dt.clone()).or_insert((0, 0));
        de.0 += 1;
        de.1 = de.1.saturating_add(b);

        let fam = classify_weight_family(name).label().to_owned();
        let fe = family_map.entry(fam).or_insert((0, 0));
        fe.0 += 1;
        fe.1 = fe.1.saturating_add(b);

        if list_patterns {
            let key = (pattern(name), dt);
            let group = groups.entry(key).or_insert((0, 0, entry.shape.clone()));
            group.0 += 1;
            group.1 += entry.byte_len();
        }
    }

    let preflight = run_preflight_checks(spec.as_ref(), &shard_index, backend, &dtype_map);
    let by_dtype = to_bucket_stats(dtype_map, total_bytes);
    let by_family = to_bucket_stats(family_map, total_bytes);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let (
        arch_name,
        summary_line,
        generic_ok,
        layers,
        hidden,
        vocab,
        max_pos,
        residual,
        mixers,
        ffns,
        engram,
        speculator,
    ) = if let Some(ref sp) = spec {
        let engram = sp.embed.engram.as_ref().map(|e| {
            format!(
                "layers={:?}, max_ngram={}, n_heads={}, head_dim={}, vocab={}",
                e.layer_ids, e.max_ngram_size, e.n_heads, e.head_dim, e.vocab_size
            )
        });
        (
            sp.arch_name.clone(),
            sp.summary_line(),
            sp.is_generic_decoder_supported(),
            sp.layers.len(),
            sp.hidden,
            sp.vocab,
            sp.max_position_embeddings,
            summarize_residual(sp.residual),
            summarize_mixers(sp),
            summarize_ffns(sp),
            engram,
            summarize_speculator(&dir, sp),
        )
    } else {
        let cfg = model_cfg.as_ref().expect("either spec or model_cfg loaded");
        (
            format!("{:?}", cfg.arch()),
            cfg.summary_line(),
            false,
            0,
            0,
            0,
            0,
            "unknown".to_owned(),
            Vec::new(),
            Vec::new(),
            None,
            "None".to_owned(),
        )
    };

    let report = InspectReport {
        source: dir.display().to_string(),
        elapsed_ms,
        backend: backend.to_string(),
        arch_name,
        summary_line,
        generic_decoder_supported: generic_ok,
        layers,
        hidden,
        vocab,
        max_position_embeddings: max_pos,
        residual,
        mixers,
        ffns,
        engram,
        speculator,
        total_tensors,
        total_bytes,
        total_gib: total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        by_dtype,
        by_family,
        preflight,
    };

    if as_json {
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }

    println!(
        "Checkpoint: {} (indexed in {:.1} ms)",
        report.source, report.elapsed_ms
    );
    println!("Summary:    {}", report.summary_line);
    if report.layers > 0 {
        println!(
            "Arch:       {} | layers={} | hidden={} | vocab={} | max_pos={} | residual={}",
            report.arch_name,
            report.layers,
            report.hidden,
            report.vocab,
            report.max_position_embeddings,
            report.residual,
        );
        if !report.mixers.is_empty() {
            println!("Mixers:     {}", report.mixers.join(", "));
        }
        if !report.ffns.is_empty() {
            println!("FFN / MoE:  {}", report.ffns.join(", "));
        }
        if let Some(ref eng) = report.engram {
            println!("Engram:     {eng}");
        }
        println!("Speculator: {}", report.speculator);
    }
    println!(
        "Total:      {} tensors | {:.2} GiB",
        report.total_tensors, report.total_gib
    );

    println!("\nBy Safetensors Dtype:");
    println!(
        "  {:<12} {:>8} {:>10} {:>7}",
        "dtype", "tensors", "GiB", "%"
    );
    for row in &report.by_dtype {
        println!(
            "  {:<12} {:>8} {:>10.2} {:>6.1}%",
            row.label, row.tensors, row.gib, row.pct
        );
    }

    println!("\nBy Weight Family:");
    println!(
        "  {:<24} {:>8} {:>10} {:>7}",
        "family", "tensors", "GiB", "%"
    );
    for row in &report.by_family {
        println!(
            "  {:<24} {:>8} {:>10.2} {:>6.1}%",
            row.label, row.tensors, row.gib, row.pct
        );
    }

    println!("\nPreflight ({}):", report.backend);
    for note in &report.preflight {
        println!("  [{}] {}", note.severity, note.message);
    }

    if list_patterns {
        println!(
            "\n{:<72} {:<9} {:>6} {:>10}  shape",
            "pattern", "dtype", "count", "MiB"
        );
        for ((pat, dtype), (count, bytes, shape)) in groups {
            let mib = bytes as f64 / (1024.0 * 1024.0);
            println!("{pat:<72} {dtype:<9} {count:>6} {mib:>10.1}  {shape:?}");
        }
    }

    if list_all {
        println!();
        for (name, entry) in shard_index.tensors() {
            println!(
                "{name:<72} {:<9} {:?}",
                format!("{:?}", entry.dtype),
                entry.shape
            );
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_weight_families_accurately() {
        assert_eq!(
            classify_weight_family("model.embed_tokens.weight"),
            WeightFamily::EmbedLmHead
        );
        assert_eq!(
            classify_weight_family("lm_head.weight"),
            WeightFamily::EmbedLmHead
        );
        assert_eq!(
            classify_weight_family("model.layers.0.self_attn.kv_a_proj_with_mqa.weight"),
            WeightFamily::AttentionMla
        );
        assert_eq!(
            classify_weight_family("model.layers.4.mlp.experts.12.down_proj.weight_packed"),
            WeightFamily::RoutedMoe
        );
        assert_eq!(
            classify_weight_family("model.layers.4.mlp.shared_experts.up_proj.weight"),
            WeightFamily::SharedDenseFfn
        );
        assert_eq!(
            classify_weight_family("model.layers.1.engram.hash_embeddings.weight"),
            WeightFamily::Engram
        );
        assert_eq!(
            classify_weight_family("mtp.0.self_attn.q_proj.weight"),
            WeightFamily::Drafter
        );
    }

    #[test]
    fn flags_unrecognized_expert_keys() {
        assert!(is_recognized_expert_key(
            "model.layers.2.mlp.experts.0.gate_proj.weight_packed"
        ));
        assert!(!is_recognized_expert_key(
            "model.layers.2.mlp.experts.0.mystery_blob.weight"
        ));
    }
}
