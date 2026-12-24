//! `siphon plan`: how Siphon will use GPU memory, worked out from the model config and the
//! safetensors headers before anything is loaded.
//!
mod app;
mod device;
pub(crate) mod placement;
mod ui;

use std::{
    borrow::Cow,
    fmt::Write as _,
    io::{self, IsTerminal as _, Write as _},
    path::{Path, PathBuf},
};

use anyhow::{Context as _, ensure};
use clap::{
    ArgMatches, Command, CommandFactory, FromArgMatches, Parser, ValueHint,
    builder::RangedU64ValueParser,
};
use ratatui::{
    backend::IntoCrossterm as _,
    buffer::Buffer,
    crossterm::{
        event::{self, Event, KeyCode, KeyEventKind, KeyModifiers},
        queue,
        style::{Attribute, Print, SetAttribute, SetBackgroundColor, SetForegroundColor},
        terminal,
    },
    layout::Rect,
    style::Modifier,
};

use siphon::{
    Checkpoint, KvFormat, ModelConfig, Qwen4Config, TransformerConfig, VisionFormat, WeightFormat,
    memory::{self, VisionInputs},
    models::qwen4::{
        MAX_QWEN4_STREAMS, Qwen4CapacityPlan, Qwen4PlanInputs, Qwen4PooledPlan,
        available_host_ram_bytes,
    },
};

use crate::plan::{
    app::{App, Settings},
    device::Device,
};

/// Columns of a printed frame.
const PRINT_WIDTH: u16 = ui::SIDE_BY_SIDE_WIDTH;

/// Preview GPU memory use from the model configuration and checkpoint headers.
///
/// Prints one plan by default. Use --interactive to explore and export a server command.
#[derive(Parser)]
#[command(name = "plan", args_override_self = true)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent CLI flag switches for siphon plan"
)]
struct Args {
    /// Directory containing the model configuration and weights.
    #[arg(value_name = "MODEL_DIR", value_hint = ValueHint::DirPath)]
    model: PathBuf,
    /// Plan for an external DFlash drafter alongside the bundled draft.
    #[arg(long, value_name = "DIR", value_hint = ValueHint::DirPath)]
    drafter: Option<PathBuf>,
    /// Set the dense weight format (fp8, bf16, or Qwen 4 nvfp4 / nvfp4-all).
    #[arg(long, value_name = "FORMAT", default_value = "fp8",
          value_parser = ["fp8", "bf16", "nvfp4", "nvfp4-all"])]
    weights: String,
    /// Set the KV cache format (fp8, fp8-host, nvfp4-host, bf16, nvfp4, nvfp4-all, nvfp4-g32, nvfp4-g32-all, mixed).
    #[arg(long, value_name = "FORMAT", default_value = "fp8",
          value_parser = ["fp8", "fp8-host", "nvfp4-host", "bf16", "nvfp4", "nvfp4-all", "nvfp4-g32", "nvfp4-g32-all", "mixed"])]
    kv: String,
    /// Set the Qwen 4 GDN recurrent state precision (fp16, bf16, fp8, or f32).
    #[arg(long, value_name = "FORMAT", default_value = "fp16",
          value_parser = ["fp16", "bf16", "fp8", "f32"])]
    gdn_state: String,
    /// Set the Qwen 4 QSA compressed indexer key format (bf16 or fp8).
    #[arg(long, value_name = "FORMAT", default_value = "bf16",
          value_parser = ["bf16", "fp8"])]
    indexer: String,
    /// Exclude bundled MTP draft state when planning Qwen 4 capacity.
    #[arg(long)]
    no_mtp: bool,
    /// Cap GPU memory use, including the CUDA context.
    #[arg(long, value_name = "GIB", value_parser = gib_bytes::<false>, allow_negative_numbers = true)]
    memory: Option<usize>,
    /// Leave this much GPU memory free. Defaults to 0.25 GiB.
    #[arg(long, value_name = "GIB", value_parser = gib_bytes::<true>, allow_negative_numbers = true)]
    margin: Option<usize>,
    /// Set the number of rows in each prefill chunk.
    #[arg(long, value_name = "ROWS", default_value_t = memory::DEFAULT_PREFILL_CHUNK,
          value_parser = RangedU64ValueParser::<usize>::new().range(1..=memory::MAX_PREFILL_CHUNK as u64))]
    prefill_chunk: usize,
    /// Set the attention output projection format under FP8 weights (bf16, fp8, mxfp8).
    #[arg(long, value_name = "FORMAT", default_value_t)]
    output_projection: siphon::OutputProjection,
    /// Set the LM head format (bf16, fp8, nvfp4). Defaults to the weight format.
    #[arg(long, value_name = "FORMAT")]
    lm_head: Option<siphon::LmHeadFormat>,
    /// Set the dense prefill format under FP8 weights.
    #[arg(long, value_name = "FORMAT", default_value = "bf16", value_parser = ["bf16", "fp8"])]
    prefill_dense: String,
    /// Set NVFP4 expert block scale format (8bit or 4bit).
    #[arg(long, value_name = "FORMAT", default_value_t)]
    nvfp4_scales: siphon::Nvfp4ScaleFormat,
    /// Set MXFP8 expert layer storage format (mxfp8 or nvfp4).
    #[arg(long, value_name = "FORMAT", default_value_t)]
    mxfp8_experts: siphon::Mxfp8ExpertFormat,
    /// Offload this many decoder layers' MoE expert weights to device-mapped host RAM.
    #[arg(long, value_name = "LAYERS", default_value_t = 0)]
    offload_experts: usize,
    /// Set the draft weight format.
    #[arg(long, value_name = "FORMAT", default_value = "auto",
          value_parser = ["auto", "bf16", "fp8", "nvfp4", "nvfp4-backbone"])]
    draft_weights: String,
    /// Override GPU memory free after CUDA context creation.
    ///
    /// Without this value, the planner probes with nvidia-smi or assumes an idle 32 GB RTX 5090.
    #[arg(long, value_name = "GIB", value_parser = gib_bytes::<false>, allow_negative_numbers = true)]
    free: Option<usize>,
    /// Plan for a preset datacenter/workstation GPU profile instead of probing local hardware
    /// (`a100-80gb`, `h100-sxm`, `h200-sxm`, `b200-sxm`, `rtx-pro-6000`, optionally `Nx<profile>`).
    #[arg(long, value_name = "PROFILE")]
    gpu: Option<String>,
    /// Start at this many KV cache positions. Defaults to the most that fit.
    #[arg(long, value_name = "POSITIONS")]
    context: Option<usize>,
    /// Plan for this many concurrent streams sharing the KV cache pool.
    #[arg(long, value_name = "COUNT", default_value_t = 1,
          value_parser = RangedU64ValueParser::<usize>::new().range(1..=MAX_QWEN4_STREAMS as u64))]
    streams: usize,
    /// Include the vision tower and its buffers.
    #[arg(long)]
    vision: bool,
    /// Set the largest image size to plan for with --vision.
    #[arg(long, value_name = "PIXELS", default_value_t = siphon::vision::DEFAULT_MAX_PIXELS,
          value_parser = RangedU64ValueParser::<usize>::new().range(siphon::vision::MIN_IMAGE_PIXELS as u64..))]
    max_image_pixels: usize,
    /// Open the planner and print a server command for the selection on exit.
    #[arg(long, short)]
    interactive: bool,
    /// Opt-in Tier-2 host CPU RAM budget for hybrid GPU+CPU placement (`0` = off [default], `64G`, `64GiB`, or `auto`).
    #[arg(long, value_name = "SIZE", default_value = "0")]
    cpu_ram: String,
    /// Additional heterogeneous remote peer specs for multi-host cluster planning
    /// (e.g. `host=spark-b,vram=115G,bw=273,tier=unified,disk=234G` or `spark-b:115G:273:unified:234G`).
    #[arg(long = "peer-specs", value_name = "SPEC")]
    peer_specs: Vec<String>,
    /// Plan with an external DFly-2 speculative drafter attached (DeepSeek-V4.1).
    #[arg(long)]
    dfly2: bool,
    /// Cluster placement objective (`latency`, `throughput`, or `balanced`).
    #[arg(
        long,
        value_name = "OBJ",
        default_value = "latency",
        value_parser = ["latency", "throughput", "balanced"]
    )]
    objective: String,
    /// Always print the Laminar automatic cluster placement & pipeline-split plan.
    #[arg(long)]
    cluster: bool,
}

impl Args {
    fn resolve_device(&self) -> anyhow::Result<Device> {
        if let Some(raw_gpu) = self.gpu.as_deref() {
            let (_, profile) = device::parse_gpu_profile_spec(raw_gpu)?;
            Device::from_profile(profile, self.free)
        } else {
            Device::detect(self.free)
        }
    }

    fn load_plan(&self) -> anyhow::Result<App> {
        let device = self.resolve_device()?;
        let vision = if self.vision {
            let config = siphon::vision::VisionConfig::load(&self.model)?;
            Some(VisionInputs {
                format: VisionFormat::Bf16,
                max_image_tokens: memory::max_image_tokens(
                    config.token_size(),
                    self.max_image_pixels,
                ),
                patches_per_token: config.merge_size * config.merge_size,
            })
        } else {
            None
        };
        let weights: WeightFormat = self.weights.parse().map_err(|_| {
            anyhow::anyhow!(
                "--weights {} is only supported for Qwen 4 checkpoints",
                self.weights
            )
        })?;
        let kv: KvFormat = self.kv.parse().map_err(|_| {
            anyhow::anyhow!("--kv {} is only supported for Qwen 4 checkpoints", self.kv)
        })?;
        App::new(
            &self.model,
            self.drafter.as_deref(),
            device,
            &Settings {
                weights,
                kv,
                limit: self.memory,
                margin: self.margin.unwrap_or(memory::DEFAULT_MARGIN),
                prefill_chunk: self.prefill_chunk,
                context: self.context,
                streams: self.streams,
                vision,
                output: self.output_projection,
                lm_head: self.lm_head,
                prefill_dense_fp8: self.prefill_dense == "fp8",
                nvfp4_scales: self.nvfp4_scales,
                mxfp8_experts: self.mxfp8_experts,
                offload_experts: self.offload_experts,
                draft_weights: self.draft_weights.clone(),
            },
        )
    }
}

/// Parses a GiB argument into bytes. Only the margin can be zero.
fn gib_bytes<const ALLOW_ZERO: bool>(value: &str) -> anyhow::Result<usize> {
    let bytes = memory::parse_gib(value)?;
    ensure!(ALLOW_ZERO || bytes > 0, "expected at least one byte");
    Ok(bytes)
}

/// Defines the GPU memory planner subcommand.
#[must_use]
pub fn command() -> Command {
    Args::command()
}

/// Displays the memory plan for arguments parsed by [`command`].
///
/// # Errors
///
/// Returns an error if loading the checkpoint, planning its memory, or displaying the plan fails.
pub fn run(mut matches: ArgMatches) -> anyhow::Result<()> {
    let args = Args::from_arg_matches_mut(&mut matches)?;
    let force_cluster = args.cluster || !args.peer_specs.is_empty() || args.cpu_ram != "0";
    if force_cluster {
        let spec = siphon::DecoderArchSpec::from_hf_config_json(&args.model)?;
        let cpu_ram_bytes = placement::parse_cpu_ram_arg(&args.cpu_ram)?;
        let mut hosts = if let Some(raw_gpu) = args.gpu.as_deref() {
            let (count, profile) = device::parse_gpu_profile_spec(raw_gpu)?;
            placement::build_profile_host_hardware(profile, count, cpu_ram_bytes)
        } else {
            placement::build_local_host_hardware(cpu_ram_bytes)
        };
        hosts.extend(placement::parse_peer_hardware_specs(&args.peer_specs)?);
        let objective = placement::parse_placement_objective(&args.objective)?;
        let ctx = args.context.unwrap_or(32_768);
        let plan = placement::plan_for_arch_spec(&spec, &hosts, ctx, args.dfly2, objective)?;
        let mut out = io::stdout().lock();
        writeln!(
            out,
            "model: {} | layers={} | hidden={} | vocab={} | target_ctx={ctx}",
            spec.arch_name,
            spec.layers.len(),
            spec.hidden,
            spec.vocab
        )?;
        write!(out, "{}", placement::format_cluster_placement_plan(&plan))?;
        return Ok(());
    }
    let model_config = ModelConfig::load(&args.model)?;
    if !model_config.capabilities().plan {
        ensure!(
            !args.interactive,
            "--interactive planning is only supported for inkling2 checkpoints; omit --interactive for a {} summary",
            model_config.arch()
        );
        return print_arch_summary(&args, &model_config);
    }
    ensure!(
        !args.interactive || (io::stdin().is_terminal() && io::stdout().is_terminal()),
        "--interactive requires a terminal for both input and output"
    );
    let mut app = args.load_plan()?;
    if !args.interactive {
        return print_frame(&app);
    }
    let mut terminal = ratatui::try_init()?;
    let result = (|| -> anyhow::Result<bool> {
        loop {
            terminal.draw(|frame| {
                ui::draw(
                    &app,
                    frame.area(),
                    frame.buffer_mut(),
                    ui::Mode::Interactive,
                );
            })?;
            if let Event::Key(key) = event::read()?
                && key.kind == KeyEventKind::Press
            {
                if key.code == KeyCode::Char('c') && key.modifiers.contains(KeyModifiers::CONTROL) {
                    return Ok(false);
                }
                if !app.key(key.code) {
                    return Ok(true);
                }
            }
        }
    })();
    let restored = ratatui::try_restore();
    let export = result?;
    restored?;
    if export {
        writeln!(io::stdout().lock(), "{}", serve_command(&args, &app)?)?;
    }
    Ok(())
}

fn print_arch_summary(args: &Args, model_config: &ModelConfig) -> anyhow::Result<()> {
    let device = args.resolve_device()?;
    let checkpoint = Checkpoint::open(&args.model)?;
    let total_bytes: usize = checkpoint.tensors().map(|(_, t)| t.byte_len()).sum();
    let host_bytes: usize = checkpoint
        .tensors()
        .filter(|(name, _)| {
            name.contains("embed_tokens")
                || name.contains("ngram_embedding")
                || name.contains("visual.")
        })
        .map(|(_, t)| t.byte_len())
        .sum();
    let gpu_ckpt_bytes = total_bytes.saturating_sub(host_bytes);
    let margin = args.margin.unwrap_or(memory::DEFAULT_MARGIN);
    let budget = args
        .memory
        .map_or(device.free, |limit| limit.saturating_sub(device.context))
        .saturating_sub(margin);

    let mut out = io::stdout().lock();
    writeln!(out, "{}", model_config.summary_line())?;
    writeln!(
        out,
        "device: {} | usable VRAM budget: {} GiB (total {} GiB)",
        device.name,
        memory::gib(budget),
        memory::gib(device.total),
    )?;
    writeln!(
        out,
        "checkpoint: {} GiB total ({} GiB GPU-resident, {} GiB host-mapped/vision)",
        memory::gib(total_bytes),
        memory::gib(gpu_ckpt_bytes),
        memory::gib(host_bytes),
    )?;

    match model_config {
        ModelConfig::Qwen4Moe(cfg) => {
            let planned_gpu_bytes = estimate_qwen4_gpu_weight_bytes(&checkpoint, cfg, args);
            write_qwen4_plan_summary(&mut out, args, cfg, planned_gpu_bytes, budget)?;
        }
        ModelConfig::Transformer(_, cfg) => {
            write_transformer_plan_summary(&mut out, args, cfg, gpu_ckpt_bytes, budget)?;
        }
        ModelConfig::Inkling2(_)
        | ModelConfig::Mistral5(_)
        | ModelConfig::MuseGlimmer(_)
        | ModelConfig::NemotronH(_)
        | ModelConfig::Other(_) => {}
    }

    if let Ok(spec) = siphon::DecoderArchSpec::from_hf_config_json(&args.model) {
        let cpu_ram_bytes = placement::parse_cpu_ram_arg(&args.cpu_ram)?;
        let mut hosts = placement::build_local_host_hardware(cpu_ram_bytes);
        hosts.extend(placement::parse_peer_hardware_specs(&args.peer_specs)?);
        let objective = placement::parse_placement_objective(&args.objective)?;
        let ctx = args.context.unwrap_or(32_768);
        if let Ok(plan) = placement::plan_for_arch_spec(&spec, &hosts, ctx, args.dfly2, objective) {
            write!(out, "{}", placement::format_cluster_placement_plan(&plan))?;
        }
    }
    Ok(())
}

fn estimate_qwen4_gpu_weight_bytes(
    checkpoint: &Checkpoint,
    cfg: &Qwen4Config,
    args: &Args,
) -> usize {
    let use_nvfp4 = matches!(args.weights.as_str(), "nvfp4" | "nvfp4-all");
    let use_nvfp4_all = args.weights == "nvfp4-all";
    let use_fp8 = args.weights == "fp8";
    let lm_head = args.lm_head.unwrap_or(if use_nvfp4 {
        siphon::LmHeadFormat::Nvfp4
    } else if use_fp8 {
        siphon::LmHeadFormat::Fp8
    } else {
        siphon::LmHeadFormat::Bf16
    });
    let offload_count = args.offload_experts.min(cfg.num_hidden_layers);
    let first_offload_layer = cfg.num_hidden_layers - offload_count;
    let mut total = 0usize;
    for (name, tensor) in checkpoint.tensors() {
        if name.contains("embed_tokens")
            || name.contains("ngram_embedding")
            || name.contains("visual.")
        {
            continue;
        }
        if args.no_mtp && name.starts_with("mtp.") {
            continue;
        }
        if offload_count > 0
            && name.contains(".mlp.experts.")
            && let Some(rest) = name.strip_prefix("model.language_model.layers.")
            && let Some((layer_str, _)) = rest.split_once('.')
            && let Ok(layer_idx) = layer_str.parse::<usize>()
            && layer_idx >= first_offload_layer
            && !name.ends_with(".weight_scale_2")
            && !name.ends_with(".weight_scale_inv")
            && !name.ends_with(".scales")
        {
            continue;
        }
        // HINT8 (`I8-H256-B256F`) dense trunk / MTP scales are consumed during load-time BF16 dequant.
        if name.ends_with(".scales") && !name.contains(".mlp.experts.") {
            continue;
        }
        let raw = tensor.byte_len();
        let is_hint8_weight = tensor.dtype.bitsize() == 8
            && name.ends_with(".weight")
            && checkpoint
                .get(&format!("{}.scales", &name[..name.len() - 7]))
                .is_some();
        let is_hint8_dense = is_hint8_weight && !name.contains(".mlp.experts.");
        let is_bf16_like = tensor.dtype.bitsize() == 16 || is_hint8_dense;
        let bf16_bytes = if is_hint8_dense { raw * 2 } else { raw };
        let scaled =
            if name.starts_with("mtp.") && name.contains(".mlp.experts.") && is_hint8_weight {
                // HINT8 MTP experts stream-quantize to NVFP4 (~9/16 of I8 weight bytes) on load.
                raw.saturating_mul(9) / 16
            } else if name.starts_with("mtp.")
                && name.contains(".mlp.experts.")
                && name.ends_with(".scales")
            {
                0
            } else if is_bf16_like && name.ends_with("lm_head.weight") {
                match lm_head {
                    siphon::LmHeadFormat::Nvfp4 => bf16_bytes.saturating_mul(9) / 32,
                    siphon::LmHeadFormat::Fp8 => bf16_bytes / 2,
                    siphon::LmHeadFormat::Bf16 => bf16_bytes,
                }
            } else if is_bf16_like
                && tensor.shape.len() == 2
                && tensor.shape[0] >= 256
                && tensor.shape[1] >= 256
                && !name.ends_with(".mlp.gate.weight")
                && !name.contains("shared_expert_gate")
                && !name.contains("block_inject")
                && !name.contains("in_proj_a")
                && !name.contains("in_proj_b")
            {
                let is_hc_or_mtp = name.contains("input_mix_") || name.starts_with("mtp.");
                if use_nvfp4_all || (use_nvfp4 && !is_hc_or_mtp) {
                    bf16_bytes.saturating_mul(9) / 32
                } else if use_fp8 || use_nvfp4 {
                    bf16_bytes / 2
                } else {
                    bf16_bytes
                }
            } else {
                raw
            };
        total = total.saturating_add(scaled);
    }
    total
}

#[expect(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "per-position KV byte count fits well within f64 mantissa and formats pooled vs single-stream Qwen4 plans"
)]
fn write_qwen4_plan_summary(
    out: &mut impl io::Write,
    args: &Args,
    cfg: &Qwen4Config,
    gpu_ckpt_bytes: usize,
    budget: usize,
) -> io::Result<()> {
    let is_fp8_host = args.kv == "fp8-host";
    let is_nvfp4_host = args.kv == "nvfp4-host";
    let is_host_kv = is_fp8_host || is_nvfp4_host;
    let is_fp8_idx = args.indexer == "fp8";
    let idx_vram_per_layer = if is_fp8_idx {
        // 8-group packed FP8 superblocks: 128 E4M3 + 4 B F32 scale per 4-token group (`33 B/pos/layer`).
        (cfg.indexer_head_dim + 4) / cfg.indexer_compress_ratio
    } else {
        // BF16 compressed indexer keys (`64 B/pos/layer`).
        (cfg.indexer_head_dim * 2) / cfg.indexer_compress_ratio
    };
    let kv_elem_bytes = usize::from(args.kv == "bf16") + 1;
    let kv_vram_per_layer = if is_host_kv {
        idx_vram_per_layer
    } else {
        let base = Qwen4CapacityPlan::approx_kv_bytes_per_pos_per_layer(cfg, kv_elem_bytes);
        if is_fp8_idx {
            let bf16_idx = (cfg.indexer_head_dim * 2) / cfg.indexer_compress_ratio;
            base.saturating_sub(bf16_idx.saturating_sub(idx_vram_per_layer))
        } else {
            base
        }
    };
    let kv_host_per_layer = if is_fp8_host {
        // 2 KV heads * head_dim * 2 (K+V) * 1 B + per-32 BF16 group scales.
        2 * cfg.num_key_value_heads * cfg.head_dim
            + 2 * cfg.num_key_value_heads * (cfg.head_dim / 32) * 2
    } else if is_nvfp4_host {
        // 2 KV heads * (head_dim / 2) * 2 (K+V) packed E2M1 + per-32 BF16 group scales.
        2 * cfg.num_key_value_heads * (cfg.head_dim / 2)
            + 2 * cfg.num_key_value_heads * (cfg.head_dim / 32) * 2
    } else {
        0
    };
    let gdn_state_elem_bytes = match args.gdn_state.as_str() {
        "f32" => 4,
        "fp8" => 1,
        _ => 2,
    };
    let has_mtp = !args.no_mtp && cfg.mtp_num_hidden_layers > 0 && args.drafter.is_none();
    let scratch_reserve = if has_mtp || args.drafter.is_some() {
        640usize << 20
    } else {
        256usize << 20
    };
    let host_ram_budget = if is_host_kv {
        available_host_ram_bytes().map(Qwen4CapacityPlan::default_host_kv_budget)
    } else {
        None
    };
    let inputs = Qwen4PlanInputs {
        available_vram: budget.saturating_sub(gpu_ckpt_bytes),
        margin: 0,
        scratch_reserve: if args.streams > 1 && (has_mtp || args.drafter.is_some()) {
            960usize << 20
        } else if args.streams > 1 {
            512usize << 20
        } else {
            scratch_reserve
        },
        requested_streams: args.streams,
        requested_capacity: args.context,
        has_mtp,
        kv_vram_bytes_per_pos_per_layer: kv_vram_per_layer,
        default_cap_limit: cfg.max_position_embeddings,
        gdn_state_elem_bytes,
    };
    if args.streams > 1 {
        let pooled = Qwen4PooledPlan::estimate(
            cfg,
            &inputs,
            kv_host_per_layer,
            host_ram_budget,
            Qwen4PooledPlan::DEFAULT_PAGE_BYTES,
            Qwen4PooledPlan::DEFAULT_PAGE_BYTES,
        );
        if pooled.host_pool_bytes > 0 {
            return writeln!(
                out,
                "qwen4 pooled estimate (weights={}, streams={}, kv={}, gdn={}, idx={}): est. weights {} GiB | fixed state {} MiB/slot | GPU pool {} GiB | lazy host pool up to {} GiB | est. pooled capacity: {} tokens (max {} / stream)",
                args.weights,
                pooled.streams,
                args.kv,
                args.gdn_state,
                args.indexer,
                memory::gib(gpu_ckpt_bytes),
                pooled.fixed_per_slot >> 20,
                memory::gib(pooled.gpu_pool_bytes),
                memory::gib(pooled.host_pool_bytes),
                pooled.pooled_tokens,
                pooled.slot_capacity,
            );
        }
        return writeln!(
            out,
            "qwen4 pooled estimate (weights={}, streams={}, kv={}, gdn={}, idx={}): est. weights {} GiB | fixed state {} MiB/slot | GPU pool {} GiB | est. pooled capacity: {} tokens (max {} / stream)",
            args.weights,
            pooled.streams,
            args.kv,
            args.gdn_state,
            args.indexer,
            memory::gib(gpu_ckpt_bytes),
            pooled.fixed_per_slot >> 20,
            memory::gib(pooled.gpu_pool_bytes),
            pooled.pooled_tokens,
            pooled.slot_capacity,
        );
    }
    let plan = Qwen4CapacityPlan::estimate_with_host_budget(
        cfg,
        &inputs,
        kv_host_per_layer,
        host_ram_budget,
    );
    if plan.total_host_kv_bytes > 0 {
        writeln!(
            out,
            "qwen4 estimate (weights={}, streams={}, kv={}, gdn={}, idx={}): est. weights {} GiB | fixed state {} MiB/slot | QSA VRAM {:.2} KiB/pos/slot | pinned host KV {} GiB ({} MiB/slot) | est. max context: {} tokens",
            args.weights,
            plan.streams,
            args.kv,
            args.gdn_state,
            args.indexer,
            memory::gib(gpu_ckpt_bytes),
            plan.fixed_per_slot >> 20,
            (plan.qsa_bytes_per_pos as f64) / 1024.0,
            memory::gib(plan.total_host_kv_bytes),
            plan.host_kv_bytes_per_stream >> 20,
            plan.capacity,
        )
    } else {
        writeln!(
            out,
            "qwen4 estimate (weights={}, streams={}, kv={}, gdn={}, idx={}): est. weights {} GiB | fixed state {} MiB/slot | QSA KV {:.2} KiB/pos/slot | est. max context: {} tokens",
            args.weights,
            plan.streams,
            args.kv,
            args.gdn_state,
            args.indexer,
            memory::gib(gpu_ckpt_bytes),
            plan.fixed_per_slot >> 20,
            (plan.qsa_bytes_per_pos as f64) / 1024.0,
            plan.capacity,
        )
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "per-position KV byte count fits well within f64 mantissa"
)]
fn write_transformer_plan_summary(
    out: &mut impl io::Write,
    args: &Args,
    cfg: &TransformerConfig,
    gpu_ckpt_bytes: usize,
    budget: usize,
) -> io::Result<()> {
    let kv_elem_bytes = usize::from(args.kv == "bf16") + 1;
    let per_pos = cfg.kv_bytes_per_pos(kv_elem_bytes);
    let streams = args.streams.max(1);
    let max_ctx = cfg.estimate_max_context(
        budget,
        gpu_ckpt_bytes,
        256usize << 20,
        streams,
        kv_elem_bytes,
    );
    writeln!(
        out,
        "transformer estimate (streams={streams}, kv={}): KV {:.1} KiB/pos/slot | est. max context: {max_ctx} tokens",
        args.kv,
        (per_pos as f64) / 1024.0,
    )
}

fn serve_command(args: &Args, app: &App) -> anyhow::Result<String> {
    let (context, _) = app.context();
    ensure!(context > 0, "the selected plan has no context that fits");
    let planned = app.plan().total();
    ensure!(
        planned <= app.budget,
        "cannot export: {context} positions need {} GiB, above the {} GiB budget",
        memory::gib(planned),
        memory::gib(app.budget)
    );
    let config = app.config();
    let mut command = format!(
        "siphon serve --weights {} --kv {} --context {context} --streams {} --prefill-chunk {}",
        config.weights, config.kv, args.streams, args.prefill_chunk,
    );
    if let app::Draft::Dflash(dir) = &app.drafts[app.draft] {
        write!(command, " --drafter={}", shell_path(dir)?)?;
    }
    if let Some(bytes) = args.memory {
        write!(
            command,
            " --memory {}",
            bytes as f64 / f64::from(1u32 << 30)
        )?;
    }
    if let Some(bytes) = args.margin {
        write!(
            command,
            " --margin {}",
            bytes as f64 / f64::from(1u32 << 30)
        )?;
    }
    write!(
        command,
        " --output-projection {} --prefill-dense {} --draft-weights {}",
        args.output_projection, args.prefill_dense, args.draft_weights,
    )?;
    if let Some(format) = args.lm_head {
        write!(command, " --lm-head {format}")?;
    }
    if args.nvfp4_scales != siphon::Nvfp4ScaleFormat::default() {
        write!(command, " --nvfp4-scales {}", args.nvfp4_scales)?;
    }
    if args.mxfp8_experts != siphon::Mxfp8ExpertFormat::default() {
        write!(command, " --mxfp8-experts {}", args.mxfp8_experts)?;
    }
    if args.offload_experts > 0 {
        write!(command, " --offload-experts {}", args.offload_experts)?;
    }
    if args.vision {
        write!(
            command,
            " --vision --max-image-pixels {}",
            args.max_image_pixels
        )?;
    }
    write!(command, " -- {}", shell_path(&args.model)?)?;
    Ok(command)
}

fn shell_path(path: &Path) -> anyhow::Result<Cow<'_, str>> {
    let path = path
        .to_str()
        .context("cannot print a shell command for a non-UTF-8 path")?;
    ensure!(
        !path.chars().any(char::is_control),
        "cannot print a shell command for a path containing control characters"
    );
    Ok(shlex::try_quote(path)?)
}

/// Prints a styled frame in a color terminal and ASCII everywhere else.
fn print_frame(app: &App) -> anyhow::Result<()> {
    let stdout = io::stdout();
    let width = if stdout.is_terminal() {
        terminal::size().map_or(PRINT_WIDTH, |(cols, _)| cols.clamp(1, PRINT_WIDTH))
    } else {
        PRINT_WIDTH
    };
    let area = Rect::new(0, 0, width, ui::height(app, width));
    let mut buffer = Buffer::empty(area);
    let mut out = anstream::AutoStream::auto(stdout.lock());
    let mode = if out.current_choice() == anstream::ColorChoice::Never {
        ui::Mode::Ascii
    } else {
        ui::Mode::Color
    };
    ui::draw(app, area, &mut buffer, mode);
    for row in buffer.content().chunks_exact(usize::from(area.width)) {
        let end = row
            .iter()
            .rposition(|cell| cell.symbol() != " ")
            .map_or(0, |index| index + 1);
        let row = &row[..end];
        if mode == ui::Mode::Ascii {
            let line: String = row
                .iter()
                .flat_map(|cell| cell.symbol().chars())
                .map(ascii_char)
                .collect();
            writeln!(out, "{line}")?;
            continue;
        }
        for run in row.chunk_by(|a, b| a.fg == b.fg && a.bg == b.bg && a.modifier == b.modifier) {
            let cell = &run[0];
            let text: String = run.iter().map(ratatui::buffer::Cell::symbol).collect();
            queue!(
                out,
                SetAttribute(Attribute::Reset),
                SetForegroundColor(cell.fg.into_crossterm()),
                SetBackgroundColor(cell.bg.into_crossterm()),
            )?;
            if cell.modifier.contains(Modifier::BOLD) {
                queue!(out, SetAttribute(Attribute::Bold))?;
            }
            queue!(out, Print(text))?;
        }
        queue!(out, SetAttribute(Attribute::Reset))?;
        writeln!(out)?;
    }
    Ok(())
}

fn ascii_char(ch: char) -> char {
    match ch {
        '╭' | '╮' | '╰' | '╯' => '+',
        '─' => '-',
        '│' => '|',
        '·' => '.',
        '×' => 'x',
        ' '..='~' => ch,
        _ => '?',
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exported_command_parses_as_server_arguments() -> anyhow::Result<()> {
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../reference/fixtures/vision");
        let temp = tempfile::tempdir()?;
        let model = temp.path().join("Inkling's model");
        std::fs::create_dir(&model)?;
        for name in [
            "config.json",
            "processor_config.json",
            "tokenizer_config.json",
        ] {
            std::fs::copy(fixture.join("config").join(name), model.join(name))?;
        }
        std::fs::copy(
            fixture.join("tiny.safetensors"),
            model.join("tiny.safetensors"),
        )?;

        let args = Args::try_parse_from([
            "plan",
            model
                .to_str()
                .context("temporary model path must be UTF-8")?,
            "--free",
            "32",
            "--weights",
            "bf16",
            "--kv",
            "nvfp4",
            "--context",
            "8192",
            "--streams",
            "2",
            "--vision",
            "--max-image-pixels",
            "1600",
            "--draft-weights",
            "bf16",
        ])?;
        let mut app = args.load_plan()?;
        assert_eq!(app.config().weights, WeightFormat::Bf16);
        assert_eq!(app.config().kv, KvFormat::Nvfp4);
        app.key(KeyCode::Char('k'));
        app.key(KeyCode::Char('w'));
        app.key(KeyCode::Right);
        let command = serve_command(&args, &app)?;
        let words = shlex::split(&command).context("export must be valid shell syntax")?;
        let matches = Command::new("siphon")
            .subcommand(crate::serve::command())
            .try_get_matches_from(&words)?;
        let serve = matches
            .subcommand_matches("serve")
            .context("missing serve subcommand")?;
        assert_eq!(serve.get_one::<PathBuf>("model_dir"), Some(&model));
        assert_eq!(serve.get_one::<usize>("context"), Some(&16_384));
        assert_eq!(serve.get_one::<usize>("max_image_pixels"), Some(&1600));
        assert!(serve.get_flag("vision"));
        assert_eq!(
            serve.get_one::<String>("weights").map(String::as_str),
            Some("fp8")
        );
        assert_eq!(
            serve.get_one::<String>("kv").map(String::as_str),
            Some("nvfp4-all")
        );

        app.budget = 0;
        let error = serve_command(&args, &app).expect_err("a plan over budget cannot be exported");
        assert!(error.to_string().contains("above the"));
        Ok(())
    }
}
