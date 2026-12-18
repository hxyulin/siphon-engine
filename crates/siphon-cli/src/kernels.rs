//! `siphon kernels` subcommand: cross-platform Laminar kernel emission (Mode A) and
//! model-driven runtime JIT compilation with content-addressed disk caching (Mode B).

use std::path::PathBuf;

use anyhow::Context as _;
use clap::{Arg, ArgAction, ArgMatches, Command, ValueHint, value_parser};
use siphon_kernels::{
    EngineTarget, KernelJitCache, KernelUnit, ModelKernelProfile, TuneOptions,
    emit_rust_host_bindings, emit_sources_with_recipes, load_effective_recipes, plan_units,
    tune_profile,
};

pub(crate) fn command() -> Command {
    Command::new("kernels")
        .about("Emit, JIT-compile, tune, or pack Laminar kernels for CUDA, Metal, Vulkan, or CPU")
        .subcommand_required(true)
        .arg_required_else_help(true)
        .subcommands([
            jit_command(),
            emit_command(),
            pack_command(),
            tune_command(),
        ])
}

fn jit_command() -> Command {
    Command::new("jit")
        .about("Inspect a model's config.json and JIT-compile & cache only the kernels it needs")
        .arg(
            Arg::new("model_dir")
                .value_name("MODEL_DIR")
                .value_hint(ValueHint::DirPath)
                .value_parser(value_parser!(PathBuf))
                .help("Checkpoint directory (or path to config.json)")
                .required(true),
        )
        .arg(
            Arg::new("backend")
                .long("backend")
                .value_name("BACKEND")
                .default_value("auto")
                .help("Target backend: auto, cuda, metal, vulkan, or cpu"),
        )
        .arg(
            Arg::new("arch")
                .long("arch")
                .value_name("ARCH")
                .help("Optional arch override (e.g. sm_120a, sm_89, neon, avx2, avx512)"),
        )
        .arg(
            Arg::new("cache_dir")
                .long("cache-dir")
                .value_name("DIR")
                .value_hint(ValueHint::DirPath)
                .value_parser(value_parser!(PathBuf))
                .help("Override JIT cache root directory (defaults to ~/.cache/siphon/laminar)"),
        )
        .arg(
            Arg::new("recipes")
                .long("recipes")
                .value_name("PATH")
                .value_hint(ValueHint::FilePath)
                .value_parser(value_parser!(PathBuf))
                .help(
                    "Optional Laminar recipes.json override file (defaults to cache recipes.json)",
                ),
        )
        .arg(
            Arg::new("emit_only")
                .long("emit-only")
                .action(ArgAction::SetTrue)
                .help("Emit and cache Laminar device sources without invoking nvcc/metal/glslc"),
        )
        .arg(
            Arg::new("json")
                .long("json")
                .action(ArgAction::SetTrue)
                .help("Print the JitBuildReport as JSON"),
        )
}

fn emit_command() -> Command {
    Command::new("emit")
        .about("Emit Laminar device sources (and optional Rust bindings) into an output directory")
        .arg(
            Arg::new("out")
                .long("out")
                .value_name("DIR")
                .value_hint(ValueHint::DirPath)
                .value_parser(value_parser!(PathBuf))
                .help("Output directory for emitted kernel sources")
                .required(true),
        )
        .arg(
            Arg::new("backend")
                .long("backend")
                .value_name("BACKEND")
                .default_value("auto")
                .help("Target backend: auto, cuda, metal, vulkan, or cpu"),
        )
        .arg(
            Arg::new("arch")
                .long("arch")
                .value_name("ARCH")
                .help("Optional arch override (e.g. sm_120a, sm_89, neon, avx2, avx512)"),
        )
        .arg(
            Arg::new("profile")
                .long("profile")
                .value_name("PROFILE")
                .default_value("all")
                .help("Named kernel profile: all, qwen4, qwen4-nvfp4, qwen4-hint4xl, inkling2"),
        )
        .arg(
            Arg::new("model")
                .long("model")
                .value_name("MODEL_DIR")
                .value_hint(ValueHint::DirPath)
                .value_parser(value_parser!(PathBuf))
                .help("Derive profile from <MODEL_DIR>/config.json (overrides --profile)"),
        )
        .arg(
            Arg::new("recipes")
                .long("recipes")
                .value_name("PATH")
                .value_hint(ValueHint::FilePath)
                .value_parser(value_parser!(PathBuf))
                .help("Optional Laminar recipes.json override file"),
        )
        .arg(
            Arg::new("bindings")
                .long("bindings")
                .value_name("STRUCT_NAME")
                .help("Also emit typed Rust host bindings (CUDA or Metal) with this struct name"),
        )
}

fn tune_command() -> Command {
    Command::new("tune")
        .about("Race Laminar TileProgram/Contract tactics on this GPU and save winning schedules to recipes.json")
        .arg(
            Arg::new("model")
                .long("model")
                .value_name("MODEL_DIR")
                .value_hint(ValueHint::DirPath)
                .value_parser(value_parser!(PathBuf))
                .help("Derive kernel set from <MODEL_DIR>/config.json (overrides --profile)"),
        )
        .arg(
            Arg::new("profile")
                .long("profile")
                .value_name("PROFILE")
                .default_value("qwen4")
                .help("Named kernel profile when --model is omitted: all, qwen4, qwen4-nvfp4, qwen4-hint4xl, inkling2"),
        )
        .arg(
            Arg::new("backend")
                .long("backend")
                .value_name("BACKEND")
                .default_value("auto")
                .help("Target backend: auto, cuda, or metal"),
        )
        .arg(
            Arg::new("arch")
                .long("arch")
                .value_name("ARCH")
                .help("Optional arch override (e.g. sm_120a, sm_89)"),
        )
        .arg(
            Arg::new("cache_dir")
                .long("cache-dir")
                .value_name("DIR")
                .value_hint(ValueHint::DirPath)
                .value_parser(value_parser!(PathBuf))
                .help("Override JIT cache root directory (defaults to ~/.cache/siphon/laminar)"),
        )
        .arg(
            Arg::new("out")
                .long("out")
                .value_name("RECIPES_JSON")
                .value_hint(ValueHint::FilePath)
                .value_parser(value_parser!(PathBuf))
                .help("Destination recipes.json (defaults to <cache_dir>/<target>/recipes.json)"),
        )
        .arg(
            Arg::new("filter")
                .long("filter")
                .value_name("SUBSTR")
                .help("Only tune kernels whose name contains SUBSTR"),
        )
        .arg(
            Arg::new("top_k")
                .long("top-k")
                .value_name("N")
                .value_parser(value_parser!(usize))
                .default_value("8")
                .help("Maximum ranked tactics to compile & time per kernel"),
        )
        .arg(
            Arg::new("offline")
                .long("offline")
                .action(ArgAction::SetTrue)
                .help("Select schedules using Laminar's cost model without executing on GPU"),
        )
        .arg(
            Arg::new("json")
                .long("json")
                .action(ArgAction::SetTrue)
                .help("Print the TuneReport as JSON"),
        )
}

fn pack_command() -> Command {
    Command::new("pack")
        .about("Build a relocatable prebuilt kernel bundle (manifest.json + binaries) loadable via --kernels")
        .arg(
            Arg::new("out")
                .long("out")
                .value_name("BUNDLE_DIR")
                .value_hint(ValueHint::DirPath)
                .value_parser(value_parser!(PathBuf))
                .help("Destination directory for the standalone kernel bundle")
                .required(true),
        )
        .arg(
            Arg::new("model")
                .long("model")
                .value_name("MODEL_DIR")
                .value_hint(ValueHint::DirPath)
                .value_parser(value_parser!(PathBuf))
                .help("Derive kernel set from <MODEL_DIR>/config.json (overrides --profile)"),
        )
        .arg(
            Arg::new("profile")
                .long("profile")
                .value_name("PROFILE")
                .default_value("all")
                .help("Named kernel profile when --model is omitted: all, qwen4, qwen4-nvfp4, qwen4-hint4xl, inkling2"),
        )
        .arg(
            Arg::new("backend")
                .long("backend")
                .value_name("BACKEND")
                .default_value("auto")
                .help("Target backend: auto, cuda, metal, vulkan, or cpu"),
        )
        .arg(
            Arg::new("arch")
                .long("arch")
                .value_name("ARCH")
                .help("Optional arch override (e.g. sm_120a, sm_89, neon, avx2, avx512)"),
        )
        .arg(
            Arg::new("cache_dir")
                .long("cache-dir")
                .value_name("DIR")
                .value_hint(ValueHint::DirPath)
                .value_parser(value_parser!(PathBuf))
                .help("Override JIT build cache root directory"),
        )
        .arg(
            Arg::new("emit_only")
                .long("emit-only")
                .action(ArgAction::SetTrue)
                .help("Pack emitted device sources instead of compiled binaries"),
        )
        .arg(
            Arg::new("json")
                .long("json")
                .action(ArgAction::SetTrue)
                .help("Print the JitBuildReport as JSON"),
        )
}

pub(crate) fn run(mut matches: ArgMatches) -> anyhow::Result<()> {
    let (sub, mut sub_matches) = matches
        .remove_subcommand()
        .expect("clap requires a kernels subcommand");
    match sub.as_str() {
        "jit" => run_jit(&mut sub_matches),
        "emit" => run_emit(&mut sub_matches),
        "pack" => run_pack(&mut sub_matches),
        "tune" => run_tune(&mut sub_matches),
        other => unreachable!("unexpected kernels subcommand `{other}`"),
    }
}

fn run_jit(matches: &mut ArgMatches) -> anyhow::Result<()> {
    let model_dir = matches
        .remove_one::<PathBuf>("model_dir")
        .expect("model_dir is required");
    let backend = matches
        .remove_one::<String>("backend")
        .expect("backend has default");
    let arch = matches.remove_one::<String>("arch");
    let cache_dir = matches.remove_one::<PathBuf>("cache_dir");
    let recipes = matches.remove_one::<PathBuf>("recipes");
    let emit_only = matches.get_flag("emit_only");
    let as_json = matches.get_flag("json");

    let target = EngineTarget::resolve(&backend, arch.as_deref())?;
    let cache = cache_dir.map_or_else(KernelJitCache::default_root, KernelJitCache::new);
    let profile = ModelKernelProfile::from_model_dir(&model_dir)?;
    let report =
        cache.build_for_profile_with_recipes(&target, &profile, !emit_only, recipes.as_deref())?;

    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).context("serializing JitBuildReport")?
        );
        return Ok(());
    }

    println!(
        "Laminar JIT [{target}] profile={profile}: {total} units ({hits} cached, {misses} built) in {ms} ms",
        target = report.target,
        profile = report.profile,
        total = report.artifacts.len(),
        hits = report.cache_hits,
        misses = report.cache_misses,
        ms = report.elapsed_ms,
    );
    println!("Manifest: {}", report.manifest_path.display());
    if target.backend() == siphon_kernels::EngineBackend::Cuda {
        println!(
            "Use with CUDA override loader: SIPHON_JIT_DIR={}",
            report.manifest_dir.display()
        );
    }
    for art in &report.artifacts {
        let status = if art.cache_hit { "hit " } else { "miss" };
        println!(
            "  [{status}] {:<28} {:>9} B  {}",
            art.stem,
            art.artifact_bytes,
            art.artifact_path.display()
        );
    }
    Ok(())
}

fn run_emit(matches: &mut ArgMatches) -> anyhow::Result<()> {
    let out_dir = matches
        .remove_one::<PathBuf>("out")
        .expect("out is required");
    let backend = matches
        .remove_one::<String>("backend")
        .expect("backend has default");
    let arch = matches.remove_one::<String>("arch");
    let profile_name = matches
        .remove_one::<String>("profile")
        .expect("profile has default");
    let model_dir = matches.remove_one::<PathBuf>("model");
    let recipes = matches.remove_one::<PathBuf>("recipes");
    let bindings = matches.remove_one::<String>("bindings");

    let target = EngineTarget::resolve(&backend, arch.as_deref())?;
    let profile = match model_dir {
        Some(dir) => ModelKernelProfile::from_model_dir(&dir)?,
        None => ModelKernelProfile::parse_name(&profile_name)?,
    };

    let loaded_recipes = load_effective_recipes(&target, recipes.as_deref(), None)?;
    let emitted = emit_sources_with_recipes(
        &out_dir,
        &target,
        &profile,
        loaded_recipes.as_ref().map(|(r, _)| r),
    )?;
    println!(
        "Emitted {} Laminar units for [{}] profile={} into {}",
        emitted.len(),
        target.cache_key(),
        profile.label(),
        out_dir.display()
    );
    for unit in &emitted {
        println!(
            "  {:<28} {:>9} B  {}",
            unit.stem,
            unit.source_bytes,
            unit.source_path.display()
        );
    }

    if let Some(struct_name) = bindings {
        let units = plan_units(&target, &profile)?;
        let mut programs = Vec::new();
        for unit in units {
            if let KernelUnit::Programs {
                programs: mut progs,
                ..
            } = unit
            {
                programs.append(&mut progs);
            }
        }
        let path = emit_rust_host_bindings(
            &out_dir,
            &format!("laminar_{}", target.backend()),
            &struct_name,
            programs,
            &target,
        )?;
        println!("Bindings: {}", path.display());
    }

    Ok(())
}

fn run_pack(matches: &mut ArgMatches) -> anyhow::Result<()> {
    let out_dir = matches
        .remove_one::<PathBuf>("out")
        .expect("out is required");
    let model_dir = matches.remove_one::<PathBuf>("model");
    let profile_name = matches
        .remove_one::<String>("profile")
        .expect("profile has default");
    let backend = matches
        .remove_one::<String>("backend")
        .expect("backend has default");
    let arch = matches.remove_one::<String>("arch");
    let cache_dir = matches.remove_one::<PathBuf>("cache_dir");
    let emit_only = matches.get_flag("emit_only");
    let as_json = matches.get_flag("json");

    let target = EngineTarget::resolve(&backend, arch.as_deref())?;
    let profile = match model_dir {
        Some(dir) => ModelKernelProfile::from_model_dir(&dir)?,
        None => ModelKernelProfile::parse_name(&profile_name)?,
    };
    let cache = cache_dir.map_or_else(KernelJitCache::default_root, KernelJitCache::new);
    let report = cache.pack_bundle(&target, &profile, &out_dir, !emit_only)?;

    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).context("serializing JitBuildReport")?
        );
        return Ok(());
    }

    println!(
        "Packed relocatable kernel bundle [{target}] profile={profile}: {total} units ({hits} cached, {misses} built) in {ms} ms",
        target = report.target,
        profile = report.profile,
        total = report.artifacts.len(),
        hits = report.cache_hits,
        misses = report.cache_misses,
        ms = report.elapsed_ms,
    );
    println!("Bundle dir: {}", report.manifest_dir.display());
    println!("Manifest:   {}", report.manifest_path.display());
    println!(
        "Load with:  siphon serve <MODEL_DIR> --kernels {}",
        report.manifest_dir.display()
    );
    Ok(())
}

fn run_tune(matches: &mut ArgMatches) -> anyhow::Result<()> {
    let model_dir = matches.remove_one::<PathBuf>("model");
    let profile_name = matches
        .remove_one::<String>("profile")
        .expect("profile has default");
    let backend = matches
        .remove_one::<String>("backend")
        .expect("backend has default");
    let arch = matches.remove_one::<String>("arch");
    let cache_dir = matches.remove_one::<PathBuf>("cache_dir");
    let output_path = matches.remove_one::<PathBuf>("out");
    let filter = matches.remove_one::<String>("filter");
    let top_k = matches
        .remove_one::<usize>("top_k")
        .expect("top_k has default");
    let offline = matches.get_flag("offline");
    let as_json = matches.get_flag("json");

    let target = EngineTarget::resolve(&backend, arch.as_deref())?;
    let profile = match model_dir {
        Some(dir) => ModelKernelProfile::from_model_dir(&dir)?,
        None => ModelKernelProfile::parse_name(&profile_name)?,
    };
    let cache = cache_dir.map_or_else(KernelJitCache::default_root, KernelJitCache::new);
    let opts = TuneOptions {
        top_k,
        filter,
        output_path,
        offline,
        include_descriptors: true,
    };
    let report = tune_profile(&cache, &target, &profile, &opts)?;

    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).context("serializing TuneReport")?
        );
        return Ok(());
    }

    println!(
        "Laminar tactic tune [{target} / {tid}] profile={profile}: {n} kernels raced in {ms} ms",
        target = report.target,
        tid = report.target_id,
        profile = report.profile,
        n = report.kernels.len(),
        ms = report.elapsed_ms,
    );
    println!(
        "Recipes: {} ({} total entries, auto-applied on future JIT builds)",
        report.recipes_path.display(),
        report.total_recipes,
    );
    for k in &report.kernels {
        let mode = if k.cache_hit {
            "hit "
        } else if k.empirical {
            "gpu "
        } else {
            "cost"
        };
        let timing = match (k.best_us, k.best_bw_gbs) {
            (Some(us), Some(bw)) => format!("{us:>7.2} us  {bw:>6.1} GB/s"),
            (Some(us), None) => format!("{us:>7.2} us"),
            _ => "cost-model".to_owned(),
        };
        println!(
            "  [{mode}] {:<36} tactic={:<22} {timing}  ({} cands)",
            k.kernel,
            k.best_tactic.as_deref().unwrap_or("none"),
            k.candidates_evaluated,
        );
    }
    Ok(())
}
