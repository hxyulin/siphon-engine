//! `siphon dsl` CLI subcommand for listing, validating, and emitting Tile-Schedule DSL kernels.

use std::{
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context as _, bail};
use clap::{Arg, ArgAction, ArgMatches, Command, ValueHint, value_parser};
use siphon::dsl::{KernelProgram, TargetArch, all_presets, preset_by_name};

pub(crate) fn command() -> Command {
    Command::new("dsl")
        .about("List, validate, and lower Tile-Schedule Kernel DSL programs")
        .subcommand_required(true)
        .arg_required_else_help(true)
        .subcommands([
            Command::new("list").about("List built-in kernel presets and supported target architectures"),
            Command::new("emit")
                .about("Lower a preset or JSON KernelProgram to backend source code")
                .arg(
                    Arg::new("spec")
                        .value_name("PRESET_OR_JSON")
                        .help("Built-in preset name or path to a KernelProgram JSON file")
                        .required(true),
                )
                .arg(
                    Arg::new("arch")
                        .long("arch")
                        .value_name("ARCH")
                        .value_parser(value_parser!(TargetArch))
                        .help("Target architecture (cuda-sm89, cuda-sm120a, metal, vulkan, cpu-avx512, cpu-avx2, cpu-neon)")
                        .required(true),
                )
                .arg(
                    Arg::new("out")
                        .long("out")
                        .value_name("FILE")
                        .value_hint(ValueHint::FilePath)
                        .value_parser(value_parser!(PathBuf))
                        .help("Write emitted output to FILE instead of stdout"),
                )
                .arg(
                    Arg::new("adapt")
                        .long("adapt")
                        .action(ArgAction::SetTrue)
                        .help("Automatically adapt schedule knobs (PDL, TMA, MMA, SMEM) to the target architecture"),
                )
                .arg(
                    Arg::new("json")
                        .long("json")
                        .action(ArgAction::SetTrue)
                        .help("Emit full EmittedKernelSource metadata + source as JSON"),
                ),
            Command::new("validate")
                .about("Validate a KernelProgram JSON specification against target hardware invariants")
                .arg(
                    Arg::new("json_path")
                        .value_name("JSON_PATH")
                        .value_hint(ValueHint::FilePath)
                        .value_parser(value_parser!(PathBuf))
                        .help("Path to a KernelProgram JSON file")
                        .required(true),
                )
                .arg(
                    Arg::new("arch")
                        .long("arch")
                        .value_name("ARCH")
                        .value_parser(value_parser!(TargetArch))
                        .help("Target architecture to validate against")
                        .required(true),
                ),
        ])
}

pub(crate) fn run(mut matches: ArgMatches) -> anyhow::Result<()> {
    let (sub, mut sub_m) = matches
        .remove_subcommand()
        .expect("a dsl subcommand is required");
    match sub.as_str() {
        "list" => {
            run_list();
            Ok(())
        }
        "emit" => {
            let spec = sub_m
                .remove_one::<String>("spec")
                .expect("spec argument is required");
            let arch = sub_m
                .remove_one::<TargetArch>("arch")
                .expect("--arch is required");
            let out_path = sub_m.remove_one::<PathBuf>("out");
            let adapt = sub_m.get_flag("adapt");
            let json = sub_m.get_flag("json");
            run_emit(&spec, arch, out_path.as_deref(), adapt, json)
        }
        "validate" => {
            let path = sub_m
                .remove_one::<PathBuf>("json_path")
                .expect("json_path is required");
            let arch = sub_m
                .remove_one::<TargetArch>("arch")
                .expect("--arch is required");
            run_validate(&path, arch)
        }
        other => unreachable!("clap accepted unknown dsl subcommand {other}"),
    }
}

fn run_list() {
    println!("Built-in Tile-Schedule DSL presets:");
    println!(
        "  {:<32} {:<18} {:<10} {:<5}  description",
        "name", "op", "encoding", "pdl"
    );
    for p in all_presets() {
        println!(
            "  {:<32} {:<18} {:<10} {:<5}  {}",
            p.name,
            p.body.kind_name(),
            p.body.primary_encoding().short_name(),
            if p.schedule.pdl.enabled { "yes" } else { "no" },
            p.description,
        );
    }
    println!();
    println!("Supported target architectures (--arch):");
    for arch in TargetArch::ALL {
        let smem = arch
            .max_smem_bytes()
            .map_or_else(|| "host".to_owned(), |b| format!("{} KiB", b / 1024));
        println!(
            "  {:<14} ext=.{:<5} smem={}",
            arch.as_str(),
            arch.file_ext(),
            smem
        );
    }
}

fn load_program(spec: &str) -> anyhow::Result<KernelProgram> {
    if let Some(preset) = preset_by_name(spec) {
        return Ok(preset);
    }
    let path = Path::new(spec);
    if path.is_file() {
        let text = fs::read_to_string(path)
            .with_context(|| format!("reading KernelProgram JSON from {}", path.display()))?;
        return KernelProgram::from_json(&text)
            .with_context(|| format!("parsing KernelProgram JSON from {}", path.display()));
    }
    bail!(
        "unknown preset or missing JSON file {spec:?}; run `siphon dsl list` to see built-in presets"
    );
}

fn run_emit(
    spec: &str,
    arch: TargetArch,
    out_path: Option<&Path>,
    adapt: bool,
    json: bool,
) -> anyhow::Result<()> {
    let mut program = load_program(spec)?;
    if adapt {
        program = program.adapted_for(arch);
    }
    let emitted = program.emit(arch)?;
    let payload = if json {
        serde_json::to_string_pretty(&emitted).context("serializing EmittedKernelSource to JSON")?
    } else {
        emitted.source.clone()
    };

    if let Some(path) = out_path {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .with_context(|| format!("creating parent directory {}", parent.display()))?;
        }
        fs::write(path, &payload)
            .with_context(|| format!("writing emitted kernel to {}", path.display()))?;
        eprintln!(
            "wrote {} ({}, entry={}, grid={:?}, block={:?}, smem={}B, pdl_safe={})",
            path.display(),
            emitted.arch,
            emitted.entry_symbol,
            emitted.launch_grid,
            emitted.launch_block,
            emitted.dynamic_smem_bytes,
            emitted.pdl_safe,
        );
    } else {
        print!("{payload}");
        if !payload.ends_with('\n') {
            println!();
        }
    }
    Ok(())
}

fn run_validate(path: &Path, arch: TargetArch) -> anyhow::Result<()> {
    let text = fs::read_to_string(path)
        .with_context(|| format!("reading KernelProgram JSON from {}", path.display()))?;
    let program = KernelProgram::from_json(&text)
        .with_context(|| format!("parsing KernelProgram JSON from {}", path.display()))?;
    program.validate(arch)?;
    let smem = program.schedule.estimate_smem_bytes(&program.body);
    println!(
        "ok: {} ({}) is valid for {arch} (block={}, stages={}, preload={}, pdl={}, est_smem={}B)",
        program.name,
        program.body.kind_name(),
        program.schedule.block_threads,
        program.schedule.stages,
        program.schedule.preload_stages,
        program.schedule.pdl.enabled,
        smem,
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_dsl_emit_and_validate_subcommands() {
        let m = command()
            .try_get_matches_from([
                "dsl",
                "emit",
                "qwen4_nvfp4_gemv_k2048",
                "--arch",
                "cuda-sm89",
                "--adapt",
                "--json",
            ])
            .expect("dsl emit should parse");
        let (sub, sub_m) = m.subcommand().expect("emit");
        assert_eq!(sub, "emit");
        assert_eq!(
            sub_m.get_one::<TargetArch>("arch"),
            Some(&TargetArch::CudaSm89)
        );
        assert!(sub_m.get_flag("adapt"));
        assert!(sub_m.get_flag("json"));

        let vm = command()
            .try_get_matches_from(["dsl", "validate", "/tmp/kernel.json", "--arch", "metal"])
            .expect("dsl validate should parse");
        let (vsub, vsub_m) = vm.subcommand().expect("validate");
        assert_eq!(vsub, "validate");
        assert_eq!(
            vsub_m.get_one::<TargetArch>("arch"),
            Some(&TargetArch::Metal)
        );
    }

    #[test]
    fn dsl_validate_and_emit_json_roundtrip_on_disk() {
        let dir = tempfile::tempdir().expect("tempdir");
        let spec_path = dir.path().join("gemv.json");
        let out_path = dir.path().join("gemv_sm89.cu");
        let prog = preset_by_name("qwen4_nvfp4_gemv_k2048").expect("preset exists");
        fs::write(&spec_path, prog.to_json_pretty().expect("json")).expect("write json");

        // Unadapted PDL preset fails validation on sm_89 and passes on sm_120a.
        assert!(run_validate(&spec_path, TargetArch::CudaSm89).is_err());
        run_validate(&spec_path, TargetArch::CudaSm120a).expect("valid on sm_120a");

        // Emit with --adapt succeeds on sm_89 and writes valid .cu file.
        run_emit(
            spec_path.to_str().expect("utf8 path"),
            TargetArch::CudaSm89,
            Some(&out_path),
            true,
            false,
        )
        .expect("adapted emit succeeds");
        let emitted = fs::read_to_string(&out_path).expect("read emitted cu");
        assert!(emitted.contains("e2m1x2_to_f16x2_sm89"));
    }
}
