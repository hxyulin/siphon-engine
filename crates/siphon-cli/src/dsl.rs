//! `siphon dsl` CLI subcommand for listing, validating, exporting, and emitting
//! Tile-Schedule DSL kernels from the self-hosted [`KernelStdlib`] or user JSON files.

use std::{
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context as _, bail};
use clap::{Arg, ArgAction, ArgMatches, Command, ValueHint, value_parser};
use siphon::dsl::{KernelProgram, KernelStdlib, TargetArch};

fn stdlib_arg() -> Arg {
    Arg::new("stdlib")
        .long("stdlib")
        .value_name("DIR")
        .value_hint(ValueHint::DirPath)
        .value_parser(value_parser!(PathBuf))
        .help("Load additional KernelProgram *.json specs from DIR (also honors SIPHON_DSL_STDLIB_PATH)")
}

pub(crate) fn command() -> Command {
    Command::new("dsl")
        .about("List, validate, export, and lower Tile-Schedule Kernel DSL programs")
        .subcommand_required(true)
        .arg_required_else_help(true)
        .subcommands([
            Command::new("list")
                .about("List registered KernelStdlib programs and supported target architectures")
                .arg(stdlib_arg()),
            Command::new("emit")
                .about("Lower a stdlib kernel or JSON KernelProgram to backend source code")
                .arg(
                    Arg::new("spec")
                        .value_name("STDLIB_OR_JSON")
                        .help("KernelStdlib program name or path to a KernelProgram JSON file")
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
                )
                .arg(stdlib_arg()),
            Command::new("validate")
                .about("Validate a stdlib kernel or KernelProgram JSON spec against target hardware invariants")
                .arg(
                    Arg::new("spec")
                        .value_name("STDLIB_OR_JSON")
                        .help("KernelStdlib program name or path to a KernelProgram JSON file")
                        .required(true),
                )
                .arg(
                    Arg::new("arch")
                        .long("arch")
                        .value_name("ARCH")
                        .value_parser(value_parser!(TargetArch))
                        .help("Target architecture to validate against")
                        .required(true),
                )
                .arg(stdlib_arg()),
            Command::new("export-stdlib")
                .about("Export all registered KernelStdlib programs as human-readable JSON specs")
                .arg(
                    Arg::new("out_dir")
                        .long("out-dir")
                        .value_name("DIR")
                        .value_hint(ValueHint::DirPath)
                        .value_parser(value_parser!(PathBuf))
                        .help("Destination directory where <name>.json files will be written")
                        .required(true),
                )
                .arg(stdlib_arg()),
        ])
}

pub(crate) fn run(mut matches: ArgMatches) -> anyhow::Result<()> {
    let (sub, mut sub_m) = matches
        .remove_subcommand()
        .expect("a dsl subcommand is required");
    let stdlib_dir = sub_m.remove_one::<PathBuf>("stdlib");
    let stdlib = load_stdlib(stdlib_dir.as_deref())?;

    match sub.as_str() {
        "list" => {
            run_list(&stdlib);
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
            run_emit(&stdlib, &spec, arch, out_path.as_deref(), adapt, json)
        }
        "validate" => {
            let spec = sub_m
                .remove_one::<String>("spec")
                .expect("spec is required");
            let arch = sub_m
                .remove_one::<TargetArch>("arch")
                .expect("--arch is required");
            run_validate(&stdlib, &spec, arch)
        }
        "export-stdlib" => {
            let out_dir = sub_m
                .remove_one::<PathBuf>("out_dir")
                .expect("--out-dir is required");
            run_export_stdlib(&stdlib, &out_dir)
        }
        other => unreachable!("clap accepted unknown dsl subcommand {other}"),
    }
}

fn load_stdlib(extra_dir: Option<&Path>) -> anyhow::Result<KernelStdlib> {
    let mut stdlib = KernelStdlib::with_env_defaults()?;
    if let Some(dir) = extra_dir {
        stdlib.load_dir(dir)?;
    }
    Ok(stdlib)
}

fn run_list(stdlib: &KernelStdlib) {
    println!(
        "Tile-Schedule DSL KernelStdlib ({} programs):",
        stdlib.len()
    );
    println!(
        "  {:<46} {:<18} {:<10} {:<5} {:<8}  description",
        "name", "op", "encoding", "pdl", "origin"
    );
    for entry in stdlib.entries() {
        let p = &entry.program;
        println!(
            "  {:<46} {:<18} {:<10} {:<5} {:<8}  {}",
            p.name,
            p.body.kind_name(),
            p.body.primary_encoding().short_name(),
            if p.schedule.pdl.enabled { "yes" } else { "no" },
            entry.origin.as_str(),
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

fn load_program(stdlib: &KernelStdlib, spec: &str) -> anyhow::Result<KernelProgram> {
    if let Some(prog) = stdlib.get(spec) {
        return Ok(prog.clone());
    }
    let path = Path::new(spec);
    if path.is_file() {
        let text = fs::read_to_string(path)
            .with_context(|| format!("reading KernelProgram JSON from {}", path.display()))?;
        return KernelProgram::from_json(&text)
            .with_context(|| format!("parsing KernelProgram JSON from {}", path.display()));
    }
    bail!(
        "unknown stdlib kernel or missing JSON file {spec:?}; run `siphon dsl list` to see available programs"
    );
}

fn run_emit(
    stdlib: &KernelStdlib,
    spec: &str,
    arch: TargetArch,
    out_path: Option<&Path>,
    adapt: bool,
    json: bool,
) -> anyhow::Result<()> {
    let mut program = load_program(stdlib, spec)?;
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

fn run_validate(stdlib: &KernelStdlib, spec: &str, arch: TargetArch) -> anyhow::Result<()> {
    let program = load_program(stdlib, spec)?;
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

fn run_export_stdlib(stdlib: &KernelStdlib, out_dir: &Path) -> anyhow::Result<()> {
    let count = stdlib.export_json_dir(out_dir)?;
    println!(
        "exported {count} KernelStdlib JSON specs to {}",
        out_dir.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_dsl_emit_validate_and_export_stdlib_subcommands() {
        let m = command()
            .try_get_matches_from([
                "dsl",
                "emit",
                "stdlib_q4_g64_affine_gemv",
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

        let em = command()
            .try_get_matches_from(["dsl", "export-stdlib", "--out-dir", "/tmp/dsl_stdlib"])
            .expect("dsl export-stdlib should parse");
        let (esub, esub_m) = em.subcommand().expect("export-stdlib");
        assert_eq!(esub, "export-stdlib");
        assert_eq!(
            esub_m.get_one::<PathBuf>("out_dir"),
            Some(&PathBuf::from("/tmp/dsl_stdlib"))
        );
    }

    #[test]
    fn dsl_validate_emit_and_export_stdlib_roundtrip_on_disk() {
        let dir = tempfile::tempdir().expect("tempdir");
        let stdlib = KernelStdlib::with_builtins();
        assert_eq!(stdlib.len(), 12);

        // Export entire stdlib to JSON directory and reload via --stdlib loader.
        let export_dir = dir.path().join("exported");
        run_export_stdlib(&stdlib, &export_dir).expect("export stdlib");
        let mut reloaded = KernelStdlib::new();
        let loaded_count = reloaded.load_dir(&export_dir).expect("reload exported dir");
        assert_eq!(loaded_count, 12);

        // Unadapted PDL preset fails validation on sm_89 and passes on sm_120a.
        let spec_path = export_dir.join("qwen4_nvfp4_gemv_k2048.json");
        let spec_str = spec_path.to_str().expect("utf8 path");
        assert!(run_validate(&reloaded, spec_str, TargetArch::CudaSm89).is_err());
        run_validate(&reloaded, spec_str, TargetArch::CudaSm120a).expect("valid on sm_120a");

        // Emit self-hosted custom stdlib kernel with --adapt on sm_89.
        let out_path = dir.path().join("down_combine_sm89.cu");
        run_emit(
            &reloaded,
            "stdlib_qwen4_experts_down_combine_nvfp4_decode",
            TargetArch::CudaSm89,
            Some(&out_path),
            true,
            false,
        )
        .expect("adapted emit succeeds");
        let emitted = fs::read_to_string(&out_path).expect("read emitted cu");
        assert!(emitted.contains("void qwen4_experts_down_combine_nvfp4_decode("));
        assert!(emitted.contains("e2m1x2_to_f16x2_sm89"));
    }
}
