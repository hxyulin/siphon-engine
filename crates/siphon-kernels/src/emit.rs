//! Mode A: Cross-platform build-time Laminar emission and native toolchain compilation helpers.
//!
//! Used directly from Cargo `build.rs` scripts (`[build-dependencies] siphon-kernels`) across
//! CUDA, Metal, Vulkan, and CPU without shelling out to a `laminar` CLI binary.

use std::{
    fmt::Write as _,
    fs,
    path::{Path, PathBuf},
    process::Command,
};

use anyhow::{Context as _, bail, ensure};
use laminar_core::{
    codegen_rust::{HostCodegenTarget, emit_rust_bindings},
    dsl::{
        KernelProgram, emit_canonical_decoder_cuda_source, emit_canonical_decoder_metal_source,
        emit_cpu, emit_cuda_bundle, emit_cuda_stdlib_module, emit_metal_bundle, emit_vulkan,
        select_canonical_decoder_programs,
    },
    lang::graph_ast::LamModule,
};
use sha2::{Digest as _, Sha256};

use crate::{
    catalog::{KernelUnit, plan_units},
    profile::ModelKernelProfile,
    target::{EngineBackend, EngineTarget},
    tune::apply_recipes_to_programs,
};

/// One emitted device source file ready for AOT (`build.rs`) or JIT compilation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmittedUnit {
    /// Logical unit stem (without extension), e.g. `"laminar_qwen4"` or `"qwen4_metal"`.
    pub stem: String,
    /// Path to the emitted source file (`.cu`, `.metal`, `.comp`, or `.cpp`).
    pub source_path: PathBuf,
    /// SHA-256 hex digest of the emitted source bytes.
    pub source_sha256: String,
    /// Source byte length.
    pub source_bytes: usize,
}

/// Emits all Laminar device source files for `(target, profile)` into `out_dir`.
///
/// Files are only rewritten when their contents change, preserving incremental build stamps.
pub fn emit_sources(
    out_dir: &Path,
    target: &EngineTarget,
    profile: &ModelKernelProfile,
) -> anyhow::Result<Vec<EmittedUnit>> {
    emit_sources_with_recipes(out_dir, target, profile, None)
}

/// Emits all Laminar device source files for `(target, profile)` into `out_dir`, applying
/// optional Laminar [`laminar_core::recipes::RecipeSet`] overrides to every declarative
/// [`KernelProgram`] before lowering.
pub fn emit_sources_with_recipes(
    out_dir: &Path,
    target: &EngineTarget,
    profile: &ModelKernelProfile,
    recipes: Option<&laminar_core::recipes::RecipeSet>,
) -> anyhow::Result<Vec<EmittedUnit>> {
    fs::create_dir_all(out_dir)
        .with_context(|| format!("creating kernel output directory {}", out_dir.display()))?;
    let mut units = plan_units(target, profile)?;
    if let Some(recipe_set) = recipes {
        for unit in &mut units {
            match unit {
                KernelUnit::Programs { programs, .. } => {
                    let _ = apply_recipes_to_programs(programs, target, recipe_set);
                }
                KernelUnit::CanonicalBundle { stem, spec } => {
                    let mut programs = select_canonical_decoder_programs(spec);
                    if apply_recipes_to_programs(&mut programs, target, recipe_set) > 0 {
                        *unit = KernelUnit::Programs {
                            stem: stem.clone(),
                            programs,
                        };
                    }
                }
                KernelUnit::StdlibCudaModule { .. } => {}
            }
        }
    }
    let arch = target.to_laminar_arch();
    let ext = target.source_extension();

    let mut emitted = Vec::with_capacity(units.len());
    for unit in &units {
        let source = render_unit_source(unit, target.backend(), arch)?;
        let stem = unit.stem().to_owned();
        let source_path = out_dir.join(format!("{stem}.{ext}"));
        let source_sha256 = sha256_hex(source.as_bytes());
        let source_bytes = source.len();
        write_if_changed(&source_path, source.as_bytes())?;
        emitted.push(EmittedUnit {
            stem,
            source_path,
            source_sha256,
            source_bytes,
        });
    }
    Ok(emitted)
}

/// Renders the complete device source string for one [`KernelUnit`].
pub fn render_unit_source(
    unit: &KernelUnit,
    backend: EngineBackend,
    arch: laminar_core::dsl::TargetArch,
) -> anyhow::Result<String> {
    match unit {
        KernelUnit::CanonicalBundle { stem, spec } => match backend {
            EngineBackend::Cuda => {
                emit_canonical_decoder_cuda_source(spec, arch).with_context(|| {
                    format!("laminar emit_canonical_decoder_cuda_source({stem}, {arch})")
                })
            }
            EngineBackend::Metal => emit_canonical_decoder_metal_source(spec)
                .with_context(|| format!("laminar emit_canonical_decoder_metal_source({stem})")),
            EngineBackend::Vulkan => bail!(
                "CanonicalBundle `{stem}` emits multiple Vulkan shaders; use emit_canonical_decoder_vulkan_shaders"
            ),
            EngineBackend::Wgpu => bail!(
                "CanonicalBundle `{stem}` emits multiple WGSL shaders; use laminar_core::dsl::lower_wgsl::emit_webgpu_bf16_decoder_shaders"
            ),
            EngineBackend::Cpu => {
                let programs = select_canonical_decoder_programs(spec);
                let mut combined = String::new();
                for program in &programs {
                    let out = emit_cpu(program, arch)
                        .with_context(|| format!("laminar emit_cpu({}, {arch})", program.name))?;
                    combined.push_str(&out.source);
                    combined.push('\n');
                }
                Ok(combined)
            }
        },
        KernelUnit::StdlibCudaModule { stem } => {
            ensure!(
                backend == EngineBackend::Cuda,
                "StdlibCudaModule `{stem}` is only valid for CUDA backend"
            );
            emit_cuda_stdlib_module(stem, arch)
                .with_context(|| format!("laminar emit_cuda_stdlib_module({stem}, {arch})"))
        }
        KernelUnit::Programs { stem, programs } => match backend {
            EngineBackend::Cuda => emit_cuda_bundle(programs, arch)
                .with_context(|| format!("laminar emit_cuda_bundle({stem}, {arch})")),
            EngineBackend::Metal => emit_metal_bundle(programs)
                .with_context(|| format!("laminar emit_metal_bundle({stem})")),
            EngineBackend::Vulkan => {
                ensure!(
                    programs.len() == 1,
                    "Vulkan shader unit `{stem}` expects exactly 1 kernel, got {}",
                    programs.len()
                );
                let out = emit_vulkan(&programs[0])
                    .with_context(|| format!("laminar emit_vulkan({stem})"))?;
                Ok(out.source)
            }
            EngineBackend::Wgpu => {
                #[cfg(feature = "wgpu")]
                {
                    ensure!(
                        programs.len() == 1,
                        "WebGPU shader unit `{stem}` expects exactly 1 kernel, got {}",
                        programs.len()
                    );
                    let target_spec = laminar_core::target::TargetSpec::for_arch(arch);
                    let out = laminar_core::dsl::lower_wgsl::emit_wgsl(&programs[0], &target_spec)
                        .with_context(|| format!("laminar emit_wgsl({stem})"))?;
                    Ok(out.source)
                }
                #[cfg(not(feature = "wgpu"))]
                {
                    bail!("WebGPU WGSL emission requires `siphon-kernels` feature `wgpu`")
                }
            }
            EngineBackend::Cpu => {
                let mut combined = String::new();
                for program in programs {
                    let out = emit_cpu(program, arch)
                        .with_context(|| format!("laminar emit_cpu({}, {arch})", program.name))?;
                    combined.push_str(&out.source);
                    combined.push('\n');
                }
                Ok(combined)
            }
        },
    }
}

/// Emits strongly-typed Rust host bindings (`CudaRust` or `MetalRust`) for `programs` into
/// `out_dir/<stem>_bindings.rs` using `laminar_core::codegen_rust`.
pub fn emit_rust_host_bindings(
    out_dir: &Path,
    stem: &str,
    struct_name: &str,
    programs: Vec<KernelProgram>,
    target: &EngineTarget,
) -> anyhow::Result<PathBuf> {
    let host = match target.backend() {
        EngineBackend::Cuda => HostCodegenTarget::CudaRust,
        EngineBackend::Metal => HostCodegenTarget::MetalRust,
        other => bail!(
            "typed Rust host bindings are currently supported for cuda and metal, not {other}"
        ),
    };
    let arch = target.to_laminar_arch();
    let mut adapted = programs;
    for program in &mut adapted {
        program.schedule = program.schedule.adapt_for_arch(&program.body, arch);
    }
    let module = LamModule {
        imports: Vec::new(),
        mods: Vec::new(),
        type_aliases: Vec::new(),
        preludes: Vec::new(),
        rewrites: Vec::new(),
        kernels: adapted,
        graphs: Vec::new(),
    };
    let code = emit_rust_bindings(&module, host, arch, struct_name)
        .with_context(|| format!("generating Rust host bindings for {stem}"))?;
    let path = out_dir.join(format!("{stem}_bindings.rs"));
    write_if_changed(&path, code.as_bytes())?;
    Ok(path)
}

/// Emits `include!`-ready CUDA Rust bindings for Qwen 4's `QWEN4_KERNELS` bundle
/// (`Qwen4LaminarKernels`) into `out_dir/laminar_qwen4_bindings.rs`.
///
/// Strips inner `//!` module doc comments so the file can be directly `include!`-ed from
/// `crates/siphon-runtime/src/ops/qwen4/laminar_bindings.rs`.
pub fn emit_qwen4_cuda_bindings(out_dir: &Path, target: &EngineTarget) -> anyhow::Result<PathBuf> {
    ensure!(
        target.backend() == EngineBackend::Cuda,
        "emit_qwen4_cuda_bindings requires a CUDA target"
    );
    let arch = target.to_laminar_arch();
    let programs: Vec<KernelProgram> = crate::catalog::QWEN4_KERNELS
        .iter()
        .map(|name| {
            let mut program = laminar_core::dsl::embedded_program(name)
                .with_context(|| format!("laminar-core missing embedded kernel `{name}`"))?;
            program.schedule = program.schedule.adapt_for_arch(&program.body, arch);
            Ok(program)
        })
        .collect::<anyhow::Result<_>>()?;
    let module = LamModule {
        imports: Vec::new(),
        mods: Vec::new(),
        type_aliases: Vec::new(),
        preludes: Vec::new(),
        rewrites: Vec::new(),
        kernels: programs,
        graphs: Vec::new(),
    };
    let raw = emit_rust_bindings(
        &module,
        HostCodegenTarget::CudaRust,
        arch,
        "Qwen4LaminarKernels",
    )
    .context("generating Qwen4LaminarKernels CUDA Rust bindings")?;
    let includable: String = raw
        .lines()
        .skip_while(|line| line.starts_with("//!") || line.trim().is_empty())
        .fold(String::with_capacity(raw.len()), |mut acc, line| {
            acc.push_str(line);
            acc.push('\n');
            acc
        });
    let path = out_dir.join("laminar_qwen4_bindings.rs");
    write_if_changed(&path, includable.as_bytes())?;
    Ok(path)
}

/// Resolves an Xcode `DEVELOPER_DIR` containing the Metal compiler toolchain when the default
/// `xcode-select` path points at CommandLineTools without `metal`.
#[must_use]
pub fn resolve_metal_developer_dir() -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("DEVELOPER_DIR")
        && !dir.trim().is_empty()
    {
        return Some(PathBuf::from(dir));
    }
    if Command::new("xcrun")
        .args(["-sdk", "macosx", "-f", "metal"])
        .output()
        .is_ok_and(|o| o.status.success())
    {
        return None;
    }
    for candidate in [
        "/Applications/Xcode.app/Contents/Developer",
        "/Applications/Xcode-beta.app/Contents/Developer",
    ] {
        let p = PathBuf::from(candidate);
        if p.is_dir()
            && Command::new("xcrun")
                .env("DEVELOPER_DIR", &p)
                .args(["-sdk", "macosx", "-f", "metal"])
                .output()
                .is_ok_and(|o| o.status.success())
        {
            return Some(p);
        }
    }
    None
}

/// Checks whether offline `xcrun -sdk macosx metal` is installed and executable (Xcode's
/// optional `MetalToolchain` component).
#[must_use]
pub fn has_offline_metal_toolchain() -> bool {
    let dev_dir = resolve_metal_developer_dir();
    let mut cmd = Command::new("xcrun");
    if let Some(ref d) = dev_dir {
        cmd.env("DEVELOPER_DIR", d);
    }
    cmd.args(["-sdk", "macosx", "metal", "--version"])
        .output()
        .is_ok_and(|o| o.status.success())
}

#[cfg(target_os = "macos")]
const METAL_VALIDATOR_MM: &str = r#"
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <cstdio>
#include <cstdlib>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: metal_validate <in.metal> <out.bin>\n");
        return 2;
    }
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            std::fprintf(stderr, "no system Metal device available\n");
            return 1;
        }
        NSString* inPath = [NSString stringWithUTF8String:argv[1]];
        NSError* err = nil;
        NSString* src = [NSString stringWithContentsOfFile:inPath
                                                  encoding:NSUTF8StringEncoding
                                                     error:&err];
        if (src == nil) {
            std::fprintf(stderr, "read failed: %s\n", [[err localizedDescription] UTF8String]);
            return 1;
        }
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        opts.fastMathEnabled = YES;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (lib == nil) {
            std::fprintf(stderr, "Metal compile error:\n%s\n", [[err localizedDescription] UTF8String]);
            return 1;
        }
        NSArray<NSString*>* names = [lib functionNames];
        MTLBinaryArchiveDescriptor* desc = [[MTLBinaryArchiveDescriptor alloc] init];
        id<MTLBinaryArchive> archive = [dev newBinaryArchiveWithDescriptor:desc error:&err];
        if (archive != nil) {
            for (NSString* fnName in names) {
                id<MTLFunction> fn = [lib newFunctionWithName:fnName];
                if (fn != nil && [fn functionType] == MTLFunctionTypeKernel) {
                    MTLComputePipelineDescriptor* pdesc = [[MTLComputePipelineDescriptor alloc] init];
                    pdesc.computeFunction = fn;
                    NSError* addErr = nil;
                    [archive addComputePipelineFunctionsWithDescriptor:pdesc error:&addErr];
                }
            }
            NSURL* outUrl = [NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[2]]];
            NSError* serErr = nil;
            if ([archive serializeToURL:outUrl error:&serErr]) {
                return 0;
            }
        }
        NSData* data = [src dataUsingEncoding:NSUTF8StringEncoding];
        if (![data writeToFile:[NSString stringWithUTF8String:argv[2]] atomically:YES]) {
            std::fprintf(stderr, "failed writing validated output\n");
            return 1;
        }
        return 0;
    }
}
"#;

/// Validates and compiles an emitted `.metal` source using macOS's built-in Metal framework
/// (`MTLDevice::newLibraryWithSource`, zero Xcode `MetalToolchain` required).
///
/// Compiles a tiny Objective-C++ validator once into `helper_dir` and uses it to compile every
/// kernel function in `metal_src` on the live Apple GPU, serializing a binary archive if
/// supported or caching the validated source bytes.
#[cfg(target_os = "macos")]
pub fn validate_metal_via_framework(
    metal_src: &Path,
    helper_dir: &Path,
    out_artifact: &Path,
) -> anyhow::Result<PathBuf> {
    fs::create_dir_all(helper_dir)?;
    let bin_path = helper_dir.join("siphon_metal_validate");
    if !bin_path.is_file() {
        let src_path = helper_dir.join("siphon_metal_validate.mm");
        write_if_changed(&src_path, METAL_VALIDATOR_MM.as_bytes())?;
        let tmp_bin = helper_dir.join(format!("siphon_metal_validate.tmp.{}", std::process::id()));
        let cc = Command::new("clang++")
            .args([
                "-std=c++17",
                "-O2",
                "-fobjc-arc",
                "-framework",
                "Metal",
                "-framework",
                "Foundation",
            ])
            .arg(&src_path)
            .arg("-o")
            .arg(&tmp_bin)
            .output()
            .context("compiling zero-Xcode Metal framework validator via clang++")?;
        if !cc.status.success() {
            let _ = fs::remove_file(&tmp_bin);
            let stderr = String::from_utf8_lossy(&cc.stderr);
            bail!("clang++ failed building Metal validator:\n{stderr}");
        }
        fs::rename(&tmp_bin, &bin_path)?;
    }

    if let Some(parent) = out_artifact.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp_out = out_artifact.with_extension(format!("metalbin.tmp.{}", std::process::id()));
    let run = Command::new(&bin_path)
        .arg(metal_src)
        .arg(&tmp_out)
        .output()
        .with_context(|| format!("running Metal validator on {}", metal_src.display()))?;
    if !run.status.success() {
        let _ = fs::remove_file(&tmp_out);
        let stderr = String::from_utf8_lossy(&run.stderr);
        bail!(
            "Metal framework compilation failed for {}:\n{stderr}",
            metal_src.display()
        );
    }
    fs::rename(&tmp_out, out_artifact)?;
    Ok(out_artifact.to_path_buf())
}

/// Compiles an emitted `.metal` source file into a `.metallib` (via `xcrun metal` when Xcode's
/// `MetalToolchain` is installed) or a Metal binary archive (via macOS's built-in Metal framework
/// with zero Xcode toolchain download required).
pub fn compile_metal_library(metal_src: &Path, out_metallib: &Path) -> anyhow::Result<PathBuf> {
    if !has_offline_metal_toolchain() {
        #[cfg(target_os = "macos")]
        {
            let helper_dir = out_metallib
                .parent()
                .map_or_else(std::env::temp_dir, Path::to_path_buf);
            return validate_metal_via_framework(metal_src, &helper_dir, out_metallib);
        }
    }
    if let Some(parent) = out_metallib.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("creating metallib dir {}", parent.display()))?;
    }
    let dev_dir = resolve_metal_developer_dir();
    let air_path = out_metallib.with_extension("air");
    let mut metal_cmd = Command::new("xcrun");
    if let Some(ref d) = dev_dir {
        metal_cmd.env("DEVELOPER_DIR", d);
    }
    let metal_out = metal_cmd
        .args(["-sdk", "macosx", "metal", "-O2", "-c"])
        .arg(metal_src)
        .arg("-o")
        .arg(&air_path)
        .output()
        .context("invoking `xcrun -sdk macosx metal` (requires Xcode Metal toolchain on macOS)")?;
    if !metal_out.status.success() {
        let stderr = String::from_utf8_lossy(&metal_out.stderr);
        bail!(
            "xcrun metal failed compiling {}:\n{stderr}",
            metal_src.display()
        );
    }

    let tmp_lib = out_metallib.with_extension(format!("metallib.tmp.{}", std::process::id()));
    let mut lib_cmd = Command::new("xcrun");
    if let Some(ref d) = dev_dir {
        lib_cmd.env("DEVELOPER_DIR", d);
    }
    let lib_out = lib_cmd
        .args(["-sdk", "macosx", "metallib"])
        .arg(&air_path)
        .arg("-o")
        .arg(&tmp_lib)
        .output()
        .context("invoking `xcrun -sdk macosx metallib`")?;
    let _ = fs::remove_file(&air_path);
    if !lib_out.status.success() {
        let _ = fs::remove_file(&tmp_lib);
        let stderr = String::from_utf8_lossy(&lib_out.stderr);
        bail!(
            "xcrun metallib failed linking {}:\n{stderr}",
            out_metallib.display()
        );
    }
    fs::rename(&tmp_lib, out_metallib).with_context(|| {
        format!(
            "committing {} -> {}",
            tmp_lib.display(),
            out_metallib.display()
        )
    })?;
    Ok(out_metallib.to_path_buf())
}

/// Compiles a GLSL 4.60 `.comp` shader to SPIR-V `.spv` using `glslc` or `glslangValidator`.
pub fn compile_vulkan_spirv(glsl_src: &Path, out_spv: &Path) -> anyhow::Result<PathBuf> {
    if let Some(parent) = out_spv.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("creating spirv dir {}", parent.display()))?;
    }
    let tmp_spv = out_spv.with_extension(format!("spv.tmp.{}", std::process::id()));

    if let Ok(out) = Command::new("glslc")
        .args(["-fshader-stage=compute", "--target-env=vulkan1.3", "-O"])
        .arg(glsl_src)
        .arg("-o")
        .arg(&tmp_spv)
        .output()
    {
        if out.status.success() {
            fs::rename(&tmp_spv, out_spv)?;
            return Ok(out_spv.to_path_buf());
        }
        let _ = fs::remove_file(&tmp_spv);
        let stderr = String::from_utf8_lossy(&out.stderr);
        bail!("glslc failed compiling {}:\n{stderr}", glsl_src.display());
    }

    if let Ok(out) = Command::new("glslangValidator")
        .args(["-V", "--target-env", "vulkan1.3", "-S", "comp"])
        .arg(glsl_src)
        .arg("-o")
        .arg(&tmp_spv)
        .output()
    {
        if out.status.success() {
            fs::rename(&tmp_spv, out_spv)?;
            return Ok(out_spv.to_path_buf());
        }
        let _ = fs::remove_file(&tmp_spv);
        let stderr = String::from_utf8_lossy(&out.stderr);
        bail!(
            "glslangValidator failed compiling {}:\n{stderr}",
            glsl_src.display()
        );
    }

    bail!("neither `glslc` nor `glslangValidator` found on PATH to compile Vulkan SPIR-V")
}

/// Output bundle returned by [`build_metal_aot`], ready for a `siphon-metal` `build.rs`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MetalAotBundle {
    /// Emitted `.metal` source unit metadata.
    pub units: Vec<EmittedUnit>,
    /// Compiled `.metallib` / Metal binary archive paths (populated on macOS when `compile_binary` is `true`).
    pub compiled_libraries: Vec<PathBuf>,
    /// Optional generated `MetalRust` host bindings source file.
    pub rust_bindings: Option<PathBuf>,
    /// Combined 16-hex-char content hash across all emitted Metal sources.
    pub kernels_hash: String,
}

/// Mode A build-script entrypoint for Apple Silicon Metal engines (`siphon-metal`).
///
/// Emits all pure-declarative Laminar Metal sources for `profile` into `out_dir`, optionally
/// compiles them on macOS (via `xcrun metal` or zero-Xcode Metal framework), and optionally
/// emits strongly-typed `MetalRust` bindings into `out_dir`.
pub fn build_metal_aot(
    out_dir: &Path,
    profile: &ModelKernelProfile,
    compile_binary: bool,
    bindings_struct: Option<&str>,
) -> anyhow::Result<MetalAotBundle> {
    let target = EngineTarget::Metal;
    let units = emit_sources(out_dir, &target, profile)?;
    let mut compiled_libraries = Vec::new();
    let mut hash_buf = Vec::new();
    for unit in &units {
        hash_buf.extend_from_slice(unit.stem.as_bytes());
        hash_buf.extend_from_slice(unit.source_sha256.as_bytes());
        if compile_binary && cfg!(target_os = "macos") {
            let out_lib = out_dir.join(format!("{}.metallib", unit.stem));
            let built = compile_metal_library(&unit.source_path, &out_lib)?;
            compiled_libraries.push(built);
        }
    }

    let rust_bindings = if let Some(struct_name) = bindings_struct {
        let planned = plan_units(&target, profile)?;
        let mut all_programs = Vec::new();
        for unit in planned {
            if let Some(programs) = unit.into_programs() {
                all_programs.extend(programs);
            }
        }
        Some(emit_rust_host_bindings(
            out_dir,
            "laminar_metal",
            struct_name,
            all_programs,
            &target,
        )?)
    } else {
        None
    };

    let kernels_hash = sha256_hex(&hash_buf)[..16].to_owned();
    Ok(MetalAotBundle {
        units,
        compiled_libraries,
        rust_bindings,
        kernels_hash,
    })
}

/// Writes `contents` to `path` only when the file is missing or differs, keeping mtimes stable.
pub fn write_if_changed(path: &Path, contents: &[u8]) -> anyhow::Result<()> {
    if fs::read(path).ok().as_deref() == Some(contents) {
        return Ok(());
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, contents).with_context(|| format!("writing {}", path.display()))
}

/// Computes lowercase SHA-256 hex digest of `bytes`.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for byte in digest {
        let _ = write!(out, "{byte:02x}");
    }
    out
}
