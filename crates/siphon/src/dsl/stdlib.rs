//! Self-hosted [`KernelStdlib`] registry for Siphon's Tile-Schedule Kernel DSL.
//!
//! Combines all built-in declarative presets with self-hosted [`CustomKernelOp`] kernels
//! authored directly in the DSL via typed [`InlineTarget`] payloads, plus runtime
//! registration, directory JSON loading (`SIPHON_DSL_STDLIB_PATH`), and clean JSON export
//! so external autotuners or a standalone compiler crate can inspect, mutate, or extend
//! every kernel program.

use std::{
    collections::BTreeMap,
    env, fs,
    path::{Path, PathBuf},
};

use anyhow::{Context as _, ensure};
use serde::{Deserialize, Serialize};

use crate::dsl::{
    ext::{CustomKernelOp, InlineTarget},
    presets,
    schedule::{
        LoadPolicy, MmaInst, OccupancyContract, PdlPolicy, PdlTrigger, ReduceScope, TileSchedule,
    },
    spec::{ArgRole, KernelArgSpec, KernelBody, KernelProgram, MemLayout, QuantEncoding},
};

/// Environment variable specifying colon/semicolon-separated directories of external `*.json`
/// [`KernelProgram`] definitions loaded by [`KernelStdlib::with_env_defaults`].
pub const STDLIB_PATH_ENV: &str = "SIPHON_DSL_STDLIB_PATH";

/// Canonical names of the 3 self-hosted [`CustomKernelOp`] stdlib kernels.
pub const STDLIB_CUSTOM_NAMES: &[&str] = &[
    "stdlib_q4_g64_affine_gemv",
    "stdlib_flash_decode_splitkv",
    "stdlib_qwen4_experts_down_combine_nvfp4_decode",
];

/// Provenance of a [`KernelProgram`] registered in [`KernelStdlib`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StdlibOrigin {
    /// Built-in declarative preset lowered from a structured [`KernelBody`] variant.
    Builtin,
    /// Self-hosted stdlib kernel authored via [`KernelBody::Custom`] + [`InlineTarget`].
    StdlibCustom,
    /// External kernel program loaded from a user JSON file/directory or runtime registration.
    ExternalJson,
}

impl StdlibOrigin {
    /// Short display label for CLI tables and reports.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Builtin => "builtin",
            Self::StdlibCustom => "stdlib",
            Self::ExternalJson => "external",
        }
    }
}

/// Registry entry pairing a [`KernelProgram`] with classification metadata.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StdlibEntry {
    /// Complete declarative kernel program.
    pub program: KernelProgram,
    /// Logical operator category (e.g. `"gemv"`, `"gemm"`, `"attention"`, `"moe"`, `"norm"`).
    pub category: String,
    /// Searchable tags (e.g. `["nvfp4", "pdl", "qwen4"]`).
    #[serde(default)]
    pub tags: Vec<String>,
    /// Provenance of this registry entry.
    pub origin: StdlibOrigin,
}

/// Extensible, self-hosted kernel standard library registry.
#[derive(Clone, Debug, Default)]
pub struct KernelStdlib {
    entries: BTreeMap<String, StdlibEntry>,
}

impl KernelStdlib {
    /// Creates an empty [`KernelStdlib`] registry.
    #[must_use]
    pub fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
        }
    }

    /// Creates a [`KernelStdlib`] populated with all 9 built-in declarative presets PLUS
    /// the 3 self-hosted [`CustomKernelOp`] stdlib kernels.
    #[must_use]
    pub fn with_builtins() -> Self {
        let mut stdlib = Self::new();
        for preset in presets::all_presets() {
            let (category, tags) = classify_program(&preset);
            stdlib.register_with_meta(preset, category, tags, StdlibOrigin::Builtin);
        }
        for custom in all_stdlib_custom_kernels() {
            let (category, tags) = classify_program(&custom);
            stdlib.register_with_meta(custom, category, tags, StdlibOrigin::StdlibCustom);
        }
        stdlib
    }

    /// Creates [`Self::with_builtins`] and additionally loads any directories listed in the
    /// `SIPHON_DSL_STDLIB_PATH` environment variable (if set).
    pub fn with_env_defaults() -> anyhow::Result<Self> {
        let mut stdlib = Self::with_builtins();
        if let Some(raw) = env::var_os(STDLIB_PATH_ENV) {
            for dir in env::split_paths(&raw) {
                if !dir.as_os_str().is_empty() && dir.is_dir() {
                    stdlib.load_dir(&dir)?;
                }
            }
        }
        Ok(stdlib)
    }

    /// Registers (or replaces) a [`KernelProgram`] at runtime (e.g. from external crates or autotuners).
    pub fn register(&mut self, program: KernelProgram) {
        let (category, tags) = classify_program(&program);
        self.register_with_meta(program, category, tags, StdlibOrigin::ExternalJson);
    }

    /// Registers (or replaces) a [`KernelProgram`] with explicit category, tags, and provenance.
    pub fn register_with_meta(
        &mut self,
        program: KernelProgram,
        category: impl Into<String>,
        tags: Vec<String>,
        origin: StdlibOrigin,
    ) {
        let name = program.name.clone();
        self.entries.insert(
            name,
            StdlibEntry {
                program,
                category: category.into(),
                tags,
                origin,
            },
        );
    }

    /// Looks up a registered [`KernelProgram`] by exact name.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&KernelProgram> {
        self.entries.get(name).map(|e| &e.program)
    }

    /// Looks up the full [`StdlibEntry`] (including category, tags, and origin) by exact name.
    #[must_use]
    pub fn entry(&self, name: &str) -> Option<&StdlibEntry> {
        self.entries.get(name)
    }

    /// Iterates over all registered entries in deterministic lexical order.
    pub fn entries(&self) -> impl Iterator<Item = &StdlibEntry> {
        self.entries.values()
    }

    /// Returns all registered kernel names in sorted order.
    #[must_use]
    pub fn names(&self) -> Vec<&str> {
        self.entries.keys().map(String::as_str).collect()
    }

    /// Number of kernels registered in this stdlib.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no kernels are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Filters registered entries by exact category name.
    #[must_use]
    pub fn by_category(&self, category: &str) -> Vec<&StdlibEntry> {
        self.entries
            .values()
            .filter(|e| e.category == category)
            .collect()
    }

    /// Filters registered entries containing `tag`.
    #[must_use]
    pub fn by_tag(&self, tag: &str) -> Vec<&StdlibEntry> {
        self.entries
            .values()
            .filter(|e| e.tags.iter().any(|t| t == tag))
            .collect()
    }

    /// Loads all `*.json` [`KernelProgram`] files from `dir` into the registry, returning
    /// the number of loaded programs. Files are processed in deterministic sorted order.
    pub fn load_dir(&mut self, dir: impl AsRef<Path>) -> anyhow::Result<usize> {
        let dir = dir.as_ref();
        ensure!(
            dir.is_dir(),
            "DSL stdlib directory does not exist or is not a directory: {}",
            dir.display()
        );
        let mut json_paths: Vec<PathBuf> = Vec::new();
        for entry in fs::read_dir(dir)
            .with_context(|| format!("reading DSL stdlib directory {}", dir.display()))?
        {
            let path = entry
                .with_context(|| format!("reading entry in {}", dir.display()))?
                .path();
            if path.is_file()
                && path
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
            {
                json_paths.push(path);
            }
        }
        json_paths.sort();

        let mut loaded = 0usize;
        for path in json_paths {
            let text = fs::read_to_string(&path)
                .with_context(|| format!("reading KernelProgram JSON from {}", path.display()))?;
            let program = KernelProgram::from_json(&text)
                .with_context(|| format!("parsing KernelProgram JSON from {}", path.display()))?;
            self.register(program);
            loaded += 1;
        }
        Ok(loaded)
    }

    /// Exports every registered kernel as a clean, human-readable `<name>.json`
    /// [`KernelProgram`] specification inside `dir`, returning the number of exported files.
    pub fn export_json_dir(&self, dir: impl AsRef<Path>) -> anyhow::Result<usize> {
        let dir = dir.as_ref();
        fs::create_dir_all(dir)
            .with_context(|| format!("creating DSL stdlib export directory {}", dir.display()))?;
        let mut exported = 0usize;
        for (name, entry) in &self.entries {
            let file_path = dir.join(format!("{name}.json"));
            let json = entry.program.to_json_pretty()?;
            fs::write(&file_path, json).with_context(|| {
                format!("writing stdlib kernel JSON to {}", file_path.display())
            })?;
            exported += 1;
        }
        Ok(exported)
    }
}

fn classify_program(program: &KernelProgram) -> (String, Vec<String>) {
    let mut tags = Vec::new();
    let category = match &program.body {
        KernelBody::QuantGemv { .. } => "gemv",
        KernelBody::TiledGemm { .. } => "gemm",
        KernelBody::RmsNorm { .. } => "norm",
        KernelBody::SwiGluFused { .. } => "swiglu",
        KernelBody::MoeCombine { .. } => "moe",
        KernelBody::AttentionDecode { .. } => "attention",
        KernelBody::RecurrentGdnStep { .. } => "recurrent",
        KernelBody::Custom(custom) => {
            tags.push("custom".to_owned());
            if custom.op_name.contains("gemv") {
                "gemv"
            } else if custom.op_name.contains("decode") && custom.op_name.contains("splitkv") {
                "attention"
            } else if custom.op_name.contains("expert") || custom.op_name.contains("moe") {
                "moe"
            } else {
                "custom"
            }
        }
    };
    tags.push(program.body.primary_encoding().short_name().to_owned());
    if program.schedule.pdl.enabled {
        tags.push("pdl".to_owned());
    }
    if program.name.contains("qwen4") {
        tags.push("qwen4".to_owned());
    }
    (category.to_owned(), tags)
}

/// Returns all 3 self-hosted [`CustomKernelOp`] stdlib kernels in canonical order.
#[must_use]
pub fn all_stdlib_custom_kernels() -> Vec<KernelProgram> {
    vec![
        stdlib_q4_g64_affine_gemv(),
        stdlib_flash_decode_splitkv(),
        stdlib_qwen4_experts_down_combine_nvfp4_decode(),
    ]
}

/// Self-hosted Group-64 affine 4-bit GEMV (`w = q * scale + bias`) with `uint4` vectorized loads
/// and 2-row warp/simdgroup tiling across CUDA (`sm_89`/`sm_120a` inline PTX `prmt.b32` + `__hfma2`),
/// Metal MSL 3.1 (`half4` + `simd_sum`), Vulkan GLSL 4.60, and C++20 CPU SIMD.
#[expect(
    clippy::too_many_lines,
    reason = "Self-hosted multi-backend inline kernel definition across CUDA, Metal, Vulkan, and CPU."
)]
#[must_use]
pub fn stdlib_q4_g64_affine_gemv() -> KernelProgram {
    let mut targets = BTreeMap::new();
    targets.insert(
        "cuda".to_owned(),
        InlineTarget::CudaPtx {
            min_sm: 89,
            includes: Vec::new(),
            helper_code: r#"// Unpack 2 unsigned 4-bit nibbles from packed_byte into __half2 using PTX prmt.b32 + FP16 1024.0h bias.
__device__ __forceinline__ __half2 q4_u2_to_half2_ptx(uint32_t packed_byte) {
    const uint32_t lo = 0x6400u | (packed_byte & 0x0fu);
    const uint32_t hi = 0x6400u | ((packed_byte >> 4) & 0x0fu);
    uint32_t merged;
    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(merged) : "r"(lo), "r"(hi));
    __half2_raw raw;
    raw.x = static_cast<uint16_t>(merged & 0xffffu);
    raw.y = static_cast<uint16_t>(merged >> 16);
    return __hsub2(__half2(raw), __float2half2_rn(1024.0f));
}

__device__ __forceinline__ void q4_u4_accum_hfma2(
    uint4 w_vec,
    const __half2* x_h2,
    __half2& acc_q,
    __half2& acc_x,
    bool accum_x) {
    const uint32_t words[4] = {w_vec.x, w_vec.y, w_vec.z, w_vec.w};
#pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
        const uint32_t wd = words[wi];
#pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            const __half2 xh = x_h2[wi * 4 + bi];
            const __half2 qh = q4_u2_to_half2_ptx((wd >> (bi * 8)) & 0xffu);
            acc_q = __hfma2(qh, xh, acc_q);
            if (accum_x) {
                acc_x = __hadd2(acc_x, xh);
            }
        }
    }
}"#
            .to_owned(),
            body_code: r"    constexpr int kRowsPerWarp = 2;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warps_per_cta = static_cast<int>(blockDim.x) >> 5;
    const int row0 = (static_cast<int>(blockIdx.x) * warps_per_cta + warp) * kRowsPerWarp;
    if (row0 >= M) return;
    const int row1 = row0 + 1;
    const bool has_row1 = (row1 < M);

    const int groups = K >> 6;  // 64 elements per group = 8 uint32_t words = 2 uint4s
    const int words_per_row = groups << 3;
    const uint64_t pol = siphon_dsl::evict_first_policy();
    const uint4* x_v4 = reinterpret_cast<const uint4*>(x);
    const uint4* w0_v4 = reinterpret_cast<const uint4*>(w_q4 + static_cast<size_t>(row0) * words_per_row);
    const uint4* w1_v4 = has_row1
        ? reinterpret_cast<const uint4*>(w_q4 + static_cast<size_t>(row1) * words_per_row)
        : w0_v4;

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    for (int g = lane; g < groups; g += 32) {
        __half2 aq0 = __float2half2_rn(0.0f);
        __half2 aq1 = __float2half2_rn(0.0f);
        __half2 ax = __float2half2_rn(0.0f);
#pragma unroll
        for (int half_idx = 0; half_idx < 2; ++half_idx) {
            uint4 xv[4];
            const int x_base = g * 8 + half_idx * 4;
#pragma unroll
            for (int xi = 0; xi < 4; ++xi) {
                xv[xi] = x_v4[x_base + xi];
            }
            const __half2* x_h2 = reinterpret_cast<const __half2*>(xv);
            const uint4 wv0 = siphon_dsl::load_weight_evict(w0_v4 + g * 2 + half_idx, pol);
            q4_u4_accum_hfma2(wv0, x_h2, aq0, ax, true);
            if (has_row1) {
                const uint4 wv1 = siphon_dsl::load_weight_evict(w1_v4 + g * 2 + half_idx, pol);
                q4_u4_accum_hfma2(wv1, x_h2, aq1, ax, false);
            }
        }
        const float gx = __low2float(ax) + __high2float(ax);
        const float gq0 = __low2float(aq0) + __high2float(aq0);
        const size_t s0_idx = static_cast<size_t>(row0) * groups + g;
        sum0 = fmaf(__half2float(scales[s0_idx]), gq0, fmaf(__half2float(biases[s0_idx]), gx, sum0));
        if (has_row1) {
            const float gq1 = __low2float(aq1) + __high2float(aq1);
            const size_t s1_idx = static_cast<size_t>(row1) * groups + g;
            sum1 = fmaf(__half2float(scales[s1_idx]), gq1, fmaf(__half2float(biases[s1_idx]), gx, sum1));
        }
    }

    sum0 = siphon_dsl::warp_reduce_sum(sum0);
    sum1 = siphon_dsl::warp_reduce_sum(sum1);
    if (lane == 0) {
        out[row0] = __float2half_rn(sum0);
        if (has_row1) {
            out[row1] = __float2half_rn(sum1);
        }
    }"
            .to_owned(),
            uses_pdl: false,
        },
    );
    targets.insert(
        "metal".to_owned(),
        InlineTarget::MetalMsl {
            helper_code: r"static inline half4 q4_unpack4(uint word, uint shift) {
    uint v = word >> shift;
    return half4(half(v & 0xfu), half((v >> 4) & 0xfu), half((v >> 8) & 0xfu), half((v >> 12) & 0xfu));
}"
            .to_owned(),
            body_code: r"    constexpr uint kRowsPerSg = 2u;
    constexpr uint kSgsPerTg = 4u;
    uint row0 = (tgid.x * kSgsPerTg + sg) * kRowsPerSg;
    if (row0 >= uint(p.M)) return;
    uint row1 = row0 + 1u;
    bool has_row1 = (row1 < uint(p.M));

    uint groups = uint(p.K) >> 6;
    uint words_per_row = groups << 3;
    device const half4* x4 = (device const half4*)x;
    device const uint4* w0_v4 = (device const uint4*)(w_q4 + size_t(row0) * size_t(words_per_row));
    device const uint4* w1_v4 = has_row1
        ? (device const uint4*)(w_q4 + size_t(row1) * size_t(words_per_row))
        : w0_v4;

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    for (uint g = lane; g < groups; g += 32u) {
        half4 aq0 = half4(0.0h);
        half4 aq1 = half4(0.0h);
        half4 ax = half4(0.0h);
        for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
            uint4 wv0 = w0_v4[g * 2u + half_idx];
            uint4 wv1 = has_row1 ? w1_v4[g * 2u + half_idx] : uint4(0u);
            uint x_base = g * 16u + half_idx * 8u;
            uint ws0[4] = {wv0.x, wv0.y, wv0.z, wv0.w};
            uint ws1[4] = {wv1.x, wv1.y, wv1.z, wv1.w};
            for (uint wi = 0u; wi < 4u; ++wi) {
                half4 xl = x4[x_base + wi * 2u];
                half4 xh = x4[x_base + wi * 2u + 1u];
                ax += xl + xh;
                aq0 = fma(q4_unpack4(ws0[wi], 0u), xl, aq0);
                aq0 = fma(q4_unpack4(ws0[wi], 16u), xh, aq0);
                if (has_row1) {
                    aq1 = fma(q4_unpack4(ws1[wi], 0u), xl, aq1);
                    aq1 = fma(q4_unpack4(ws1[wi], 16u), xh, aq1);
                }
            }
        }
        float gx = float(ax.x) + float(ax.y) + float(ax.z) + float(ax.w);
        float gq0 = float(aq0.x) + float(aq0.y) + float(aq0.z) + float(aq0.w);
        size_t s0 = size_t(row0) * size_t(groups) + size_t(g);
        sum0 = fma(float(scales[s0]), gq0, fma(float(biases[s0]), gx, sum0));
        if (has_row1) {
            float gq1 = float(aq1.x) + float(aq1.y) + float(aq1.z) + float(aq1.w);
            size_t s1 = size_t(row1) * size_t(groups) + size_t(g);
            sum1 = fma(float(scales[s1]), gq1, fma(float(biases[s1]), gx, sum1));
        }
    }

    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);
    if (lane == 0u) {
        out[row0] = half(sum0);
        if (has_row1) {
            out[row1] = half(sum1);
        }
    }"
            .to_owned(),
        },
    );
    targets.insert(
        "vulkan".to_owned(),
        InlineTarget::VulkanGlsl {
            extensions: vec!["GL_EXT_shader_explicit_arithmetic_types_float16".to_owned()],
            helper_code: String::new(),
            body_code: r"    uint sg_global = gl_WorkGroupID.x * gl_NumSubgroups + gl_SubgroupID;
    uint row0 = sg_global * 2u;
    uint lane = gl_SubgroupInvocationID;
    uint sg_size = gl_SubgroupSize;
    uint groups = uint(pc.K) >> 6u;
    uint words_per_row = groups << 3u;
    for (uint r = 0u; r < 2u; ++r) {
        uint row = row0 + r;
        if (row >= uint(pc.M)) continue;
        float acc = 0.0;
        for (uint g = lane; g < groups; g += sg_size) {
            float sc = float(scales[row * groups + g]);
            float bs = float(biases[row * groups + g]);
            float gq = 0.0;
            float gx = 0.0;
            for (uint wi = 0u; wi < 8u; ++wi) {
                uint wd = w_q4[row * words_per_row + g * 8u + wi];
                uint c0 = g * 64u + wi * 8u;
                for (uint ni = 0u; ni < 8u; ++ni) {
                    float xv = float(x[c0 + ni]);
                    float qv = float((wd >> (ni * 4u)) & 15u);
                    gq = fma(qv, xv, gq);
                    gx += xv;
                }
            }
            acc = fma(sc, gq, fma(bs, gx, acc));
        }
        float val = subgroupAdd(acc);
        if (subgroupElect()) {
            out[row] = float16_t(val);
        }
    }"
            .to_owned(),
        },
    );
    targets.insert(
        "cpu".to_owned(),
        InlineTarget::CpuSimd {
            target_attr: None,
            includes: Vec::new(),
            helper_code: r"static inline float f16_bits_to_f32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1fu;
    uint32_t mant = static_cast<uint32_t>(h) & 0x3ffu;
    uint32_t u = (exp == 0u) ? sign : (sign | ((exp + 112u) << 23) | (mant << 13));
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}"
            .to_owned(),
            body_code: r"    const int groups = K / 64;
    const int words_per_row = groups * 8;
    std::vector<float> xf(static_cast<size_t>(K));
    std::vector<float> wf(static_cast<size_t>(K));
    for (int c = 0; c < K; ++c) xf[c] = f16_bits_to_f32(x[c]);
    for (int row = 0; row < M; ++row) {
        const uint32_t* wr = w_q4 + static_cast<size_t>(row) * words_per_row;
        for (int g = 0; g < groups; ++g) {
            const float sc = f16_bits_to_f32(scales[static_cast<size_t>(row) * groups + g]);
            const float bs = f16_bits_to_f32(biases[static_cast<size_t>(row) * groups + g]);
            for (int wi = 0; wi < 8; ++wi) {
                const uint32_t wd = wr[g * 8 + wi];
                for (int ni = 0; ni < 8; ++ni) {
                    const float qv = static_cast<float>((wd >> (ni * 4)) & 0xfu);
                    wf[g * 64 + wi * 8 + ni] = qv * sc + bs;
                }
            }
        }
        const float val = simd_dot_f32(wf.data(), xf.data(), K);
        out[row] = f32_to_f16_bits(val);
    }"
            .to_owned(),
        },
    );

    KernelProgram {
        name: "stdlib_q4_g64_affine_gemv".to_owned(),
        body: KernelBody::Custom(CustomKernelOp {
            op_name: "stdlib_q4_g64_affine_gemv".to_owned(),
            args: vec![
                KernelArgSpec {
                    name: "w_q4".to_owned(),
                    role: ArgRole::ReadOnlyWeight,
                    encoding: QuantEncoding::Int4G64,
                    layout: MemLayout::RowMajor,
                    read_only: true,
                },
                KernelArgSpec {
                    name: "scales".to_owned(),
                    role: ArgRole::ReadOnlyWeight,
                    encoding: QuantEncoding::F16,
                    layout: MemLayout::RowMajor,
                    read_only: true,
                },
                KernelArgSpec {
                    name: "biases".to_owned(),
                    role: ArgRole::ReadOnlyWeight,
                    encoding: QuantEncoding::F16,
                    layout: MemLayout::RowMajor,
                    read_only: true,
                },
                KernelArgSpec {
                    name: "x".to_owned(),
                    role: ArgRole::ActivationIn,
                    encoding: QuantEncoding::F16,
                    layout: MemLayout::RowMajor,
                    read_only: true,
                },
                KernelArgSpec {
                    name: "out".to_owned(),
                    role: ArgRole::Output,
                    encoding: QuantEncoding::F16,
                    layout: MemLayout::RowMajor,
                    read_only: false,
                },
            ],
            scalar_params: vec![
                ("int".to_owned(), "M".to_owned()),
                ("int".to_owned(), "K".to_owned()),
            ],
            grid_expr: [256, 1, 1],
            smem_bytes: 0,
            targets,
            doc: "Group-64 affine 4-bit GEMV (w = q * scale + bias) with vectorized uint4/half4 loads and 2-row warp/simdgroup tiling."
                .to_owned(),
        }),
        schedule: TileSchedule {
            block_threads: 128,
            rows_per_warp: 2,
            tile_m: 8,
            tile_n: 1,
            tile_k: 64,
            split_k: 1,
            vec_bytes: 16,
            unroll: 4,
            load_policy: LoadPolicy::EvictFirstL2,
            stages: 1,
            preload_stages: 0,
            pdl: PdlPolicy::disabled(),
            reduce_scope: ReduceScope::Warp,
            mma: MmaInst::None,
            occupancy: OccupancyContract {
                min_blocks_per_sm: 4,
                max_registers: None,
                max_spills: 0,
                max_dynamic_smem: 0,
            },
        },
        epilogue: Vec::new(),
        description: "Self-hosted Group-64 affine 4-bit GEMV (uint4 loads + 2-row warp/simdgroup tiling; CUDA prmt+hfma2, MSL half4+simd_sum, GLSL, CPU SIMD).".to_owned(),
    }
}

/// Self-hosted 2-stage FlashDecoding split-KV attention kernel defined via [`CustomKernelOp`]
/// (Stage 1 parallel split-KV online softmax + Stage 2 LSE combine kernel) targeting CUDA
/// `sm_89`/`sm_120a`, Metal MSL 3.1, Vulkan GLSL 4.60, and C++20 CPU SIMD.
#[expect(
    clippy::too_many_lines,
    reason = "Self-hosted 2-stage FlashDecoding split-KV kernel across CUDA, Metal, Vulkan, and CPU."
)]
#[must_use]
pub fn stdlib_flash_decode_splitkv() -> KernelProgram {
    let mut targets = BTreeMap::new();
    targets.insert(
        "cuda".to_owned(),
        InlineTarget::CudaPtx {
            min_sm: 89,
            includes: Vec::new(),
            helper_code: r#"// Stage 2 FlashDecoding split-KV log-sum-exp combine kernel.
extern "C" __global__ __launch_bounds__(128, 2)
void stdlib_flash_decode_splitkv_reduce(
    const float* __restrict__ out_partial,
    const float* __restrict__ lse_partial,
    __half* __restrict__ out,
    int num_q_heads,
    int head_dim,
    int num_splits
) {
    const int q_head = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (q_head >= num_q_heads) return;

    float max_lse = -1.0e30f;
    for (int s = 0; s < num_splits; ++s) {
        max_lse = fmaxf(max_lse, lse_partial[s * num_q_heads + q_head]);
    }
    float sum_exp = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        sum_exp += expf(lse_partial[s * num_q_heads + q_head] - max_lse);
    }
    const float inv_sum = 1.0f / fmaxf(sum_exp, 1.0e-30f);

    for (int d = tid; d < head_dim; d += static_cast<int>(blockDim.x)) {
        float acc = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            const float w = expf(lse_partial[s * num_q_heads + q_head] - max_lse) * inv_sum;
            const size_t idx = (static_cast<size_t>(s) * num_q_heads + q_head) * head_dim + d;
            acc = fmaf(w, out_partial[idx], acc);
        }
        out[static_cast<size_t>(q_head) * head_dim + d] = __float2half_rn(acc);
    }
}"#
            .to_owned(),
            body_code: r"    (void)out;
    const int q_head = static_cast<int>(blockIdx.x);
    const int split_id = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (q_head >= num_q_heads || split_id >= num_splits) return;

    const int kv_group = (num_kv_heads > 0) ? (num_q_heads / num_kv_heads) : 1;
    const int kv_head = q_head / kv_group;
    const int chunk = (seq_len + num_splits - 1) / num_splits;
    const int tok_start = split_id * chunk;
    const int tok_end = min(seq_len, tok_start + chunk);

    __shared__ float q_smem[256];
    __shared__ float warp_qk[4];
    const int d_cap = min(head_dim, 256);
    for (int d = tid; d < d_cap; d += 128) {
        q_smem[d] = __half2float(q[static_cast<size_t>(q_head) * head_dim + d]);
    }
    __syncthreads();

    float m_i = -1.0e30f;
    float l_i = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const bool has_d0 = (tid < d_cap);
    const bool has_d1 = (tid + 128 < d_cap);

    for (int tok = tok_start; tok < tok_end; ++tok) {
        const size_t kv_base = (static_cast<size_t>(kv_head) * seq_len + tok) * head_dim;
        float partial_qk = 0.0f;
        if (has_d0) {
            partial_qk = fmaf(q_smem[tid], __half2float(k_cache[kv_base + tid]), partial_qk);
        }
        if (has_d1) {
            partial_qk = fmaf(q_smem[tid + 128], __half2float(k_cache[kv_base + tid + 128]), partial_qk);
        }
        float wsum = siphon_dsl::warp_reduce_sum(partial_qk);
        if (lane == 0) {
            warp_qk[warp] = wsum;
        }
        __syncthreads();
        const float score = (warp_qk[0] + warp_qk[1] + warp_qk[2] + warp_qk[3]) * scale;
        const float m_new = fmaxf(m_i, score);
        const float alpha = expf(m_i - m_new);
        const float p = expf(score - m_new);
        l_i = fmaf(l_i, alpha, p);
        if (has_d0) {
            acc0 = fmaf(acc0, alpha, p * __half2float(v_cache[kv_base + tid]));
        }
        if (has_d1) {
            acc1 = fmaf(acc1, alpha, p * __half2float(v_cache[kv_base + tid + 128]));
        }
        m_i = m_new;
        __syncthreads();
    }

    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    const size_t out_base = (static_cast<size_t>(split_id) * num_q_heads + q_head) * head_dim;
    if (has_d0) {
        out_partial[out_base + tid] = acc0 * inv_l;
    }
    if (has_d1) {
        out_partial[out_base + tid + 128] = acc1 * inv_l;
    }
    if (tid == 0) {
        lse_partial[split_id * num_q_heads + q_head] = (l_i > 0.0f) ? (m_i + logf(l_i)) : -1.0e30f;
    }"
            .to_owned(),
            uses_pdl: false,
        },
    );
    targets.insert(
        "metal".to_owned(),
        InlineTarget::MetalMsl {
            helper_code: r"// Stage 2 FlashDecoding split-KV log-sum-exp combine kernel.
kernel void stdlib_flash_decode_splitkv_reduce(
    device const float* out_partial [[buffer(0)]],
    device const float* lse_partial [[buffer(1)]],
    device half* out [[buffer(2)]],
    constant stdlib_flash_decode_splitkv_params& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int q_head = int(tgid.x);
    if (q_head >= p.num_q_heads) return;

    float max_lse = -1.0e30f;
    for (int s = 0; s < p.num_splits; ++s) {
        max_lse = max(max_lse, lse_partial[s * p.num_q_heads + q_head]);
    }
    float sum_exp = 0.0f;
    for (int s = 0; s < p.num_splits; ++s) {
        sum_exp += exp(lse_partial[s * p.num_q_heads + q_head] - max_lse);
    }
    float inv_sum = 1.0f / max(sum_exp, 1.0e-30f);

    for (int d = int(tid); d < p.head_dim; d += 128) {
        float acc = 0.0f;
        for (int s = 0; s < p.num_splits; ++s) {
            float w = exp(lse_partial[s * p.num_q_heads + q_head] - max_lse) * inv_sum;
            size_t idx = (size_t(s) * size_t(p.num_q_heads) + size_t(q_head)) * size_t(p.head_dim) + size_t(d);
            acc = fma(w, out_partial[idx], acc);
        }
        out[size_t(q_head) * size_t(p.head_dim) + size_t(d)] = half(acc);
    }
}"
            .to_owned(),
            body_code: r"    (void)out;
    int q_head = int(tgid.x);
    int split_id = int(tgid.y);
    if (q_head >= p.num_q_heads || split_id >= p.num_splits) return;

    int kv_group = (p.num_kv_heads > 0) ? (p.num_q_heads / p.num_kv_heads) : 1;
    int kv_head = q_head / kv_group;
    int chunk = (p.seq_len + p.num_splits - 1) / p.num_splits;
    int tok_start = split_id * chunk;
    int tok_end = min(p.seq_len, tok_start + chunk);

    threadgroup float q_smem[256];
    threadgroup float sg_qk[4];
    int d_cap = min(p.head_dim, 256);
    for (int d = int(tid); d < d_cap; d += 128) {
        q_smem[d] = float(q[size_t(q_head) * size_t(p.head_dim) + size_t(d)]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_i = -1.0e30f;
    float l_i = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    int d0 = int(tid);
    int d1 = int(tid) + 128;
    bool has_d0 = (d0 < d_cap);
    bool has_d1 = (d1 < d_cap);

    for (int tok = tok_start; tok < tok_end; ++tok) {
        size_t kv_base = (size_t(kv_head) * size_t(p.seq_len) + size_t(tok)) * size_t(p.head_dim);
        float partial_qk = 0.0f;
        if (has_d0) {
            partial_qk = fma(q_smem[d0], float(k_cache[kv_base + size_t(d0)]), partial_qk);
        }
        if (has_d1) {
            partial_qk = fma(q_smem[d1], float(k_cache[kv_base + size_t(d1)]), partial_qk);
        }
        float wsum = simd_sum(partial_qk);
        if (lane == 0u) {
            sg_qk[sg] = wsum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float score = (sg_qk[0] + sg_qk[1] + sg_qk[2] + sg_qk[3]) * p.scale;
        float m_new = max(m_i, score);
        float alpha = exp(m_i - m_new);
        float prob = exp(score - m_new);
        l_i = fma(l_i, alpha, prob);
        if (has_d0) {
            acc0 = fma(acc0, alpha, prob * float(v_cache[kv_base + size_t(d0)]));
        }
        if (has_d1) {
            acc1 = fma(acc1, alpha, prob * float(v_cache[kv_base + size_t(d1)]));
        }
        m_i = m_new;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    size_t out_base = (size_t(split_id) * size_t(p.num_q_heads) + size_t(q_head)) * size_t(p.head_dim);
    if (has_d0) {
        out_partial[out_base + size_t(d0)] = acc0 * inv_l;
    }
    if (has_d1) {
        out_partial[out_base + size_t(d1)] = acc1 * inv_l;
    }
    if (tid == 0u) {
        lse_partial[split_id * p.num_q_heads + q_head] = (l_i > 0.0f) ? (m_i + log(l_i)) : -1.0e30f;
    }"
            .to_owned(),
        },
    );
    targets.insert(
        "vulkan".to_owned(),
        InlineTarget::VulkanGlsl {
            extensions: vec!["GL_EXT_shader_explicit_arithmetic_types_float16".to_owned()],
            helper_code: "shared float q_smem[256];\nshared float sg_qk[8];".to_owned(),
            body_code: r"    int q_head = int(gl_WorkGroupID.x);
    int split_id = int(gl_WorkGroupID.y);
    int tid = int(gl_LocalInvocationID.x);
    if (q_head >= pc.num_q_heads || split_id >= pc.num_splits) return;
    int kv_group = max(pc.num_q_heads / max(pc.num_kv_heads, 1), 1);
    int kv_head = q_head / kv_group;
    int chunk = (pc.seq_len + pc.num_splits - 1) / pc.num_splits;
    int tok_start = split_id * chunk;
    int tok_end = min(pc.seq_len, tok_start + chunk);
    int d_cap = min(pc.head_dim, 256);
    for (int d = tid; d < d_cap; d += 128) {
        q_smem[d] = float(q[q_head * pc.head_dim + d]);
    }
    barrier();
    float m_i = -1.0e30;
    float l_i = 0.0;
    float acc = 0.0;
    for (int tok = tok_start; tok < tok_end; ++tok) {
        int kv_base = (kv_head * pc.seq_len + tok) * pc.head_dim;
        float pqk = (tid < d_cap) ? (q_smem[tid] * float(k_cache[kv_base + tid])) : 0.0;
        float ssum = subgroupAdd(pqk);
        if (subgroupElect()) sg_qk[gl_SubgroupID] = ssum;
        barrier();
        float total = 0.0;
        for (uint s = 0u; s < gl_NumSubgroups; ++s) total += sg_qk[s];
        float score = total * pc.scale;
        float m_new = max(m_i, score);
        float alpha = exp(m_i - m_new);
        float prob = exp(score - m_new);
        l_i = fma(l_i, alpha, prob);
        if (tid < d_cap) acc = fma(acc, alpha, prob * float(v_cache[kv_base + tid]));
        m_i = m_new;
        barrier();
    }
    float inv_l = (l_i > 0.0) ? (1.0 / l_i) : 0.0;
    if (tid < d_cap) {
        out_partial[(split_id * pc.num_q_heads + q_head) * pc.head_dim + tid] = acc * inv_l;
    }
    if (tid == 0) {
        lse_partial[split_id * pc.num_q_heads + q_head] = (l_i > 0.0) ? (m_i + log(l_i)) : -1.0e30;
    }"
            .to_owned(),
        },
    );
    targets.insert(
        "cpu".to_owned(),
        InlineTarget::CpuSimd {
            target_attr: None,
            includes: Vec::new(),
            helper_code: String::new(),
            body_code: r"    const int kv_group = (num_kv_heads > 0) ? (num_q_heads / num_kv_heads) : 1;
    std::vector<float> qf(static_cast<size_t>(head_dim));
    std::vector<float> kf(static_cast<size_t>(head_dim));
    for (int qh = 0; qh < num_q_heads; ++qh) {
        const int kvh = qh / kv_group;
        for (int d = 0; d < head_dim; ++d) qf[d] = bf16_to_f32(q[qh * head_dim + d]);
        const int chunk = (seq_len + num_splits - 1) / num_splits;
        for (int sp = 0; sp < num_splits; ++sp) {
            const int s0 = sp * chunk;
            const int s1 = std::min(seq_len, s0 + chunk);
            float m_i = -1.0e30f;
            float l_i = 0.0f;
            std::vector<float> acc(static_cast<size_t>(head_dim), 0.0f);
            for (int t = s0; t < s1; ++t) {
                const size_t base = (static_cast<size_t>(kvh) * seq_len + t) * head_dim;
                for (int d = 0; d < head_dim; ++d) kf[d] = bf16_to_f32(k_cache[base + d]);
                const float score = simd_dot_f32(qf.data(), kf.data(), head_dim) * scale;
                const float m_new = std::max(m_i, score);
                const float alpha = std::exp(m_i - m_new);
                const float prob = std::exp(score - m_new);
                l_i = l_i * alpha + prob;
                for (int d = 0; d < head_dim; ++d) {
                    acc[d] = acc[d] * alpha + prob * bf16_to_f32(v_cache[base + d]);
                }
                m_i = m_new;
            }
            const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
            const size_t ob = (static_cast<size_t>(sp) * num_q_heads + qh) * head_dim;
            for (int d = 0; d < head_dim; ++d) out_partial[ob + d] = acc[d] * inv_l;
            lse_partial[sp * num_q_heads + qh] = (l_i > 0.0f) ? (m_i + std::log(l_i)) : -1.0e30f;
        }
        float max_lse = -1.0e30f;
        for (int sp = 0; sp < num_splits; ++sp) max_lse = std::max(max_lse, lse_partial[sp * num_q_heads + qh]);
        float sum_e = 0.0f;
        for (int sp = 0; sp < num_splits; ++sp) sum_e += std::exp(lse_partial[sp * num_q_heads + qh] - max_lse);
        for (int d = 0; d < head_dim; ++d) {
            float v = 0.0f;
            for (int sp = 0; sp < num_splits; ++sp) {
                const float w = std::exp(lse_partial[sp * num_q_heads + qh] - max_lse) / std::max(sum_e, 1.0e-30f);
                v += w * out_partial[(static_cast<size_t>(sp) * num_q_heads + qh) * head_dim + d];
            }
            out[qh * head_dim + d] = f32_to_f16_bits(v);
        }
    }"
            .to_owned(),
        },
    );

    KernelProgram {
        name: "stdlib_flash_decode_splitkv".to_owned(),
        body: KernelBody::Custom(CustomKernelOp {
            op_name: "stdlib_flash_decode_splitkv".to_owned(),
            args: vec![
                KernelArgSpec {
                    name: "q".to_owned(),
                    role: ArgRole::ActivationIn,
                    encoding: QuantEncoding::F16,
                    layout: MemLayout::RowMajor,
                    read_only: true,
                },
                KernelArgSpec {
                    name: "k_cache".to_owned(),
                    role: ArgRole::State,
                    encoding: QuantEncoding::F16,
                    layout: MemLayout::PagedKv,
                    read_only: true,
                },
                KernelArgSpec {
                    name: "v_cache".to_owned(),
                    role: ArgRole::State,
                    encoding: QuantEncoding::F16,
                    layout: MemLayout::PagedKv,
                    read_only: true,
                },
                KernelArgSpec {
                    name: "out_partial".to_owned(),
                    role: ArgRole::Scratch,
                    encoding: QuantEncoding::F32,
                    layout: MemLayout::RowMajor,
                    read_only: false,
                },
                KernelArgSpec {
                    name: "lse_partial".to_owned(),
                    role: ArgRole::Scratch,
                    encoding: QuantEncoding::F32,
                    layout: MemLayout::RowMajor,
                    read_only: false,
                },
                KernelArgSpec {
                    name: "out".to_owned(),
                    role: ArgRole::Output,
                    encoding: QuantEncoding::F16,
                    layout: MemLayout::RowMajor,
                    read_only: false,
                },
            ],
            scalar_params: vec![
                ("int".to_owned(), "seq_len".to_owned()),
                ("int".to_owned(), "num_q_heads".to_owned()),
                ("int".to_owned(), "num_kv_heads".to_owned()),
                ("int".to_owned(), "head_dim".to_owned()),
                ("int".to_owned(), "num_splits".to_owned()),
                ("float".to_owned(), "scale".to_owned()),
            ],
            grid_expr: [16, 4, 1],
            smem_bytes: 0,
            targets,
            doc: "2-stage FlashDecoding split-KV attention kernel (Stage 1 parallel online-softmax split-KV + Stage 2 LSE combine)."
                .to_owned(),
        }),
        schedule: TileSchedule {
            block_threads: 128,
            rows_per_warp: 1,
            tile_m: 1,
            tile_n: 128,
            tile_k: 64,
            split_k: 4,
            vec_bytes: 16,
            unroll: 2,
            load_policy: LoadPolicy::CachedCa,
            stages: 1,
            preload_stages: 0,
            pdl: PdlPolicy::disabled(),
            reduce_scope: ReduceScope::Block,
            mma: MmaInst::None,
            occupancy: OccupancyContract {
                min_blocks_per_sm: 2,
                max_registers: None,
                max_spills: 0,
                max_dynamic_smem: 0,
            },
        },
        epilogue: Vec::new(),
        description: "Self-hosted 2-stage FlashDecoding split-KV attention kernel (Stage 1 online softmax + Stage 2 LSE merge) for CUDA sm_89/sm_120a, Metal MSL 3.1, Vulkan, and CPU SIMD.".to_owned(),
    }
}

/// Self-hosted exact-ABI Qwen 4 `B=1` decode routed expert NVFP4 down-projection + weighted
/// combine + fused `+ sigmoid(shared_gate) * shared_out` kernel (`qwen4_experts_down_combine_nvfp4_decode`).
///
/// Preloads all 40 read-only/router-ready values (`8x topk_ids`, `8x topk_weights`, `8x down_w`,
/// `8x down_s`, `8x down_s2`) ahead of `siphon_dsl::pdl_wait()`, uses Blackwell
/// `cvt.rn.f16x2.e2m1x2` / Ada `prmt.b32` (`siphon_dsl::dot16_e2m1_bf16`), zero SMEM, and passes
/// `scripts/pdl_audit.py` cleanly.
#[expect(
    clippy::too_many_lines,
    reason = "Self-hosted exact-ABI Qwen4 down_combine kernel across CUDA, Metal, Vulkan, and CPU."
)]
#[must_use]
pub fn stdlib_qwen4_experts_down_combine_nvfp4_decode() -> KernelProgram {
    let mut targets = BTreeMap::new();
    targets.insert(
        "cuda".to_owned(),
        InlineTarget::CudaPtx {
            min_sm: 89,
            includes: Vec::new(),
            helper_code: String::new(),
            body_code: r#"    const int d = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const uint32_t* mid_u32 = reinterpret_cast<const uint32_t*>(mid);

    if (top_k == 8 && inter == 512) {
        const uint64_t pol = siphon_dsl::evict_first_policy();
        const int dc = min(d, hidden - 1);
        int32_t e_r[8];
        float tw_r[8];
        uint2 dw_r[8];
        uint8_t ds_r[8];
        float s2_r[8];

        // Pre-wait 40-load preload: topk_ids (8) + topk_weights (8) + down_w (8) + down_s (8) + down_s2 (8).
#pragma unroll
        for (int slot = 0; slot < 8; ++slot) {
            const int e = topk_ids[slot];
            e_r[slot] = e;
            tw_r[slot] = topk_weights[slot];
            const uint64_t row_idx = static_cast<uint64_t>(e) * static_cast<uint64_t>(hidden) + static_cast<uint64_t>(dc);
            dw_r[slot] = siphon_dsl::load_weight_u2_evict(
                reinterpret_cast<const uint2*>(down_w + row_idx * 256ull) + lane, pol);
            ds_r[slot] = down_s[row_idx * 32ull + static_cast<uint64_t>(lane)];
            s2_r[slot] = down_s2[e];
        }
        asm volatile(""
                     :
                     : "r"(e_r[0]), "r"(dw_r[0].x), "r"(dw_r[7].x), "r"(static_cast<uint32_t>(ds_r[0])),
                       "f"(s2_r[0]), "f"(tw_r[0]));

        siphon_dsl::pdl_wait();
        siphon_dsl::pdl_trigger();
        if (d >= hidden) return;

        float total = 0.0f;
#pragma unroll
        for (int slot = 0; slot < 8; ++slot) {
            const uint32_t* mp = mid_u32 + slot * 256 + lane * 8;
            const float dot = siphon_dsl::dot16_e2m1_bf16(mp, dw_r[slot].x, dw_r[slot].y);
            const float acc = siphon_dsl::warp_reduce_sum(dot * siphon_dsl::e4m3_to_f32(ds_r[slot])) * s2_r[slot];
            const float exp_bf = siphon_dsl::bf16_to_f32(siphon_dsl::f32_to_bf16(acc));
            total = fmaf(exp_bf, tw_r[slot], total);
        }
        if (lane == 0) {
            const float sg = siphon_dsl::sigmoidf_fast(siphon_dsl::bf16_to_f32(shared_gate[0]));
            const float sh = siphon_dsl::bf16_to_f32(shared_out[d]);
            out[d] = siphon_dsl::f32_to_bf16(fmaf(sg, sh, total));
        }
        return;
    }

    siphon_dsl::pdl_wait();
    siphon_dsl::pdl_trigger();
    if (d >= hidden) return;
    const uint64_t w_row_bytes = static_cast<uint64_t>(inter >> 1);
    const uint64_t s_row_bytes = static_cast<uint64_t>(inter >> 4);
    const int groups = inter >> 4;
    float total = 0.0f;
    for (int slot = 0; slot < top_k; ++slot) {
        const int e = topk_ids[slot];
        const uint64_t row_idx = static_cast<uint64_t>(e) * static_cast<uint64_t>(hidden) + static_cast<uint64_t>(d);
        const uint2* dw = reinterpret_cast<const uint2*>(down_w + row_idx * w_row_bytes);
        const uint8_t* ds = down_s + row_idx * s_row_bytes;
        const uint32_t* mp = mid_u32 + static_cast<size_t>(slot) * static_cast<size_t>(inter >> 1);
        float acc = 0.0f;
        for (int grp = lane; grp < groups; grp += 32) {
            const uint2 dv = siphon_dsl::load_weight_u2(dw + grp);
            acc = fmaf(siphon_dsl::dot16_e2m1_bf16(&mp[grp * 8], dv.x, dv.y),
                       siphon_dsl::e4m3_to_f32(ds[grp]), acc);
        }
        acc = siphon_dsl::warp_reduce_sum(acc) * down_s2[e];
        const float exp_bf = siphon_dsl::bf16_to_f32(siphon_dsl::f32_to_bf16(acc));
        total = fmaf(exp_bf, topk_weights[slot], total);
    }
    if (lane == 0) {
        const float sg = siphon_dsl::sigmoidf_fast(siphon_dsl::bf16_to_f32(shared_gate[0]));
        const float sh = siphon_dsl::bf16_to_f32(shared_out[d]);
        out[d] = siphon_dsl::f32_to_bf16(fmaf(sg, sh, total));
    }"#
            .to_owned(),
            uses_pdl: true,
        },
    );
    targets.insert(
        "metal".to_owned(),
        InlineTarget::MetalMsl {
            helper_code: String::new(),
            body_code: r"    int d = int(tgid.x) * 4 + int(sg);
    if (d >= p.hidden) return;
    int groups = p.inter >> 4;
    size_t w_row_bytes = size_t(p.inter >> 1);
    size_t s_row_bytes = size_t(groups);
    float total = 0.0f;
    for (int slot = 0; slot < p.top_k; ++slot) {
        int e = topk_ids[slot];
        size_t row_idx = size_t(e) * size_t(p.hidden) + size_t(d);
        device const uchar* w_row = down_w + row_idx * w_row_bytes;
        device const uchar* s_row = down_s + row_idx * s_row_bytes;
        device const bfloat* mp = mid + size_t(slot) * size_t(p.inter);
        float acc = 0.0f;
        for (int g = int(lane); g < groups; g += 32) {
            float sc = e4m3_to_f32(s_row[g]);
            float gsum = 0.0f;
            for (int bi = 0; bi < 8; ++bi) {
                uchar pk = w_row[g * 8 + bi];
                gsum = fma(e2m1_decode(pk & 0xfu), float(mp[g * 16 + bi * 2]), gsum);
                gsum = fma(e2m1_decode(pk >> 4), float(mp[g * 16 + bi * 2 + 1]), gsum);
            }
            acc = fma(sc, gsum, acc);
        }
        float exp_val = float(bfloat(simd_sum(acc) * down_s2[e]));
        total = fma(exp_val, topk_weights[slot], total);
    }
    if (lane == 0u) {
        float sg_val = 1.0f / (1.0f + exp(-float(shared_gate[0])));
        out[d] = bfloat(fma(sg_val, float(shared_out[d]), total));
    }"
            .to_owned(),
        },
    );
    targets.insert(
        "vulkan".to_owned(),
        InlineTarget::VulkanGlsl {
            extensions: Vec::new(),
            helper_code: String::new(),
            body_code: r"    uint d = gl_WorkGroupID.x * gl_NumSubgroups + gl_SubgroupID;
    if (int(d) >= pc.hidden) return;
    uint lane = gl_SubgroupInvocationID;
    uint sg_size = gl_SubgroupSize;
    uint words_per_row = uint(pc.inter) >> 3u;
    uint groups = uint(pc.inter) >> 4u;
    float total = 0.0;
    for (int slot = 0; slot < pc.top_k; ++slot) {
        uint e = uint(topk_ids[slot]);
        uint grow = e * uint(pc.hidden) + d;
        float acc = 0.0;
        for (uint wi = lane; wi < words_per_row; wi += sg_size) {
            uint wd = down_w[grow * words_per_row + wi];
            uint g = (wi * 8u) >> 4u;
            uint sb = grow * groups + g;
            float sc = e4m3_to_f32((down_s[sb >> 2u] >> ((sb & 3u) * 8u)) & 255u);
            float ls = 0.0;
            for (uint ni = 0u; ni < 8u; ++ni) {
                uint m_idx = uint(slot * pc.inter) + wi * 8u + ni;
                ls = fma(e2m1_decode((wd >> (ni * 4u)) & 15u), uintBitsToFloat(mid[m_idx]), ls);
            }
            acc = fma(sc, ls, acc);
        }
        total = fma(subgroupAdd(acc) * down_s2[e], topk_weights[slot], total);
    }
    if (subgroupElect()) {
        float sg_v = 1.0 / (1.0 + exp(-uintBitsToFloat(shared_gate[0])));
        out[d] = floatBitsToUint(fma(sg_v, uintBitsToFloat(shared_out[d]), total));
    }"
            .to_owned(),
        },
    );
    targets.insert(
        "cpu".to_owned(),
        InlineTarget::CpuSimd {
            target_attr: None,
            includes: Vec::new(),
            helper_code: String::new(),
            body_code: r"    const int groups = inter / 16;
    const size_t w_row_bytes = static_cast<size_t>(inter / 2);
    const size_t s_row_bytes = static_cast<size_t>(groups);
    std::vector<float> xf(static_cast<size_t>(inter));
    std::vector<float> wf(static_cast<size_t>(inter));
    const float sg = 1.0f / (1.0f + std::exp(-bf16_to_f32(shared_gate[0])));
    for (int d = 0; d < hidden; ++d) {
        float total = 0.0f;
        for (int slot = 0; slot < top_k; ++slot) {
            const int e = topk_ids[slot];
            const size_t row_idx = static_cast<size_t>(e) * static_cast<size_t>(hidden) + static_cast<size_t>(d);
            const uint8_t* wr = down_w + row_idx * w_row_bytes;
            const uint8_t* sr = down_s + row_idx * s_row_bytes;
            for (int c = 0; c < inter; ++c) {
                xf[c] = bf16_to_f32(mid[static_cast<size_t>(slot) * inter + c]);
            }
            for (int g = 0; g < groups; ++g) {
                const float sc = e4m3_to_f32(sr[g]);
                for (int bi = 0; bi < 8; ++bi) {
                    const uint8_t pk = wr[g * 8 + bi];
                    wf[g * 16 + bi * 2] = kE2m1Lut[pk & 0xfu] * sc;
                    wf[g * 16 + bi * 2 + 1] = kE2m1Lut[pk >> 4] * sc;
                }
            }
            const float acc = simd_dot_f32(wf.data(), xf.data(), inter) * down_s2[e];
            const float exp_bf = bf16_to_f32(f32_to_bf16_bits(acc));
            total += exp_bf * topk_weights[slot];
        }
        out[d] = f32_to_bf16_bits(total + sg * bf16_to_f32(shared_out[d]));
    }"
            .to_owned(),
        },
    );

    KernelProgram {
        name: "stdlib_qwen4_experts_down_combine_nvfp4_decode".to_owned(),
        body: KernelBody::Custom(CustomKernelOp {
            op_name: "qwen4_experts_down_combine_nvfp4_decode".to_owned(),
            args: vec![
                KernelArgSpec {
                    name: "mid".to_owned(),
                    role: ArgRole::ActivationIn,
                    encoding: QuantEncoding::Bf16,
                    layout: MemLayout::RowMajor,
                    read_only: true,
                },
                KernelArgSpec {
                    name: "topk_ids".to_owned(),
                    role: ArgRole::Metadata,
                    encoding: QuantEncoding::I32,
                    layout: MemLayout::RowMajor,
                    read_only: true,
                },
                KernelArgSpec {
                    name: "topk_weights".to_owned(),
                    role: ArgRole::Metadata,
                    encoding: QuantEncoding::F32,
                    layout: MemLayout::RowMajor,
                    read_only: true,
                },
                KernelArgSpec {
                    name: "down_w".to_owned(),
                    role: ArgRole::ReadOnlyWeight,
                    encoding: QuantEncoding::Nvfp4,
                    layout: MemLayout::RowMajor,
                    read_only: true,
                },
                KernelArgSpec {
                    name: "down_s".to_owned(),
                    role: ArgRole::ReadOnlyWeight,
                    encoding: QuantEncoding::Fp8E4m3,
                    layout: MemLayout::RowMajor,
                    read_only: true,
                },
                KernelArgSpec {
                    name: "down_s2".to_owned(),
                    role: ArgRole::ReadOnlyWeight,
                    encoding: QuantEncoding::F32,
                    layout: MemLayout::RowMajor,
                    read_only: true,
                },
                KernelArgSpec {
                    name: "shared_out".to_owned(),
                    role: ArgRole::ActivationIn,
                    encoding: QuantEncoding::Bf16,
                    layout: MemLayout::RowMajor,
                    read_only: true,
                },
                KernelArgSpec {
                    name: "shared_gate".to_owned(),
                    role: ArgRole::ActivationIn,
                    encoding: QuantEncoding::Bf16,
                    layout: MemLayout::RowMajor,
                    read_only: true,
                },
                KernelArgSpec {
                    name: "out".to_owned(),
                    role: ArgRole::Output,
                    encoding: QuantEncoding::Bf16,
                    layout: MemLayout::RowMajor,
                    read_only: false,
                },
            ],
            scalar_params: vec![
                ("int".to_owned(), "top_k".to_owned()),
                ("int".to_owned(), "inter".to_owned()),
                ("int".to_owned(), "hidden".to_owned()),
            ],
            grid_expr: [512, 1, 1],
            smem_bytes: 0,
            targets,
            doc: "Exact-ABI Qwen 4 35B-A3B decode NVFP4 routed expert down_combine + shared expert sigmoid combine with 40-load pre-pdl_wait() preload."
                .to_owned(),
        }),
        schedule: TileSchedule {
            block_threads: 128,
            rows_per_warp: 1,
            tile_m: 4,
            tile_n: 1,
            tile_k: 512,
            split_k: 1,
            vec_bytes: 16,
            unroll: 4,
            load_policy: LoadPolicy::EvictFirstL2,
            stages: 2,
            preload_stages: 2,
            pdl: PdlPolicy {
                enabled: true,
                wait_after_preload: true,
                trigger: PdlTrigger::EarlyStage(0),
            },
            reduce_scope: ReduceScope::Warp,
            mma: MmaInst::None,
            occupancy: OccupancyContract {
                min_blocks_per_sm: 4,
                max_registers: None,
                max_spills: 0,
                max_dynamic_smem: 0,
            },
        },
        epilogue: Vec::new(),
        description: "Self-hosted exact-ABI Qwen 4 down_combine NVFP4 decode kernel with 40-load pre-pdl_wait() preload and Blackwell cvt.rn / Ada prmt.b32 E2M1 decoding.".to_owned(),
    }
}
