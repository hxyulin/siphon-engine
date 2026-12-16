//! Incremental compilation of the CUDA translation units listed in the operator tree.

#[path = "laminar.rs"]
mod laminar;
#[path = "nvcc.rs"]
mod nvcc;

use sha2::{Digest as _, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    env,
    ffi::OsString,
    fs, io,
    path::{Path, PathBuf},
    process::Command,
    sync::Mutex,
    thread,
    time::SystemTime,
};

const ROOT: &str = "src/ops";
const COMPILER_ENV: &[&str] = &[
    "NVCC",
    "CUDA_HOME",
    "CUDA_PATH",
    "NVCC_CCBIN",
    "NVCC_PREPEND_FLAGS",
    "NVCC_APPEND_FLAGS",
    "CUDAHOSTCXX",
    "CC",
    "CXX",
    "CPATH",
    "C_INCLUDE_PATH",
    "CPLUS_INCLUDE_PATH",
    "COMPILER_PATH",
    "GCC_EXEC_PREFIX",
];

struct Unit {
    source: PathBuf,
    cubin: PathBuf,
    deps: PathBuf,
    stamp: PathBuf,
}

pub(super) fn build(arch: &str, cluster16: bool, fast_math: bool) -> String {
    let manifest = format!("{ROOT}/cubins.txt");
    let include = format!("{ROOT}/include");
    println!("cargo::rerun-if-changed={manifest}");
    println!("cargo::rerun-if-changed={include}");
    for var in COMPILER_ENV {
        println!("cargo::rerun-if-env-changed={var}");
    }

    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("cargo sets OUT_DIR"));
    let mut units = BTreeMap::new();
    for entry in fs::read_to_string(manifest)
        .expect("read CUDA source list")
        .lines()
    {
        let source = Path::new(ROOT).join(entry);
        let stem = source
            .file_stem()
            .expect("CUDA source has a stem")
            .to_owned();
        println!("cargo::rerun-if-changed={}", source.display());
        let cubin = out_dir.join(&stem).with_extension("cubin");
        let previous = units.insert(
            stem,
            Unit {
                source,
                deps: cubin.with_extension("d"),
                stamp: cubin.with_extension("stamp"),
                cubin,
            },
        );
        assert!(previous.is_none(), "duplicate CUDA source stem: {entry}");
    }
    for (stem, source) in laminar::emit_bundles(&out_dir, arch) {
        let cubin = out_dir.join(&stem).with_extension("cubin");
        let previous = units.insert(
            OsString::from(&stem),
            Unit {
                source,
                deps: cubin.with_extension("d"),
                stamp: cubin.with_extension("stamp"),
                cubin,
            },
        );
        assert!(previous.is_none(), "duplicate Laminar CUDA stem: {stem}");
    }

    if env::var_os("DOCS_RS").is_some() {
        for unit in units.values() {
            discard(&unit.stamp);
            fs::write(&unit.cubin, []).expect("write documentation cubin placeholder");
        }
        return "docsrs".to_owned();
    }

    let nvcc = nvcc::path();
    let host_env = nvcc::host_env();
    let flags = nvcc::flags(arch, cluster16, fast_math);
    let settings = compiler_signature(&nvcc, &host_env, &flags);
    let mut dirty = units
        .values()
        .filter(|unit| !unit.is_fresh(&settings))
        .collect::<Vec<_>>();
    // Start the larger sources first so they can run while the small ones finish.
    dirty.sort_by_cached_key(|unit| {
        std::cmp::Reverse(
            fs::metadata(&unit.source)
                .expect("read CUDA source metadata")
                .len(),
        )
    });
    compile(&dirty, &nvcc, &host_env, &flags, &settings);

    let mut dependencies = BTreeSet::new();
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for (stem, unit) in units {
        dependencies.extend(read_dependencies(&unit.deps).expect("read nvcc dependencies"));
        let cubin = fs::read(&unit.cubin).expect("read compiled cubin");
        for &byte in stem.as_encoded_bytes().iter().chain(&cubin) {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
        }
    }
    for path in dependencies {
        println!("cargo::rerun-if-changed={}", path.display());
    }
    format!("{hash:016x}")
}

fn compiler_signature(
    nvcc: &Path,
    host_env: &[(OsString, OsString)],
    flags: &[String],
) -> [u8; 32] {
    let version = Command::new(nvcc)
        .envs(host_env.iter().map(|(k, v)| (k, v)))
        .arg("--version")
        .output()
        .unwrap_or_else(|err| {
            panic!(
                "running {}: {err}; set NVCC, CUDA_HOME, or CUDA_PATH",
                nvcc.display()
            )
        });
    assert!(
        version.status.success(),
        "{} --version failed",
        nvcc.display()
    );
    let mut settings = Sha256::new();
    settings.update(b"siphon cubin v1\0");
    settings.update(version.stdout);
    for (key, value) in host_env {
        settings.update(key.as_encoded_bytes());
        settings.update([0]);
        settings.update(value.as_encoded_bytes());
        settings.update([0]);
    }
    for flag in flags {
        settings.update(flag.as_bytes());
        settings.update([0]);
    }
    for var in COMPILER_ENV {
        if let Some(value) = env::var_os(var) {
            settings.update(var.as_bytes());
            settings.update([0]);
            settings.update(value.as_encoded_bytes());
            settings.update([0]);
        }
    }
    let compiler = if nvcc.components().count() == 1 && !nvcc.is_absolute() {
        env::var_os("PATH").and_then(|path| {
            env::split_paths(&path)
                .map(|dir| dir.join(nvcc))
                .find(|path| path.is_file())
        })
    } else {
        Some(nvcc.to_path_buf())
    };
    if let Some(compiler) = compiler {
        println!("cargo::rerun-if-changed={}", compiler.display());
        settings.update(compiler.as_os_str().as_encoded_bytes());
        settings.update([0]);
        let metadata = fs::metadata(&compiler).expect("read nvcc metadata");
        settings.update(metadata.len().to_le_bytes());
        settings.update(format!("{:?}", metadata.modified()).as_bytes());
    }

    settings.finalize().into()
}

fn compile(
    units: &[&Unit],
    nvcc: &Path,
    host_env: &[(OsString, OsString)],
    flags: &[String],
    settings: &[u8],
) {
    if units.is_empty() {
        return;
    }

    // SAFETY: Cargo provides the jobserver and its inherited descriptors to build scripts.
    let jobs = unsafe { jobserver::Client::from_env() };
    let mut queue = units.iter();
    let lock = Mutex::new(&mut queue);
    let worker = || loop {
        let unit = lock.lock().expect("lock CUDA compile queue").next();
        match unit {
            Some(unit) => unit.compile(nvcc, host_env, flags, settings),
            None => break,
        }
    };
    thread::scope(|scope| {
        if let Some(jobs) = jobs {
            for _ in 1..units.len() {
                let Ok(Some(permit)) = jobs.try_acquire() else {
                    break;
                };
                scope.spawn(move || {
                    let _permit = permit;
                    worker();
                });
            }
        }
        worker();
    });
}

impl Unit {
    fn is_fresh(&self, settings: &[u8]) -> bool {
        self.cubin.is_file()
            && fs::read_to_string(&self.stamp).is_ok_and(|stamp| {
                read_dependencies(&self.deps)
                    .and_then(|deps| fingerprint(settings, &deps))
                    .is_ok_and(|actual| actual == stamp)
            })
    }

    fn compile(
        &self,
        nvcc: &Path,
        host_env: &[(OsString, OsString)],
        flags: &[String],
        settings: &[u8],
    ) {
        discard(&self.stamp);
        let started = SystemTime::now();
        eprintln!("nvcc {}", self.source.display());
        let status = Command::new(nvcc)
            .envs(host_env.iter().map(|(k, v)| (k, v)))
            .args(flags)
            .args(["-MD", "-MT", "cubin", "-MF"])
            .arg(&self.deps)
            .arg("-o")
            .arg(&self.cubin)
            .arg(&self.source)
            .status()
            .expect("run nvcc");
        assert!(status.success(), "nvcc failed on {}", self.source.display());

        let deps = read_dependencies(&self.deps).expect("read nvcc dependencies");
        let stamp = fingerprint(settings, &deps).expect("hash CUDA source and headers");
        for path in deps {
            assert!(
                fs::metadata(&path)
                    .and_then(|m| m.modified())
                    .expect("read CUDA dependency mtime")
                    < started,
                "{} changed while compiling {}; rerun the build",
                path.display(),
                self.source.display(),
            );
        }
        fs::write(&self.stamp, stamp).expect("record successful CUDA compilation");
    }
}

fn discard(path: &Path) {
    match fs::remove_file(path) {
        Ok(()) => {}
        Err(err) if err.kind() == io::ErrorKind::NotFound => {}
        Err(err) => panic!("removing {}: {err}", path.display()),
    }
}

fn fingerprint(settings: &[u8], deps: &[PathBuf]) -> io::Result<String> {
    let mut hash = Sha256::new();
    hash.update(settings);
    for path in deps {
        let bytes = fs::read(path).map_err(|err| {
            io::Error::new(err.kind(), format!("reading {}: {err}", path.display()))
        })?;
        hash.update(path.as_os_str().as_encoded_bytes());
        hash.update([0]);
        hash.update(Sha256::digest(bytes));
    }
    Ok(format!("{:x}", hash.finalize()))
}

/// Parses the single Make rule emitted by nvcc with `-MT cubin`.
fn read_dependencies(path: &Path) -> io::Result<Vec<PathBuf>> {
    let text = fs::read_to_string(path)?;
    let (_, rule) = text.split_once(':').ok_or(io::ErrorKind::InvalidData)?;
    let mut deps = Vec::new();
    let mut word = String::new();
    let mut chars = rule.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '\\' => {
                let next = chars.next().ok_or(io::ErrorKind::InvalidData)?;
                if next == '\r' {
                    let _ = chars.next_if_eq(&'\n');
                } else if next != '\n' {
                    word.push(next);
                }
            }
            '$' if chars.next_if_eq(&'$').is_some() => word.push('$'),
            ch if ch.is_whitespace() => {
                if !word.is_empty() {
                    deps.push(PathBuf::from(std::mem::take(&mut word)));
                }
            }
            ch => word.push(ch),
        }
    }
    if !word.is_empty() {
        deps.push(PathBuf::from(word));
    }
    if deps.is_empty() {
        return Err(io::ErrorKind::InvalidData.into());
    }
    Ok(deps)
}
