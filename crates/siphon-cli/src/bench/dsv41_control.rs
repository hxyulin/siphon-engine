//! Unix domain socket control plane for DeepSeek-V4.1 benchmark sessions (`--control-sock`).

use std::{path::Path, time::Instant};

#[cfg(not(unix))]
use anyhow::bail;
use anyhow::{Context as _, Result, ensure};

use super::dsv41_runner::{format_pipespec_suffix, resolve_dsv41_spec_options};

pub(super) enum Dsv41ControlBackend {
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    Cuda(Box<siphon_runtime::dsv41::Dsv41CudaSpecSession>),
    #[cfg(target_os = "macos")]
    Metal(Box<siphon_runtime::dsv41::Dsv41MetalSpecSession>),
    Cpu(Box<siphon_runtime::dsv41::Dsv41SpecSession>),
}

impl Dsv41ControlBackend {
    fn mem_summary(&self) -> String {
        let base = match self {
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            Self::Cuda(s) => {
                let mut m = s.mem_stats().format_summary();
                if let Some(hs) = s.hybrid_moe_stats() {
                    m.push_str(" | ");
                    m.push_str(&hs.format_summary());
                }
                m
            }
            #[cfg(target_os = "macos")]
            Self::Metal(s) => s.mem_stats().format_summary(),
            Self::Cpu(_) => "[dsv41-mem] backend=cpu".to_owned(),
        };
        let proc_info = read_proc_meminfo_summary();
        if proc_info.is_empty() {
            base
        } else {
            format!("{base} | {proc_info}")
        }
    }

    fn reload(
        &mut self,
        local_jit_dir: Option<&Path>,
        remote_jit_dir: Option<&str>,
    ) -> Result<(f64, Option<f64>)> {
        match self {
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            Self::Cuda(s) => s.reload_all_kernels(local_jit_dir, remote_jit_dir),
            #[cfg(target_os = "macos")]
            Self::Metal(_) => {
                let _ = (local_jit_dir, remote_jit_dir);
                Ok((0.0, None))
            }
            Self::Cpu(s) => {
                let _ = local_jit_dir;
                let remote_ms = if let Some(client) = s.stage0_client_mut() {
                    Some(client.reload_kernels(remote_jit_dir)?)
                } else {
                    None
                };
                Ok((0.0, remote_ms))
            }
        }
    }

    fn pipespec_enabled(&self) -> bool {
        match self {
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            Self::Cuda(s) => s.pipespec_enabled(),
            #[cfg(target_os = "macos")]
            Self::Metal(_) => false,
            Self::Cpu(s) => s.pipespec_enabled(),
        }
    }

    fn set_pipespec_enabled(&mut self, enabled: bool) {
        match self {
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            Self::Cuda(s) => s.set_pipespec_enabled(enabled),
            #[cfg(target_os = "macos")]
            Self::Metal(_) => {
                let _ = enabled;
            }
            Self::Cpu(s) => s.set_pipespec_enabled(enabled),
        }
    }

    fn run_bench(
        &mut self,
        mode: siphon_runtime::dsv41::Dsv41SpecMode,
        policy: siphon_runtime::dsv41::Dsv41VerifyPolicy,
        pipespec_override: Option<bool>,
        steps: usize,
        prompt_ids: &[u32],
        stop_eos: Option<u32>,
    ) -> Result<(f64, f64, Vec<u32>, siphon_runtime::dsv41::Dsv41SpecStats)> {
        ensure!(steps > 0, "steps must be > 0");
        ensure!(!prompt_ids.is_empty(), "prompt must be non-empty");
        let prev_pipespec = self.pipespec_enabled();
        if let Some(en) = pipespec_override {
            self.set_pipespec_enabled(en);
        }
        let res = match self {
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            Self::Cuda(s) => (|| -> Result<_> {
                s.set_mode(mode)?;
                s.set_verify_policy(policy);
                let t_pre = Instant::now();
                let first = s.prefill(prompt_ids)?;
                let pre_dt = t_pre.elapsed().as_secs_f64();
                let mut generated = vec![first];
                let t_dec = Instant::now();
                if stop_eos != Some(first) {
                    while generated.len() < steps {
                        let chunk = s.step_round(steps - generated.len())?;
                        if let Some(eos) = stop_eos
                            && let Some(pos) = chunk.iter().position(|&t| t == eos)
                        {
                            generated.extend_from_slice(&chunk[..=pos]);
                            break;
                        }
                        generated.extend_from_slice(&chunk);
                    }
                }
                generated.truncate(steps);
                let dec_dt = t_dec.elapsed().as_secs_f64();
                Ok((pre_dt, dec_dt, generated, s.stats()))
            })(),
            #[cfg(target_os = "macos")]
            Self::Metal(s) => (|| -> Result<_> {
                s.set_mode(mode)?;
                s.set_verify_policy(policy);
                let t_pre = Instant::now();
                let first = s.prefill(prompt_ids)?;
                let pre_dt = t_pre.elapsed().as_secs_f64();
                let mut generated = vec![first];
                let t_dec = Instant::now();
                if stop_eos != Some(first) {
                    while generated.len() < steps {
                        let chunk = s.step_round(steps - generated.len())?;
                        if let Some(eos) = stop_eos
                            && let Some(pos) = chunk.iter().position(|&t| t == eos)
                        {
                            generated.extend_from_slice(&chunk[..=pos]);
                            break;
                        }
                        generated.extend_from_slice(&chunk);
                    }
                }
                generated.truncate(steps);
                let dec_dt = t_dec.elapsed().as_secs_f64();
                Ok((pre_dt, dec_dt, generated, s.stats()))
            })(),
            Self::Cpu(s) => (|| -> Result<_> {
                s.set_mode(mode)?;
                s.set_verify_policy(policy);
                let t_pre = Instant::now();
                let first = s.prefill(prompt_ids)?;
                let pre_dt = t_pre.elapsed().as_secs_f64();
                let mut generated = vec![first];
                let t_dec = Instant::now();
                if stop_eos != Some(first) {
                    while generated.len() < steps {
                        let chunk = s.step_round(steps - generated.len())?;
                        if let Some(eos) = stop_eos
                            && let Some(pos) = chunk.iter().position(|&t| t == eos)
                        {
                            generated.extend_from_slice(&chunk[..=pos]);
                            break;
                        }
                        generated.extend_from_slice(&chunk);
                    }
                }
                generated.truncate(steps);
                let dec_dt = t_dec.elapsed().as_secs_f64();
                Ok((pre_dt, dec_dt, generated, s.stats()))
            })(),
        };
        if pipespec_override.is_some() {
            self.set_pipespec_enabled(prev_pipespec);
        }
        res
    }
}

fn read_proc_meminfo_summary() -> String {
    #[cfg(target_os = "linux")]
    {
        const KIB_PER_GIB: f64 = 1024.0 * 1024.0;
        let mut parts = Vec::new();
        if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
            let mut total_kib = None;
            let mut avail_kib = None;
            let mut cached_kib = None;
            for line in text.lines() {
                let mut it = line.split_whitespace();
                let Some(key) = it.next() else {
                    continue;
                };
                let val = it.next().and_then(|s| s.parse::<u64>().ok());
                match key {
                    "MemTotal:" => total_kib = val,
                    "MemAvailable:" => avail_kib = val,
                    "Cached:" => cached_kib = val,
                    _ => {}
                }
            }
            if let (Some(tot), Some(avail)) = (total_kib, avail_kib) {
                let used = tot.saturating_sub(avail);
                parts.push(format!(
                    "RAM used={:.2}/{:.2} GiB avail={:.2} GiB",
                    used as f64 / KIB_PER_GIB,
                    tot as f64 / KIB_PER_GIB,
                    avail as f64 / KIB_PER_GIB
                ));
            }
            if let Some(c) = cached_kib {
                parts.push(format!("Cached={:.2} GiB", c as f64 / KIB_PER_GIB));
            }
        }
        if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
            for line in status.lines() {
                if let Some(rest) = line.strip_prefix("VmRSS:")
                    && let Some(kib) = rest
                        .split_whitespace()
                        .next()
                        .and_then(|s| s.parse::<u64>().ok())
                {
                    parts.push(format!("VmRSS={:.2} GiB", kib as f64 / (1024.0 * 1024.0)));
                    break;
                }
            }
        }
        parts.join(" ")
    }
    #[cfg(not(target_os = "linux"))]
    {
        String::new()
    }
}

fn prompt_has_leading_bos_marker(text: &str) -> bool {
    const BOS_MARKERS: [&str; 3] = ["<｜begin▁of▁sentence｜>", "<s>", "<|begin_of_text|>"];
    BOS_MARKERS.iter().any(|marker| text.starts_with(marker))
}

pub(super) fn encode_dsv41_prompt_text(
    text: &str,
    tok: &tokenizers::Tokenizer,
    bos_token_id: u32,
) -> Result<Vec<u32>> {
    let add_special_tokens = !prompt_has_leading_bos_marker(text);
    let enc = tok
        .encode(text, add_special_tokens)
        .map_err(|e| anyhow::anyhow!("encoding prompt: {e}"))?;
    let mut ids = enc.get_ids().to_vec();
    if add_special_tokens && ids.len() >= 2 && ids[0] == bos_token_id && ids[1] == bos_token_id {
        ids.remove(0);
    }
    Ok(if ids.is_empty() {
        vec![bos_token_id]
    } else {
        ids
    })
}

fn parse_control_prompt(
    raw_prompt: &str,
    tokenizer: Option<&tokenizers::Tokenizer>,
    default_prompt: &[u32],
    bos_token_id: u32,
) -> Result<Vec<u32>> {
    let trimmed = raw_prompt.trim();
    if trimmed.is_empty() {
        return Ok(default_prompt.to_vec());
    }
    if let Some(csv) = trimmed.strip_prefix("tokens:") {
        let ids: Vec<u32> = csv
            .split(',')
            .filter(|s| !s.trim().is_empty())
            .map(|s| {
                s.trim()
                    .parse::<u32>()
                    .with_context(|| format!("invalid token id `{s}`"))
            })
            .collect::<Result<_>>()?;
        ensure!(!ids.is_empty(), "empty token list after `tokens:`");
        return Ok(ids);
    }
    let decoded_json: Option<String> = if let Some(json_payload) = trimmed.strip_prefix("json:") {
        let s: String = serde_json::from_str(json_payload.trim())
            .context("parsing JSON-escaped string after `json:`")?;
        Some(s)
    } else {
        None
    };
    let text = decoded_json.as_deref().unwrap_or(trimmed);
    if let Some(tok) = tokenizer {
        return encode_dsv41_prompt_text(text, tok, bos_token_id);
    }
    // Fallback when no `tokenizer.json` exists: accept comma/whitespace-separated integer IDs.
    let ids: Result<Vec<u32>, _> = text
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|s| !s.is_empty())
        .map(str::parse::<u32>)
        .collect();
    ids.with_context(|| {
        format!("no tokenizer.json in model_dir and prompt `{trimmed}` is not integer token IDs")
    })
}

fn parse_optional_dir_arg(raw: Option<&str>) -> Option<&str> {
    raw.map(str::trim)
        .filter(|s| !s.is_empty() && *s != "-" && !s.eq_ignore_ascii_case("default"))
}

#[cfg(unix)]
#[expect(
    clippy::too_many_lines,
    reason = "persistent Unix domain control socket command dispatcher (`ping`, `mem`, `reload`, `bench`, `quit`)"
)]
pub(super) fn serve_dsv41_control_sock(
    sock_path: &Path,
    mut backend: Dsv41ControlBackend,
    tokenizer: Option<&tokenizers::Tokenizer>,
    default_prompt: &[u32],
    has_dfly2: bool,
    has_dspark: bool,
    bos_token_id: u32,
) -> Result<()> {
    use std::io::{BufRead as _, BufReader, Write as _};
    use std::os::unix::net::UnixListener;

    struct SockCleanup(std::path::PathBuf);
    impl Drop for SockCleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    if sock_path.exists() {
        let _ = std::fs::remove_file(sock_path);
    }
    if let Some(parent) = sock_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let listener = UnixListener::bind(sock_path)
        .with_context(|| format!("binding control socket {}", sock_path.display()))?;
    let _cleanup = SockCleanup(sock_path.to_path_buf());
    eprintln!(
        "[dsv41-control] listening on {} (commands: ping | mem | pipespec [on|off|1|0] | reload [local_jit_dir] [remote_jit_dir] | bench <mode[:pipespec]> <steps> <prompt...> | quit)",
        sock_path.display()
    );

    for incoming in listener.incoming() {
        let stream = match incoming {
            Ok(s) => s,
            Err(err) => {
                eprintln!("[dsv41-control] accept error: {err}");
                continue;
            }
        };
        let mut writer = stream.try_clone()?;
        let reader = BufReader::new(stream);
        let mut should_quit = false;

        for line_res in reader.lines() {
            let Ok(line) = line_res else {
                break;
            };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let (cmd, rest) = match trimmed.split_once(char::is_whitespace) {
                Some((c, r)) => (c, r.trim()),
                None => (trimmed, ""),
            };
            let reply = match cmd {
                "ping" => "OK pong".to_owned(),
                "mem" => {
                    let summary = backend.mem_summary();
                    eprintln!("{summary}");
                    format!("OK {summary}")
                }
                "pipespec" => {
                    let arg = rest.trim().to_ascii_lowercase();
                    match arg.as_str() {
                        "" | "status" => {
                            format!(
                                "OK pipespec={}",
                                if backend.pipespec_enabled() {
                                    "on"
                                } else {
                                    "off"
                                }
                            )
                        }
                        "1" | "on" | "true" | "yes" => {
                            backend.set_pipespec_enabled(true);
                            "OK pipespec=on".to_owned()
                        }
                        "0" | "off" | "false" | "no" => {
                            backend.set_pipespec_enabled(false);
                            "OK pipespec=off".to_owned()
                        }
                        other => {
                            format!(
                                "ERR invalid pipespec value `{other}` (expected on|off|1|0|status)"
                            )
                        }
                    }
                }
                "reload" => {
                    let mut parts = rest.split_whitespace();
                    let local_arg = parse_optional_dir_arg(parts.next());
                    let remote_arg = parse_optional_dir_arg(parts.next());
                    let t0 = Instant::now();
                    match backend.reload(local_arg.map(Path::new), remote_arg) {
                        Ok((local_ms, Some(remote_ms))) => {
                            let total_ms = t0.elapsed().as_secs_f64() * 1e3;
                            let msg = format!(
                                "OK reloaded in {total_ms:.1} ms (local={local_ms:.1} ms, stage0={remote_ms:.1} ms)"
                            );
                            eprintln!("[dsv41-control] {msg}");
                            msg
                        }
                        Ok((local_ms, None)) => {
                            let msg = format!("OK reloaded in {local_ms:.1} ms");
                            eprintln!("[dsv41-control] {msg}");
                            msg
                        }
                        Err(err) => format!("ERR {err:#}"),
                    }
                }
                "bench" | "gen" => {
                    let stop_eos = if cmd == "gen" {
                        Some(
                            tokenizer
                                .and_then(|t| t.token_to_id("<｜end▁of▁sentence｜>"))
                                .unwrap_or(1),
                        )
                    } else {
                        None
                    };
                    let res = (|| -> Result<String> {
                        let mut parts = rest.splitn(3, char::is_whitespace);
                        let mode_raw = parts.next().filter(|s| !s.is_empty()).ok_or_else(|| {
                            anyhow::anyhow!("usage: {cmd} <mode> <steps> <prompt...>")
                        })?;
                        let steps_raw =
                            parts.next().filter(|s| !s.is_empty()).ok_or_else(|| {
                                anyhow::anyhow!("usage: {cmd} <mode> <steps> <prompt...>")
                            })?;
                        let prompt_raw = parts.next().unwrap_or("");
                        let steps: usize = steps_raw
                            .parse()
                            .with_context(|| format!("invalid steps `{steps_raw}`"))?;
                        let (mode, policy, pipespec_override) =
                            resolve_dsv41_spec_options(mode_raw, has_dfly2, has_dspark)?;
                        let ids = parse_control_prompt(
                            prompt_raw,
                            tokenizer,
                            default_prompt,
                            bos_token_id,
                        )?;
                        let (pre_dt, dec_dt, generated, st) = backend.run_bench(
                            mode,
                            policy,
                            pipespec_override,
                            steps,
                            &ids,
                            stop_eos,
                        )?;
                        let dec_toks = generated.len().saturating_sub(1);
                        let decoded = if let Some(tok) = tokenizer {
                            tok.decode(&generated, false)
                                .unwrap_or_else(|_| format!("{generated:?}"))
                        } else {
                            format!("{generated:?}")
                        };
                        let escaped = serde_json::to_string(&decoded)
                            .unwrap_or_else(|_| format!("{decoded:?}"));
                        let ps_note = format_pipespec_suffix(&st);
                        let extra = format!(
                            " | policy={policy:?} | bursts={} | tree={}/{}{ps_note}",
                            st.lookup_bursts, st.tree_hits, st.tree_branches
                        );
                        Ok(format!(
                            "OK ({mode:?}) | Prefill: {} tok in {pre_dt:.3}s ({:.1} tok/s) | Decode: {dec_toks} tok in {dec_dt:.3}s ({:.2} tok/s) | rounds={} | accept={}/{} ({:.2} tok/round) | timing: {}{extra} | output={escaped}",
                            ids.len(),
                            ids.len() as f64 / pre_dt.max(1e-9),
                            dec_toks as f64 / dec_dt.max(1e-9),
                            st.rounds,
                            st.accepted,
                            st.drafted,
                            st.avg_accept_len(),
                            st.format_timing(),
                        ))
                    })();
                    match res {
                        Ok(msg) => msg,
                        Err(err) => format!("ERR {err:#}"),
                    }
                }
                "quit" => {
                    should_quit = true;
                    "OK bye".to_owned()
                }
                other => {
                    format!(
                        "ERR unknown command `{other}` (expected ping|mem|pipespec|reload|bench|quit)"
                    )
                }
            };
            if writeln!(writer, "{reply}").is_err() || writer.flush().is_err() {
                break;
            }
            if should_quit {
                break;
            }
        }
        if should_quit {
            break;
        }
    }
    eprintln!("[dsv41-control] shutting down cleanly");
    Ok(())
}

#[cfg(not(unix))]
pub(super) fn serve_dsv41_control_sock(
    _sock_path: &Path,
    _backend: Dsv41ControlBackend,
    _tokenizer: Option<&tokenizers::Tokenizer>,
    _default_prompt: &[u32],
    _has_dfly2: bool,
    _has_dspark: bool,
    _bos_token_id: u32,
) -> Result<()> {
    bail!("--control-sock requires a Unix domain socket (Linux/macOS)")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_dsv41_tokenizer() -> tokenizers::Tokenizer {
        let json = r#"{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 0, "content": "<｜begin▁of▁sentence｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 1, "content": "<s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 2, "content": "<|begin_of_text|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": null,
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
            "post_processor": {
                "type": "TemplateProcessing",
                "single": [
                    {"SpecialToken": {"id": "<｜begin▁of▁sentence｜>", "type_id": 0}},
                    {"Sequence": {"id": "A", "type_id": 0}}
                ],
                "pair": [
                    {"SpecialToken": {"id": "<｜begin▁of▁sentence｜>", "type_id": 0}},
                    {"Sequence": {"id": "A", "type_id": 0}},
                    {"Sequence": {"id": "B", "type_id": 0}}
                ],
                "special_tokens": {
                    "<｜begin▁of▁sentence｜>": {"id": "<｜begin▁of▁sentence｜>", "ids": [0], "tokens": ["<｜begin▁of▁sentence｜>"]}
                }
            },
            "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
            "model": {
                "type": "BPE",
                "vocab": {
                    "<｜begin▁of▁sentence｜>": 0,
                    "<s>": 1,
                    "<|begin_of_text|>": 2,
                    "h": 3,
                    "i": 4,
                    "Ċ": 5,
                    "ĉ": 6,
                    "a": 7,
                    "b": 8
                },
                "merges": []
            }
        }"#;
        tokenizers::Tokenizer::from_bytes(json.as_bytes()).expect("valid synthetic tokenizer")
    }

    #[test]
    fn control_prompt_prevents_double_bos_and_decodes_json_multiline() {
        let tok = synthetic_dsv41_tokenizer();
        let default_prompt = [0u32, 3, 4];

        // 1. Plain prompt gets a single prepended BOS.
        let plain = parse_control_prompt("hi", Some(&tok), &default_prompt, 0).unwrap();
        assert_eq!(plain, vec![0, 3, 4]);

        // 2. Explicit DeepSeek BOS marker must NOT produce double BOS `[0, 0, ...]`.
        let with_ds_bos =
            parse_control_prompt("<｜begin▁of▁sentence｜>hi", Some(&tok), &default_prompt, 0)
                .unwrap();
        assert_eq!(with_ds_bos, vec![0, 3, 4]);
        assert_ne!(&with_ds_bos[..2], &[0, 0]);

        // 3. `<s>` and `<|begin_of_text|>` also pass `add_special_tokens = false`.
        let with_s = parse_control_prompt("<s>hi", Some(&tok), &default_prompt, 0).unwrap();
        assert_eq!(with_s, vec![1, 3, 4]);
        let with_bot =
            parse_control_prompt("<|begin_of_text|>hi", Some(&tok), &default_prompt, 0).unwrap();
        assert_eq!(with_bot, vec![2, 3, 4]);

        // 4. `json:` unescapes `\n` (ByteLevel `Ċ` = id 5) and `\t` (`ĉ` = id 6) cleanly
        //    and avoids double-BOS when the decoded string starts with the BOS marker.
        let json_with_bos = parse_control_prompt(
            r#"json:"<｜begin▁of▁sentence｜>a\n\tb""#,
            Some(&tok),
            &default_prompt,
            0,
        )
        .unwrap();
        assert_eq!(json_with_bos, vec![0, 7, 5, 6, 8]);

        let json_plain =
            parse_control_prompt(r#"json:"a\n\tb""#, Some(&tok), &default_prompt, 0).unwrap();
        assert_eq!(json_plain, vec![0, 7, 5, 6, 8]);

        // 5. Invalid JSON after `json:` returns an error; `tokens:` continues working.
        assert!(
            parse_control_prompt("json:{not-a-string}", Some(&tok), &default_prompt, 0).is_err()
        );
        let raw_toks =
            parse_control_prompt("tokens:0,7,8", Some(&tok), &default_prompt, 0).unwrap();
        assert_eq!(raw_toks, vec![0, 7, 8]);
    }

    #[test]
    fn resolve_dsv41_spec_options_parses_pipespec_and_relaxed_suffixes() {
        use siphon_runtime::dsv41::{Dsv41SpecMode, Dsv41VerifyPolicy};

        let (m, p, ps) = resolve_dsv41_spec_options("dspark+lookup:pipespec", false, true).unwrap();
        assert_eq!(m, Dsv41SpecMode::DSparkWithLookup);
        assert_eq!(p, Dsv41VerifyPolicy::Exact);
        assert_eq!(ps, Some(true));

        let (m, p, ps) =
            resolve_dsv41_spec_options("dspark+lookup:nopipespec:relaxed=0.6", false, true)
                .unwrap();
        assert_eq!(m, Dsv41SpecMode::DSparkWithLookup);
        assert_eq!(
            p,
            Dsv41VerifyPolicy::Relaxed {
                alpha: 0.6,
                min_prob: 0.05
            }
        );
        assert_eq!(ps, Some(false));

        let (m, p, ps) = resolve_dsv41_spec_options("lookup", false, true).unwrap();
        assert_eq!(m, Dsv41SpecMode::PromptLookup);
        assert_eq!(p, Dsv41VerifyPolicy::Exact);
        assert_eq!(ps, None);
    }
}
