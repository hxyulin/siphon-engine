#!/usr/bin/env bash
# Manage a fast, zero-dependency, multi-threaded Rust HTTP/1.1 Range file server
# (`~/.local/bin/siphon-range-httpd`) on `hxyulin_talos` (`10.99.0.2:18088` default).
#
# Usage:
#   scripts/talos-model-server.sh start <remote_model_dir> [port]
#   scripts/talos-model-server.sh stop [port]
#   scripts/talos-model-server.sh status [port]
#
# Environment overrides:
#   TALOS_HOST=hxyulin_talos   SSH host alias
#   TALOS_IP=10.99.0.2         Advertised LAN/direct-link IP
#   TALOS_BIND=0.0.0.0         Bind interface on Talos
set -euo pipefail

TALOS_HOST="${TALOS_HOST:-hxyulin_talos}"
TALOS_IP="${TALOS_IP:-10.99.0.2}"
TALOS_BIND="${TALOS_BIND:-0.0.0.0}"
DEFAULT_PORT=18088

usage() {
    sed -n '2,13p' "$0" >&2
    exit 2
}

if [ $# -lt 1 ]; then
    usage
fi

cmd=$1
shift

validate_port() {
    local p=$1
    if ! [[ "$p" =~ ^[0-9]+$ ]] || [ "$p" -lt 1 ] || [ "$p" -gt 65535 ]; then
        echo "invalid port: $p" >&2
        exit 2
    fi
}

case "$cmd" in
    start)
        if [ $# -lt 1 ] || [ $# -gt 2 ]; then
            usage
        fi
        model_dir=$1
        port="${2:-$DEFAULT_PORT}"
        validate_port "$port"

        # Standalone ~135-line HTTP/1.1 Range server (zero external crates, compiles in ~1s).
        read -r -d '' RUST_SRC <<'RUST_EOF' || true
use std::env;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::thread;

const CHUNK_BYTES: usize = 4 * 1024 * 1024;

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(hi), Some(lo)) = (hex(bytes[i + 1]), hex(bytes[i + 2])) {
                out.push((hi << 4) | lo);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn resolve_safe_path(root: &Path, raw_target: &str) -> Option<PathBuf> {
    let path_only = raw_target.split('?').next().unwrap_or("");
    let decoded = percent_decode(path_only);
    let rel = decoded.trim_start_matches('/');
    if rel.is_empty() {
        return None;
    }
    let mut clean = PathBuf::new();
    for comp in Path::new(rel).components() {
        match comp {
            Component::Normal(p) => clean.push(p),
            Component::CurDir => {}
            _ => return None,
        }
    }
    let cand = root.join(clean).canonicalize().ok()?;
    if cand.starts_with(root) && cand.is_file() {
        Some(cand)
    } else {
        None
    }
}

fn parse_range(hdr: &str, total: u64) -> Option<Result<(u64, u64), ()>> {
    let spec = hdr.trim().strip_prefix("bytes=")?;
    let first = spec.split(',').next()?.trim();
    let (a, b) = first.split_once('-')?;
    if total == 0 {
        return Some(Err(()));
    }
    if a.is_empty() {
        let suffix: u64 = b.parse().ok()?;
        if suffix == 0 {
            return Some(Err(()));
        }
        let start = total.saturating_sub(suffix);
        return Some(Ok((start, total - 1)));
    }
    let start: u64 = a.parse().ok()?;
    if start >= total {
        return Some(Err(()));
    }
    let end = if b.is_empty() {
        total - 1
    } else {
        let e: u64 = b.parse().ok()?;
        if e < start {
            return Some(Err(()));
        }
        e.min(total - 1)
    };
    Some(Ok((start, end)))
}

fn write_simple(w: &mut TcpStream, status: &str, extra: &str, keep_alive: bool) -> io::Result<()> {
    let conn = if keep_alive { "keep-alive" } else { "close" };
    write!(
        w,
        "HTTP/1.1 {status}\r\n{extra}Content-Length: 0\r\nConnection: {conn}\r\n\r\n"
    )?;
    w.flush()
}

fn handle_conn(stream: TcpStream, root: &Path) {
    let _ = stream.set_nodelay(true);
    let mut reader = BufReader::with_capacity(16 * 1024, stream);
    let mut line = String::new();
    let mut buf: Vec<u8> = Vec::new();

    loop {
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
        let req_line = line.trim_end_matches(&['\r', '\n'][..]).to_owned();
        if req_line.is_empty() {
            continue;
        }
        let mut parts = req_line.split_whitespace();
        let method = parts.next().unwrap_or("");
        let target = parts.next().unwrap_or("");
        let version = parts.next().unwrap_or("HTTP/1.1");

        let mut range_hdr: Option<String> = None;
        let mut keep_alive = version != "HTTP/1.0";
        loop {
            line.clear();
            match reader.read_line(&mut line) {
                Ok(0) | Err(_) => return,
                Ok(_) => {}
            }
            let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
            if trimmed.is_empty() {
                break;
            }
            if let Some((k, v)) = trimmed.split_once(':') {
                if k.eq_ignore_ascii_case("range") {
                    range_hdr = Some(v.trim().to_owned());
                } else if k.eq_ignore_ascii_case("connection") {
                    if v.to_ascii_lowercase().contains("close") {
                        keep_alive = false;
                    } else if v.to_ascii_lowercase().contains("keep-alive") {
                        keep_alive = true;
                    }
                }
            }
        }

        let is_head = method == "HEAD";
        if method != "GET" && !is_head {
            if write_simple(reader.get_mut(), "405 Method Not Allowed", "", keep_alive).is_err() {
                break;
            }
            if !keep_alive {
                break;
            }
            continue;
        }

        let Some(path) = resolve_safe_path(root, target) else {
            if write_simple(reader.get_mut(), "404 Not Found", "", keep_alive).is_err() {
                break;
            }
            if !keep_alive {
                break;
            }
            continue;
        };

        let Ok(mut file) = File::open(&path) else {
            if write_simple(reader.get_mut(), "404 Not Found", "", keep_alive).is_err() {
                break;
            }
            if !keep_alive {
                break;
            }
            continue;
        };
        let Ok(meta) = file.metadata() else {
            break;
        };
        let total = meta.len();
        let conn = if keep_alive { "keep-alive" } else { "close" };

        let (start, len, partial) = match range_hdr.as_deref().and_then(|h| parse_range(h, total)) {
            Some(Ok((s, e))) => (s, e - s + 1, true),
            Some(Err(())) => {
                let extra = format!("Content-Range: bytes */{total}\r\n");
                if write_simple(reader.get_mut(), "416 Range Not Satisfiable", &extra, keep_alive)
                    .is_err()
                {
                    break;
                }
                if !keep_alive {
                    break;
                }
                continue;
            }
            None => (0, total, false),
        };

        let w = reader.get_mut();
        let hdr_res = if partial {
            let end = start + len - 1;
            write!(
                w,
                "HTTP/1.1 206 Partial Content\r\nAccept-Ranges: bytes\r\nContent-Range: bytes {start}-{end}/{total}\r\nContent-Length: {len}\r\nConnection: {conn}\r\n\r\n"
            )
        } else {
            write!(
                w,
                "HTTP/1.1 200 OK\r\nAccept-Ranges: bytes\r\nContent-Length: {len}\r\nConnection: {conn}\r\n\r\n"
            )
        };
        if hdr_res.is_err() {
            break;
        }

        if !is_head && len > 0 {
            if start > 0 && file.seek(SeekFrom::Start(start)).is_err() {
                break;
            }
            let target_cap = (len as usize).min(CHUNK_BYTES);
            if buf.len() < target_cap {
                buf.resize(target_cap, 0);
            }
            let mut rem = len;
            while rem > 0 {
                let want = (rem as usize).min(buf.len());
                match file.read(&mut buf[..want]) {
                    Ok(0) | Err(_) => return,
                    Ok(n) => {
                        if w.write_all(&buf[..n]).is_err() {
                            return;
                        }
                        rem -= n as u64;
                    }
                }
            }
        }
        if w.flush().is_err() || !keep_alive {
            break;
        }
    }
}

fn main() {
    let mut args = env::args().skip(1);
    let root_arg = args.next().expect("usage: siphon-range-httpd <dir> <bind_addr>");
    let bind_arg = args.next().unwrap_or_else(|| "0.0.0.0:18088".to_owned());
    let root = Arc::new(
        fs::canonicalize(&root_arg)
            .unwrap_or_else(|e| panic!("failed to canonicalize {root_arg}: {e}")),
    );
    let listener = TcpListener::bind(&bind_arg)
        .unwrap_or_else(|e| panic!("failed to bind {bind_arg}: {e}"));
    eprintln!(
        "siphon-range-httpd listening on http://{bind_arg} serving {}",
        root.display()
    );
    for conn in listener.incoming() {
        if let Ok(stream) = conn {
            let root_cl = Arc::clone(&root);
            thread::spawn(move || handle_conn(stream, &root_cl));
        }
    }
}
RUST_EOF

        q_model_dir=$(printf '%q' "$model_dir")
        q_bind=$(printf '%q' "$TALOS_BIND")
        q_ip=$(printf '%q' "$TALOS_IP")
        src_b64=$(printf '%s\n' "$RUST_SRC" | base64 | tr -d '\n')

        # shellcheck disable=SC2087
        ssh -o BatchMode=yes "$TALOS_HOST" 'bash -s' <<EOF
set -euo pipefail
export PATH="\$HOME/.pixi/bin:\$HOME/.cargo/bin:\$PATH"

model_dir=$q_model_dir
port=$port
bind=$q_bind
ip=$q_ip

if [ ! -d "\$model_dir" ]; then
    echo "remote model directory does not exist: \$model_dir" >&2
    exit 1
fi

bin="\$HOME/.local/bin/siphon-range-httpd"
share="\$HOME/.local/share/siphon-range-httpd"
src="\$share/main.rs"
hash_file="\$share/main.sha256"
pid_file="/tmp/siphon-range-httpd-\${port}.pid"
meta_file="/tmp/siphon-range-httpd-\${port}.meta"
log_file="/tmp/siphon-range-httpd-\${port}.log"

mkdir -p "\$HOME/.local/bin" "\$share"
tmp_src="\$share/main.rs.tmp.\$\$"
printf '%s' '$src_b64' | base64 -d > "\$tmp_src"
want_hash=\$( (echo "edition=2021"; cat "\$tmp_src") | sha256sum | awk '{print \$1}')
have_hash=\$(cat "\$hash_file" 2>/dev/null || true)

if [ ! -x "\$bin" ] || [ "\$want_hash" != "\$have_hash" ]; then
    mv -f "\$tmp_src" "\$src"
    echo "[talos-model-server] compiling \$bin with rustc --edition=2021 -O ..."
    rustc --edition=2021 -O "\$src" -o "\$bin.tmp.\$\$"
    mv -f "\$bin.tmp.\$\$" "\$bin"
    printf '%s\n' "\$want_hash" > "\$hash_file"
else
    rm -f "\$tmp_src"
fi

if [ -f "\$pid_file" ]; then
    old_pid=\$(cat "\$pid_file" 2>/dev/null || true)
    if [ -n "\$old_pid" ] && kill -0 "\$old_pid" 2>/dev/null; then
        echo "[talos-model-server] stopping existing server on port \$port (pid \$old_pid)"
        kill "\$old_pid" 2>/dev/null || true
        for _ in 1 2 3 4 5 6 7 8 9 10; do
            kill -0 "\$old_pid" 2>/dev/null || break
            sleep 0.1
        done
        kill -9 "\$old_pid" 2>/dev/null || true
    fi
    rm -f "\$pid_file" "\$meta_file"
fi

nohup "\$bin" "\$model_dir" "\${bind}:\${port}" </dev/null >"\$log_file" 2>&1 &
new_pid=\$!
printf '%s\n' "\$new_pid" > "\$pid_file"
printf '%s\n' "\$model_dir" > "\$meta_file"

ready=0
for _ in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do
    if ! kill -0 "\$new_pid" 2>/dev/null; then
        echo "[talos-model-server] server exited prematurely:" >&2
        cat "\$log_file" >&2 || true
        rm -f "\$pid_file" "\$meta_file"
        exit 1
    fi
    if grep -q "listening on" "\$log_file" 2>/dev/null; then
        ready=1
        break
    fi
    sleep 0.1
done

if [ "\$ready" -ne 1 ]; then
    echo "[talos-model-server] timed out waiting for listener; log:" >&2
    cat "\$log_file" >&2 || true
    exit 1
fi

echo "[talos-model-server] started pid=\$new_pid url=http://\${ip}:\${port} dir=\$model_dir"
EOF
        ;;

    stop)
        if [ $# -gt 1 ]; then
            usage
        fi
        port="${1:-$DEFAULT_PORT}"
        validate_port "$port"

        # shellcheck disable=SC2087
        ssh -o BatchMode=yes "$TALOS_HOST" 'bash -s' <<EOF
set -euo pipefail
port=$port
pid_file="/tmp/siphon-range-httpd-\${port}.pid"
meta_file="/tmp/siphon-range-httpd-\${port}.meta"

if [ ! -f "\$pid_file" ]; then
    echo "[talos-model-server] not running on port \$port (no pid file)"
    exit 0
fi

pid=\$(cat "\$pid_file" 2>/dev/null || true)
if [ -n "\$pid" ] && kill -0 "\$pid" 2>/dev/null; then
    kill "\$pid" 2>/dev/null || true
    for _ in 1 2 3 4 5 6 7 8 9 10; do
        kill -0 "\$pid" 2>/dev/null || break
        sleep 0.1
    done
    if kill -0 "\$pid" 2>/dev/null; then
        kill -9 "\$pid" 2>/dev/null || true
    fi
    echo "[talos-model-server] stopped port \$port (pid \$pid)"
else
    echo "[talos-model-server] cleaned stale pid file for port \$port"
fi
rm -f "\$pid_file" "\$meta_file"
EOF
        ;;

    status)
        if [ $# -gt 1 ]; then
            usage
        fi
        port="${1:-$DEFAULT_PORT}"
        validate_port "$port"
        q_ip=$(printf '%q' "$TALOS_IP")

        # shellcheck disable=SC2087
        ssh -o BatchMode=yes "$TALOS_HOST" 'bash -s' <<EOF
set -euo pipefail
port=$port
ip=$q_ip
pid_file="/tmp/siphon-range-httpd-\${port}.pid"
meta_file="/tmp/siphon-range-httpd-\${port}.meta"
log_file="/tmp/siphon-range-httpd-\${port}.log"

if [ -f "\$pid_file" ]; then
    pid=\$(cat "\$pid_file" 2>/dev/null || true)
    if [ -n "\$pid" ] && kill -0 "\$pid" 2>/dev/null; then
        dir=\$(cat "\$meta_file" 2>/dev/null || echo unknown)
        echo "[talos-model-server] running pid=\$pid url=http://\${ip}:\${port} dir=\$dir"
        if [ -f "\$log_file" ]; then
            tail -n 3 "\$log_file"
        fi
        exit 0
    fi
fi
echo "[talos-model-server] stopped (port \$port)"
exit 1
EOF
        ;;

    -h|--help)
        sed -n '2,13p' "$0"
        exit 0
        ;;

    *)
        echo "unknown command: $cmd" >&2
        usage
        ;;
esac
