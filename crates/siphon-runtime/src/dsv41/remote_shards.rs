//! Zero-disk HTTP/1.1 remote safetensors shard streaming client (`std::net::TcpStream`, zero
//! external dependencies).
//!
//! Enables loading multi-100 GB DeepSeek-V4.1 checkpoints over a local Thunderbolt 4 / 10GbE /
//! LAN link (e.g. `http://10.99.0.2:8899/`) directly into Unified Memory / `MetalBuffer`s with
//! **zero local SSD writes** and **zero duplicate host RAM buffers**.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result, bail, ensure};
use serde_json::{Map, Value};

/// Lightweight HTTP/1.1 client pointing at a remote model directory URL (`http://host:port/prefix`).
#[derive(Debug, Clone)]
pub struct RemoteHttpClient {
    host: String,
    port: u16,
    base_path: String,
}

impl RemoteHttpClient {
    /// Parses `http://host[:port][/prefix]` into a [`RemoteHttpClient`].
    /// Returns `None` for local filesystem paths.
    #[must_use]
    pub fn from_path(dir: &Path) -> Option<Self> {
        let raw = dir.to_str()?;
        let rest = raw.strip_prefix("http://")?;
        let (authority, path_part) = match rest.split_once('/') {
            Some((a, p)) => (a, p),
            None => (rest, ""),
        };
        if authority.is_empty() {
            return None;
        }
        let (host, port) = match authority.rsplit_once(':') {
            Some((h, p_str)) if !h.is_empty() => {
                let port = p_str.parse::<u16>().ok()?;
                (h.to_owned(), port)
            }
            _ => (authority.to_owned(), 80u16),
        };
        let trimmed = path_part.trim_matches('/');
        let base_path = if trimmed.is_empty() {
            String::new()
        } else {
            format!("/{trimmed}")
        };
        Some(Self {
            host,
            port,
            base_path,
        })
    }

    #[must_use]
    pub fn url_for(&self, rel: &str) -> String {
        let rel = rel.trim_start_matches('/');
        format!("http://{}:{}{}/{rel}", self.host, self.port, self.base_path)
    }

    fn request_path(&self, rel: &str) -> String {
        let rel = rel.trim_start_matches('/');
        format!("{}/{rel}", self.base_path)
    }

    fn connect(&self) -> Result<TcpStream> {
        let addr = format!("{}:{}", self.host, self.port);
        let stream = TcpStream::connect(&addr)
            .with_context(|| format!("connecting to remote model server at {addr}"))?;
        let _ = stream.set_nodelay(true);
        let _ = stream.set_read_timeout(Some(Duration::from_secs(120)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
        Ok(stream)
    }

    fn send_request(
        &self,
        method: &str,
        rel: &str,
        range: Option<(u64, u64)>,
    ) -> Result<(u16, Option<u64>, BufReader<TcpStream>)> {
        let mut stream = self.connect()?;
        let path = self.request_path(rel);
        let mut req = format!(
            "{method} {path} HTTP/1.1\r\nHost: {}:{}\r\nConnection: close\r\n",
            self.host, self.port
        );
        if let Some((start, end_incl)) = range {
            use std::fmt::Write as _;
            let _ = write!(req, "Range: bytes={start}-{end_incl}\r\n");
        }
        req.push_str("\r\n");
        stream
            .write_all(req.as_bytes())
            .with_context(|| format!("sending HTTP {method} {}", self.url_for(rel)))?;

        let mut reader = BufReader::with_capacity(256 * 1024, stream);
        let mut status_line = String::new();
        reader
            .read_line(&mut status_line)
            .with_context(|| format!("reading HTTP status for {}", self.url_for(rel)))?;
        let status: u16 = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "malformed HTTP status line `{}` for {}",
                    status_line.trim(),
                    self.url_for(rel)
                )
            })?;

        let mut content_length: Option<u64> = None;
        loop {
            let mut line = String::new();
            let n = reader.read_line(&mut line)?;
            if n == 0 || line == "\r\n" || line == "\n" {
                break;
            }
            if let Some((k, v)) = line.split_once(':')
                && k.trim().eq_ignore_ascii_case("content-length")
            {
                content_length = v.trim().parse::<u64>().ok();
            }
        }
        Ok((status, content_length, reader))
    }

    /// Fetches a small file (`config.json`, `tokenizer.json`, etc.), returning `Ok(None)` on 404.
    pub fn get_optional(&self, rel: &str) -> Result<Option<Vec<u8>>> {
        let (status, clen, mut reader) = self.send_request("GET", rel, None)?;
        if status == 404 {
            return Ok(None);
        }
        ensure!(
            status == 200,
            "HTTP GET {} returned status {status}",
            self.url_for(rel)
        );
        let mut buf = clen.map_or_else(Vec::new, |n| Vec::with_capacity(n as usize));
        reader
            .read_to_end(&mut buf)
            .with_context(|| format!("reading HTTP body for {}", self.url_for(rel)))?;
        Ok(Some(buf))
    }

    /// Queries `Content-Length` via HTTP `HEAD`.
    pub fn head_content_length(&self, rel: &str) -> Result<u64> {
        let (status, clen, _reader) = self.send_request("HEAD", rel, None)?;
        ensure!(
            status == 200,
            "HTTP HEAD {} returned status {status}",
            self.url_for(rel)
        );
        clen.ok_or_else(|| {
            anyhow::anyhow!("HTTP HEAD {} missing Content-Length", self.url_for(rel))
        })
    }

    /// Fetches exact byte range `[offset, offset + dst.len())` into `dst` using HTTP `Range`.
    pub fn get_range_into(&self, rel: &str, offset: u64, dst: &mut [u8]) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        let end_incl = offset + (dst.len() as u64) - 1;
        let (status, _clen, mut reader) =
            self.send_request("GET", rel, Some((offset, end_incl)))?;
        if status == 206 {
            let mut done = 0usize;
            while done < dst.len() {
                let end = (done + 4 * 1024 * 1024).min(dst.len());
                let n = reader.read(&mut dst[done..end]).with_context(|| {
                    format!(
                        "reading HTTP 206 range {offset}..={end_incl} for {}",
                        self.url_for(rel)
                    )
                })?;
                ensure!(
                    n > 0,
                    "unexpected EOF reading HTTP 206 range {offset}..={end_incl} for {}",
                    self.url_for(rel)
                );
                done += n;
            }
            return Ok(());
        }
        if status == 200 {
            // Fallback for servers that ignore `Range`: discard `offset` bytes and read `dst`.
            let mut skip = offset;
            let mut scratch = vec![0u8; 65536];
            while skip > 0 {
                let want = (skip as usize).min(scratch.len());
                let n = reader.read(&mut scratch[..want])?;
                ensure!(n > 0, "unexpected EOF skipping to offset {offset} on {rel}");
                skip -= n as u64;
            }
            reader.read_exact(dst)?;
            return Ok(());
        }
        bail!(
            "HTTP Range GET {} ({offset}..={end_incl}) returned status {status}",
            self.url_for(rel)
        );
    }

    /// Streams an entire remote shard directly into `dst` (e.g. a `MetalBuffer::as_bytes_mut()`),
    /// returning elapsed seconds and printing live transfer throughput.
    pub fn stream_full_into(&self, rel: &str, dst: &mut [u8]) -> Result<f64> {
        let t0 = Instant::now();
        let (status, clen, mut reader) = self.send_request("GET", rel, None)?;
        ensure!(
            status == 200,
            "HTTP GET {} returned status {status}",
            self.url_for(rel)
        );
        if let Some(len) = clen {
            ensure!(
                len as usize == dst.len(),
                "HTTP GET {} Content-Length ({len}) != buffer len ({})",
                self.url_for(rel),
                dst.len()
            );
        }
        let mut done = 0usize;
        while done < dst.len() {
            // macOS `read(2)` rejects buffers > 2 GiB (`EINVAL`); cap each call at 4 MiB.
            let end = (done + 4 * 1024 * 1024).min(dst.len());
            let n = reader.read(&mut dst[done..end])?;
            ensure!(
                n > 0,
                "unexpected EOF streaming {} at {done}/{} bytes",
                self.url_for(rel),
                dst.len()
            );
            done += n;
        }
        Ok(t0.elapsed().as_secs_f64())
    }

    /// Reads the JSON header and data base offset of a remote `.safetensors` shard using small
    /// HTTP `Range` requests, returning `Ok(None)` if the shard returns 404 (e.g. optional
    /// omitted `engram-layer-*.safetensors` shards listed in `model.safetensors.index.json`).
    pub fn read_safetensors_header(&self, rel: &str) -> Result<Option<(Map<String, Value>, u64)>> {
        let mut hdr_len_bytes = [0u8; 8];
        let (status, _clen, mut reader) = self.send_request("GET", rel, Some((0, 7)))?;
        if status == 404 {
            return Ok(None);
        }
        if status == 206 || status == 200 {
            reader.read_exact(&mut hdr_len_bytes)?;
        } else {
            bail!(
                "HTTP Range GET {} (0..=7) returned status {status}",
                self.url_for(rel)
            );
        }
        let header_len = u64::from_le_bytes(hdr_len_bytes);
        let header_len_usize = usize::try_from(header_len)
            .with_context(|| format!("invalid safetensors header length {header_len} in {rel}"))?;
        let mut header_buf = vec![0u8; header_len_usize];
        self.get_range_into(rel, 8, &mut header_buf)?;
        let root: Value = serde_json::from_slice(&header_buf)
            .with_context(|| format!("parsing remote safetensors header JSON for {rel}"))?;
        let map = root.as_object().cloned().ok_or_else(|| {
            anyhow::anyhow!("remote safetensors header in {rel} is not an object")
        })?;
        Ok(Some((map, 8 + header_len)))
    }
}

/// Reads a metadata file (`config.json`, `tokenizer.json`, `dsv41_quant.json`, etc.) from either
/// a local directory or a remote `http://host:port/...` URL. Returns `Ok(None)` when missing.
pub fn read_file_or_http(dir: &Path, filename: &str) -> Result<Option<Vec<u8>>> {
    if let Some(client) = RemoteHttpClient::from_path(dir) {
        return client.get_optional(filename);
    }
    let path = dir.join(filename);
    if !path.is_file() {
        return Ok(None);
    }
    let bytes = std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
    Ok(Some(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::thread;

    #[test]
    fn remote_http_client_parses_urls_and_handles_range_and_stream() {
        assert!(RemoteHttpClient::from_path(Path::new("/tmp/local_model")).is_none());
        let payload: Vec<u8> = (0..1024u32).map(|i| (i * 31 % 251) as u8).collect();
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
        let port = listener.local_addr().unwrap().port();
        let srv_payload = payload.clone();
        let srv = thread::spawn(move || {
            for _ in 0..3 {
                let (mut sock, _) = listener.accept().unwrap();
                let mut req_buf = [0u8; 1024];
                let n_read = sock.read(&mut req_buf).unwrap();
                let req = String::from_utf8_lossy(&req_buf[..n_read]);
                let first = req.lines().next().unwrap_or("");
                if first.starts_with("HEAD ") {
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        srv_payload.len()
                    );
                    sock.write_all(resp.as_bytes()).unwrap();
                } else if let Some(rline) = req
                    .lines()
                    .find(|l| l.to_ascii_lowercase().starts_with("range: bytes="))
                {
                    let spec = rline.split('=').nth(1).unwrap().trim();
                    let (lo_s, hi_s) = spec.split_once('-').unwrap();
                    let start: usize = lo_s.parse().unwrap();
                    let end: usize = hi_s.parse().unwrap();
                    let slice = &srv_payload[start..=end];
                    let resp = format!(
                        "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        slice.len()
                    );
                    sock.write_all(resp.as_bytes()).unwrap();
                    sock.write_all(slice).unwrap();
                } else {
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        srv_payload.len()
                    );
                    sock.write_all(resp.as_bytes()).unwrap();
                    sock.write_all(&srv_payload).unwrap();
                }
            }
        });

        let url = format!("http://127.0.0.1:{port}/model");
        let client = RemoteHttpClient::from_path(Path::new(&url)).expect("parse url");
        assert_eq!(
            client.head_content_length("shard.safetensors").unwrap(),
            payload.len() as u64
        );
        let mut range_dst = vec![0u8; 128];
        client
            .get_range_into("shard.safetensors", 200, &mut range_dst)
            .unwrap();
        assert_eq!(&range_dst[..], &payload[200..328]);
        let mut full_dst = vec![0u8; payload.len()];
        client
            .stream_full_into("shard.safetensors", &mut full_dst)
            .unwrap();
        assert_eq!(full_dst, payload);
        srv.join().unwrap();
    }
}
