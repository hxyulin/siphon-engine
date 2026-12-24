//! Zero-disk HTTP/1.1 remote safetensors shard streaming client (`std::net::TcpStream`, zero
//! external dependencies).
//!
//! Enables loading multi-100 GB checkpoints over a local Thunderbolt 4/5 / 10GbE / LAN link
//! (e.g. `http://10.99.0.2:8899/`) directly into Unified Memory / GPU buffers with **zero local
//! SSD writes**. Uses HTTP/1.1 Keep-Alive connection reuse and pipelined batch `Range` requests
//! for sub-millisecond random Engram table lookups.

use std::{
    fmt::Write as _,
    io::{BufRead, BufReader, Read, Write},
    net::TcpStream,
    path::Path,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use anyhow::{Context as _, Result, bail, ensure};
use serde_json::{Map, Value};

/// Lightweight HTTP/1.1 client pointing at a remote model directory URL (`http://host:port/prefix`).
#[derive(Debug, Clone)]
pub struct RemoteHttpClient {
    host: String,
    port: u16,
    base_path: String,
    /// Persistent keep-alive connection pool (reused across sequential tensor/range fetches).
    pool: Arc<Mutex<Option<BufReader<TcpStream>>>>,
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
            pool: Arc::new(Mutex::new(None)),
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

    fn connect(&self) -> Result<BufReader<TcpStream>> {
        let addr = format!("{}:{}", self.host, self.port);
        let stream = TcpStream::connect(&addr)
            .with_context(|| format!("connecting to remote model server at {addr}"))?;
        let _ = stream.set_nodelay(true);
        let _ = stream.set_read_timeout(Some(Duration::from_secs(120)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
        Ok(BufReader::with_capacity(256 * 1024, stream))
    }

    fn take_or_connect(&self) -> Result<BufReader<TcpStream>> {
        if let Some(conn) = self.pool.lock().unwrap().take() {
            return Ok(conn);
        }
        self.connect()
    }

    fn return_conn(&self, conn: BufReader<TcpStream>) {
        let mut guard = self.pool.lock().unwrap();
        if guard.is_none() {
            *guard = Some(conn);
        }
    }

    fn read_response_headers(
        reader: &mut BufReader<TcpStream>,
        url: &str,
    ) -> Result<(u16, Option<u64>, bool)> {
        let mut status_line = String::new();
        let n = reader
            .read_line(&mut status_line)
            .with_context(|| format!("reading HTTP status for {url}"))?;
        if n == 0 {
            bail!("EOF reading HTTP status for {url}");
        }
        let status: u16 = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "malformed HTTP status line `{}` for {url}",
                    status_line.trim()
                )
            })?;

        let mut content_length: Option<u64> = None;
        let mut keep_alive = status_line.starts_with("HTTP/1.1");
        loop {
            let mut line = String::new();
            let n = reader.read_line(&mut line)?;
            if n == 0 || line == "\r\n" || line == "\n" {
                break;
            }
            if let Some((k, v)) = line.split_once(':') {
                let key = k.trim();
                let val = v.trim();
                if key.eq_ignore_ascii_case("content-length") {
                    content_length = val.parse::<u64>().ok();
                } else if key.eq_ignore_ascii_case("connection") {
                    if val.eq_ignore_ascii_case("close") {
                        keep_alive = false;
                    } else if val.eq_ignore_ascii_case("keep-alive") {
                        keep_alive = true;
                    }
                }
            }
        }
        Ok((status, content_length, keep_alive))
    }

    fn send_request_on(
        &self,
        reader: &mut BufReader<TcpStream>,
        method: &str,
        path: &str,
        url: &str,
        range: Option<(u64, u64)>,
        want_keep_alive: bool,
    ) -> Result<(u16, Option<u64>, bool)> {
        let conn_hdr = if want_keep_alive {
            "keep-alive"
        } else {
            "close"
        };
        let mut req = format!(
            "{method} {path} HTTP/1.1\r\nHost: {}:{}\r\nConnection: {conn_hdr}\r\n",
            self.host, self.port
        );
        if let Some((start, end_incl)) = range {
            let _ = write!(req, "Range: bytes={start}-{end_incl}\r\n");
        }
        req.push_str("\r\n");
        reader
            .get_mut()
            .write_all(req.as_bytes())
            .with_context(|| format!("sending HTTP {method} {url}"))?;
        Self::read_response_headers(reader, url)
    }

    fn read_exact_chunked(
        reader: &mut BufReader<TcpStream>,
        dst: &mut [u8],
        url: &str,
    ) -> Result<()> {
        let mut done = 0usize;
        while done < dst.len() {
            // macOS `read(2)` rejects single reads > 2 GiB (`EINVAL`); cap each call at 4 MiB.
            let end = (done + 4 * 1024 * 1024).min(dst.len());
            let n = reader
                .read(&mut dst[done..end])
                .with_context(|| format!("reading HTTP body for {url}"))?;
            ensure!(
                n > 0,
                "unexpected EOF reading {url} at {done}/{} bytes",
                dst.len()
            );
            done += n;
        }
        Ok(())
    }

    /// Fetches a small file (`config.json`, `tokenizer.json`, etc.), returning `Ok(None)` on 404.
    pub fn get_optional(&self, rel: &str) -> Result<Option<Vec<u8>>> {
        let path = self.request_path(rel);
        let url = self.url_for(rel);
        for attempt in 0..2 {
            let mut reader = if attempt == 0 {
                self.take_or_connect()?
            } else {
                self.connect()?
            };
            let hdr_res = self.send_request_on(&mut reader, "GET", &path, &url, None, true);
            let (status, clen, keep_alive) = match hdr_res {
                Ok(v) => v,
                Err(_) if attempt == 0 => continue,
                Err(e) => return Err(e),
            };
            if status == 404 {
                if keep_alive && let Some(n) = clen {
                    let mut drain = vec![0u8; n as usize];
                    if reader.read_exact(&mut drain).is_ok() {
                        self.return_conn(reader);
                    }
                }
                return Ok(None);
            }
            ensure!(status == 200, "HTTP GET {url} returned status {status}");
            if let Some(len) = clen {
                let mut buf = vec![0u8; len as usize];
                Self::read_exact_chunked(&mut reader, &mut buf, &url)?;
                if keep_alive {
                    self.return_conn(reader);
                }
                return Ok(Some(buf));
            }
            let mut buf = Vec::new();
            reader
                .read_to_end(&mut buf)
                .with_context(|| format!("reading HTTP body for {url}"))?;
            return Ok(Some(buf));
        }
        unreachable!()
    }

    /// Queries `Content-Length` via HTTP `HEAD`.
    pub fn head_content_length(&self, rel: &str) -> Result<u64> {
        let path = self.request_path(rel);
        let url = self.url_for(rel);
        for attempt in 0..2 {
            let mut reader = if attempt == 0 {
                self.take_or_connect()?
            } else {
                self.connect()?
            };
            let hdr_res = self.send_request_on(&mut reader, "HEAD", &path, &url, None, true);
            let (status, clen, keep_alive) = match hdr_res {
                Ok(v) => v,
                Err(_) if attempt == 0 => continue,
                Err(e) => return Err(e),
            };
            ensure!(status == 200, "HTTP HEAD {url} returned status {status}");
            if keep_alive {
                self.return_conn(reader);
            }
            return clen.ok_or_else(|| anyhow::anyhow!("HTTP HEAD {url} missing Content-Length"));
        }
        unreachable!()
    }

    /// Fetches exact byte range `[offset, offset + dst.len())` into `dst` using HTTP `Range`
    /// over a pooled HTTP/1.1 Keep-Alive connection.
    pub fn get_range_into(&self, rel: &str, offset: u64, dst: &mut [u8]) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        let end_incl = offset + (dst.len() as u64) - 1;
        let path = self.request_path(rel);
        let url = self.url_for(rel);
        for attempt in 0..2 {
            let mut reader = if attempt == 0 {
                self.take_or_connect()?
            } else {
                self.connect()?
            };
            let hdr_res = self.send_request_on(
                &mut reader,
                "GET",
                &path,
                &url,
                Some((offset, end_incl)),
                true,
            );
            let (status, _clen, keep_alive) = match hdr_res {
                Ok(v) => v,
                Err(_) if attempt == 0 => continue,
                Err(e) => return Err(e),
            };
            if status == 206 {
                Self::read_exact_chunked(&mut reader, dst, &url)?;
                if keep_alive {
                    self.return_conn(reader);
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
            bail!("HTTP Range GET {url} ({offset}..={end_incl}) returned status {status}");
        }
        unreachable!()
    }

    /// Fetches many small disjoint `(offset, len)` ranges from the same shard `rel` into
    /// contiguous slices of `out_buf` using pipelined HTTP/1.1 Keep-Alive `Range` requests
    /// (up to 64 requests per RTT). Falls back cleanly to sequential `get_range_into` if the
    /// server closes connections between responses.
    pub fn get_ranges_pipelined(
        &self,
        rel: &str,
        ranges: &[(u64, usize)],
        out_buf: &mut [u8],
    ) -> Result<()> {
        const BATCH: usize = 64;
        if ranges.is_empty() {
            return Ok(());
        }
        let total_len: usize = ranges.iter().map(|&(_, l)| l).sum();
        ensure!(
            out_buf.len() >= total_len,
            "pipelined range out_buf ({}) < total bytes ({total_len})",
            out_buf.len()
        );
        let path = self.request_path(rel);
        let url = self.url_for(rel);

        let mut out_off = 0usize;
        let mut idx = 0usize;
        while idx < ranges.len() {
            let chunk = &ranges[idx..(idx + BATCH).min(ranges.len())];
            let mut req_buf = String::with_capacity(chunk.len() * 112);
            for &(off, len) in chunk {
                if len == 0 {
                    continue;
                }
                let end_incl = off + (len as u64) - 1;
                let _ = write!(
                    req_buf,
                    "GET {path} HTTP/1.1\r\nHost: {}:{}\r\nConnection: keep-alive\r\nRange: bytes={off}-{end_incl}\r\n\r\n",
                    self.host, self.port
                );
            }

            let mut reader = self.take_or_connect()?;
            let write_ok = reader.get_mut().write_all(req_buf.as_bytes()).is_ok();
            let mut fallback_from: Option<usize> = None;
            let mut keep_conn = true;
            if write_ok {
                let mut local_off = out_off;
                for (ci, &(_off, len)) in chunk.iter().enumerate() {
                    if len == 0 {
                        continue;
                    }
                    if let Ok((206, _, ka)) = Self::read_response_headers(&mut reader, &url) {
                        if Self::read_exact_chunked(
                            &mut reader,
                            &mut out_buf[local_off..local_off + len],
                            &url,
                        )
                        .is_err()
                        {
                            keep_conn = false;
                            fallback_from = Some(ci);
                            break;
                        }
                        local_off += len;
                        if !ka {
                            keep_conn = false;
                            if ci + 1 < chunk.len() {
                                fallback_from = Some(ci + 1);
                            }
                            break;
                        }
                    } else {
                        keep_conn = false;
                        fallback_from = Some(ci);
                        break;
                    }
                }
                if keep_conn && fallback_from.is_none() {
                    self.return_conn(reader);
                }
            } else {
                fallback_from = Some(0);
            }

            if let Some(start_ci) = fallback_from {
                let mut local_off =
                    out_off + chunk[..start_ci].iter().map(|&(_, l)| l).sum::<usize>();
                for &(off, len) in &chunk[start_ci..] {
                    self.get_range_into(rel, off, &mut out_buf[local_off..local_off + len])?;
                    local_off += len;
                }
            }
            out_off += chunk.iter().map(|&(_, l)| l).sum::<usize>();
            idx += chunk.len();
        }
        Ok(())
    }

    /// Streams an entire remote shard directly into `dst` (e.g. a `MetalBuffer::as_bytes_mut()`),
    /// returning elapsed seconds.
    pub fn stream_full_into(&self, rel: &str, dst: &mut [u8]) -> Result<f64> {
        let t0 = Instant::now();
        let path = self.request_path(rel);
        let url = self.url_for(rel);
        let mut reader = self.connect()?;
        let (status, clen, _ka) =
            self.send_request_on(&mut reader, "GET", &path, &url, None, false)?;
        ensure!(status == 200, "HTTP GET {url} returned status {status}");
        if let Some(len) = clen {
            ensure!(
                len as usize == dst.len(),
                "HTTP GET {url} Content-Length ({len}) != buffer len ({})",
                dst.len()
            );
        }
        Self::read_exact_chunked(&mut reader, dst, &url)?;
        Ok(t0.elapsed().as_secs_f64())
    }

    /// Reads the JSON header and data base offset of a remote `.safetensors` shard using small
    /// HTTP `Range` requests, returning `Ok(None)` if the shard returns 404.
    pub fn read_safetensors_header(&self, rel: &str) -> Result<Option<(Map<String, Value>, u64)>> {
        let path = self.request_path(rel);
        let url = self.url_for(rel);
        let mut hdr_len_bytes = [0u8; 8];
        for attempt in 0..2 {
            let mut reader = if attempt == 0 {
                self.take_or_connect()?
            } else {
                self.connect()?
            };
            let hdr_res = self.send_request_on(&mut reader, "GET", &path, &url, Some((0, 7)), true);
            let (status, clen, keep_alive) = match hdr_res {
                Ok(v) => v,
                Err(_) if attempt == 0 => continue,
                Err(e) => return Err(e),
            };
            if status == 404 {
                if keep_alive && let Some(n) = clen {
                    let mut drain = vec![0u8; n as usize];
                    if reader.read_exact(&mut drain).is_ok() {
                        self.return_conn(reader);
                    }
                }
                return Ok(None);
            }
            if status == 206 || status == 200 {
                reader.read_exact(&mut hdr_len_bytes)?;
                if keep_alive && status == 206 {
                    self.return_conn(reader);
                }
                break;
            }
            bail!("HTTP Range GET {url} (0..=7) returned status {status}");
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
    use std::{net::TcpListener, thread};

    #[test]
    fn remote_http_client_parses_urls_and_handles_range_pipelined_and_stream() {
        assert!(RemoteHttpClient::from_path(Path::new("/tmp/local_model")).is_none());
        let payload: Vec<u8> = (0..1024u32).map(|i| (i * 31 % 251) as u8).collect();
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
        let port = listener.local_addr().unwrap().port();
        let srv_payload = payload.clone();
        let srv = thread::spawn(move || {
            for _ in 0..5 {
                let Ok((mut sock, _)) = listener.accept() else {
                    break;
                };
                let mut req_buf = [0u8; 2048];
                let Ok(n_read) = sock.read(&mut req_buf) else {
                    continue;
                };
                if n_read == 0 {
                    continue;
                }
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
        let mut pipe_dst = vec![0u8; 96];
        client
            .get_ranges_pipelined("shard.safetensors", &[(10, 32), (400, 64)], &mut pipe_dst)
            .unwrap();
        assert_eq!(&pipe_dst[..32], &payload[10..42]);
        assert_eq!(&pipe_dst[32..96], &payload[400..464]);
        let mut full_dst = vec![0u8; payload.len()];
        client
            .stream_full_into("shard.safetensors", &mut full_dst)
            .unwrap();
        assert_eq!(full_dst, payload);
        srv.join().unwrap();
    }
}
