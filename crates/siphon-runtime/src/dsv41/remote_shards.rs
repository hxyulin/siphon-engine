//! Re-exports [`siphon::http_client`] so DeepSeek-V4.1 and generic decoder paths share a single
//! zero-disk HTTP/1.1 Keep-Alive + pipelined `Range` streaming implementation.

pub use siphon::http_client::{RemoteHttpClient, read_file_or_http};
