//! Native in-process video container decoding via FFmpeg's C API (`libavformat`, `libavcodec`,
//! `libswscale`), enabled by the optional `ffmpeg` Cargo feature.
//!
//! Decodes container bytes directly from memory via a custom `AVIOContext` (zero temporary files
//! and zero subprocess overhead), reads exact container PTS timestamps, uses backward keyframe
//! seeking for sparse sampling on long clips, and converts frames directly into `image::RgbImage`
//! via `libswscale`.

use std::{ffi::c_void, os::raw::c_int, ptr, sync::Once};

use ffmpeg_next::{
    ffi::{
        AV_LOG_ERROR, AV_NOPTS_VALUE, AV_TIME_BASE, AVCodecContext, AVERROR, AVERROR_EOF,
        AVFMT_FLAG_CUSTOM_IO, AVFormatContext, AVFrame, AVIOContext, AVMediaType, AVPacket,
        AVPixelFormat, AVSEEK_FLAG_BACKWARD, AVSEEK_FORCE, AVSEEK_SIZE, EINVAL, SwsContext,
        av_find_best_stream, av_frame_alloc, av_frame_free, av_freep, av_log_set_level, av_malloc,
        av_packet_alloc, av_packet_free, av_packet_unref, av_q2d, av_read_frame, av_seek_frame,
        avcodec_alloc_context3, avcodec_find_decoder, avcodec_flush_buffers, avcodec_free_context,
        avcodec_open2, avcodec_parameters_to_context, avcodec_receive_frame, avcodec_send_packet,
        avformat_alloc_context, avformat_close_input, avformat_find_stream_info,
        avformat_open_input, avio_alloc_context, avio_context_free, sws_freeContext,
        sws_getContext, sws_scale,
    },
    software::scaling::flag::Flags as SwsFlags,
};
use image::RgbImage;
use siphon::vision::{hash_bytes, uniform_sample_indices};

use crate::serve::{invalid::InvalidRequest, vision::DecodedVideoFrame};

const AVIO_BUF_SIZE: usize = 32 * 1024;
const MAX_DECODE_SIDE: u32 = 1280;
const SEEK_STRIDE_THRESHOLD_SEC: f64 = 2.0;

static FFMPEG_INIT: Once = Once::new();

fn ensure_ffmpeg_init() -> Result<(), InvalidRequest> {
    let mut init_err: Option<String> = None;
    FFMPEG_INIT.call_once(|| {
        if let Err(e) = ffmpeg_next::init() {
            init_err = Some(format!("failed to initialize libav: {e}"));
        } else {
            // SAFETY: setting FFmpeg's global log level once during initialization is thread-safe.
            unsafe { av_log_set_level(AV_LOG_ERROR) };
        }
    });
    if let Some(msg) = init_err {
        return Err(InvalidRequest::new(msg));
    }
    Ok(())
}

struct MemReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

unsafe extern "C" fn read_packet(opaque: *mut c_void, buf: *mut u8, buf_size: c_int) -> c_int {
    if opaque.is_null() || buf.is_null() || buf_size <= 0 {
        return AVERROR(EINVAL);
    }
    // SAFETY: `opaque` points to a live `MemReader` owned by `decode_container` until after
    // `avformat_close_input` and `avio_context_free`.
    let reader = unsafe { &mut *opaque.cast::<MemReader<'_>>() };
    let remaining = reader.bytes.len().saturating_sub(reader.pos);
    if remaining == 0 {
        return AVERROR_EOF;
    }
    #[expect(clippy::cast_sign_loss, reason = "buf_size > 0 checked above")]
    let to_copy = remaining.min(buf_size as usize);
    // SAFETY: `buf` has at least `buf_size >= to_copy` writable bytes and does not overlap `bytes`.
    unsafe {
        ptr::copy_nonoverlapping(reader.bytes.as_ptr().add(reader.pos), buf, to_copy);
    }
    reader.pos += to_copy;
    c_int::try_from(to_copy).unwrap_or(buf_size)
}

unsafe extern "C" fn seek_packet(opaque: *mut c_void, offset: i64, whence: c_int) -> i64 {
    if opaque.is_null() {
        return i64::from(AVERROR(EINVAL));
    }
    // SAFETY: `opaque` points to a live `MemReader`.
    let reader = unsafe { &mut *opaque.cast::<MemReader<'_>>() };
    let Ok(len_i64) = i64::try_from(reader.bytes.len()) else {
        return i64::from(AVERROR(EINVAL));
    };
    if (whence & AVSEEK_SIZE) != 0 {
        return len_i64;
    }
    let base_whence = whence & !AVSEEK_FORCE;
    let cur_i64 = i64::try_from(reader.pos).unwrap_or(len_i64);
    let new_pos = match base_whence {
        0 => offset,                         // SEEK_SET
        1 => cur_i64.saturating_add(offset), // SEEK_CUR
        2 => len_i64.saturating_add(offset), // SEEK_END
        _ => return i64::from(AVERROR(EINVAL)),
    };
    if new_pos < 0 || new_pos > len_i64 {
        return i64::from(AVERROR(EINVAL));
    }
    #[expect(
        clippy::cast_sign_loss,
        clippy::cast_possible_truncation,
        reason = "0 <= new_pos <= bytes.len()"
    )]
    {
        reader.pos = new_pos as usize;
    }
    new_pos
}

struct AvioGuard {
    ptr: *mut AVIOContext,
}

impl AvioGuard {
    fn new(reader: &mut MemReader<'_>) -> Result<Self, InvalidRequest> {
        // SAFETY: `av_malloc` allocates an FFmpeg-owned I/O buffer passed to `avio_alloc_context`.
        let buf = unsafe { av_malloc(AVIO_BUF_SIZE) }.cast::<u8>();
        if buf.is_null() {
            return Err(InvalidRequest::new("libav failed to allocate AVIO buffer"));
        }
        let buf_len = c_int::try_from(AVIO_BUF_SIZE).unwrap_or(32 * 1024);
        // SAFETY: `buf` is freshly allocated with `av_malloc`; `reader` outlives `AvioGuard`.
        let ptr = unsafe {
            avio_alloc_context(
                buf,
                buf_len,
                0,
                (&raw mut *reader).cast::<c_void>(),
                Some(read_packet),
                None,
                Some(seek_packet),
            )
        };
        if ptr.is_null() {
            // SAFETY: `buf` was allocated by `av_malloc` and ownership was not taken.
            let mut raw = buf.cast::<c_void>();
            unsafe { av_freep((&raw mut raw).cast()) };
            return Err(InvalidRequest::new("libav failed to create AVIOContext"));
        }
        Ok(Self { ptr })
    }
}

impl Drop for AvioGuard {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` is a valid custom `AVIOContext`; `avformat_close_input` has
            // already run (declared after `AvioGuard`). Freeing `(*ptr).buffer` handles any
            // internal reallocations done by FFmpeg.
            unsafe {
                av_freep((&raw mut (*self.ptr).buffer).cast());
                avio_context_free(&raw mut self.ptr);
            }
        }
    }
}

struct FormatGuard {
    ptr: *mut AVFormatContext,
}

impl FormatGuard {
    fn open(avio: &AvioGuard) -> Result<Self, InvalidRequest> {
        // SAFETY: allocates an empty format context.
        let mut ctx = unsafe { avformat_alloc_context() };
        if ctx.is_null() {
            return Err(InvalidRequest::new(
                "libav failed to allocate AVFormatContext",
            ));
        }
        // SAFETY: `ctx` is valid; attach our custom in-memory `AVIOContext`.
        unsafe {
            (*ctx).pb = avio.ptr;
            (*ctx).flags |= AVFMT_FLAG_CUSTOM_IO as c_int;
        }
        // SAFETY: `avformat_open_input` probes the container from `ctx->pb`. On failure it frees
        // `ctx` and sets it to null while leaving custom `avio` untouched.
        let rc =
            unsafe { avformat_open_input(&raw mut ctx, ptr::null(), ptr::null(), ptr::null_mut()) };
        if rc < 0 || ctx.is_null() {
            return Err(InvalidRequest::new(format!(
                "libav could not open the video container (error {rc})"
            )));
        }
        let guard = Self { ptr: ctx };
        // SAFETY: `guard.ptr` is an open `AVFormatContext`.
        let info_rc = unsafe { avformat_find_stream_info(guard.ptr, ptr::null_mut()) };
        if info_rc < 0 {
            return Err(InvalidRequest::new(format!(
                "libav could not inspect the video streams (error {info_rc})"
            )));
        }
        Ok(guard)
    }
}

impl Drop for FormatGuard {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` was opened by `avformat_open_input`.
            unsafe { avformat_close_input(&raw mut self.ptr) };
        }
    }
}

struct CodecGuard {
    ptr: *mut AVCodecContext,
}

impl Drop for CodecGuard {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` was allocated by `avcodec_alloc_context3`.
            unsafe { avcodec_free_context(&raw mut self.ptr) };
        }
    }
}

struct FrameGuard {
    ptr: *mut AVFrame,
}

impl FrameGuard {
    fn new() -> Result<Self, InvalidRequest> {
        // SAFETY: allocates an `AVFrame`.
        let ptr = unsafe { av_frame_alloc() };
        if ptr.is_null() {
            return Err(InvalidRequest::new("libav failed to allocate AVFrame"));
        }
        Ok(Self { ptr })
    }
}

impl Drop for FrameGuard {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` was allocated by `av_frame_alloc`.
            unsafe { av_frame_free(&raw mut self.ptr) };
        }
    }
}

struct PacketGuard {
    ptr: *mut AVPacket,
}

impl PacketGuard {
    fn new() -> Result<Self, InvalidRequest> {
        // SAFETY: allocates an `AVPacket`.
        let ptr = unsafe { av_packet_alloc() };
        if ptr.is_null() {
            return Err(InvalidRequest::new("libav failed to allocate AVPacket"));
        }
        Ok(Self { ptr })
    }
}

impl Drop for PacketGuard {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` was allocated by `av_packet_alloc`.
            unsafe { av_packet_free(&raw mut self.ptr) };
        }
    }
}

struct SwsGuard {
    ptr: *mut SwsContext,
    src_w: c_int,
    src_h: c_int,
    src_fmt: c_int,
    dst_w: u32,
    dst_h: u32,
}

impl SwsGuard {
    fn new() -> Self {
        Self {
            ptr: ptr::null_mut(),
            src_w: 0,
            src_h: 0,
            src_fmt: -1,
            dst_w: 0,
            dst_h: 0,
        }
    }

    fn convert_to_rgb(&mut self, frame: *const AVFrame) -> Result<RgbImage, InvalidRequest> {
        // SAFETY: `frame` is a decoded `AVFrame` returned by `avcodec_receive_frame`.
        let (w, h, fmt) = unsafe { ((*frame).width, (*frame).height, (*frame).format) };
        if w <= 0 || h <= 0 || fmt < 0 {
            return Err(InvalidRequest::new(
                "decoded video frame has invalid dimensions or pixel format",
            ));
        }
        if self.ptr.is_null() || self.src_w != w || self.src_h != h || self.src_fmt != fmt {
            if !self.ptr.is_null() {
                // SAFETY: freeing previous `SwsContext` before recreating.
                unsafe { sws_freeContext(self.ptr) };
                self.ptr = ptr::null_mut();
            }
            #[expect(clippy::cast_sign_loss, reason = "w > 0 and h > 0 checked above")]
            let (dst_w, dst_h) = scaled_dims(w as u32, h as u32);
            let target_width = c_int::try_from(dst_w).unwrap_or(w);
            let target_height = c_int::try_from(dst_h).unwrap_or(h);
            // SAFETY: valid pixel dimensions and `AVPixelFormat::AV_PIX_FMT_RGB24`.
            let sws = unsafe {
                sws_getContext(
                    w,
                    h,
                    std::mem::transmute::<c_int, AVPixelFormat>(fmt),
                    target_width,
                    target_height,
                    AVPixelFormat::AV_PIX_FMT_RGB24,
                    SwsFlags::BICUBIC.bits(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null(),
                )
            };
            if sws.is_null() {
                return Err(InvalidRequest::new(
                    "libswscale could not create RGB24 converter for video frame",
                ));
            }
            self.ptr = sws;
            self.src_w = w;
            self.src_h = h;
            self.src_fmt = fmt;
            self.dst_w = dst_w;
            self.dst_h = dst_h;
        }
        let mut rgb = RgbImage::new(self.dst_w, self.dst_h);
        let stride = c_int::try_from(self.dst_w * 3)
            .map_err(|_| InvalidRequest::new("scaled video frame width overflow"))?;
        let dst_data: [*mut u8; 4] = [
            rgb.as_mut_ptr(),
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
        ];
        let dst_linesize: [c_int; 4] = [stride, 0, 0, 0];
        // SAFETY: `self.ptr` matches `(w, h, fmt) -> (dst_w, dst_h, RGB24)` and `rgb` holds
        // `dst_w * dst_h * 3` writable bytes.
        let out_h = unsafe {
            let src_ptrs: [*const u8; 4] = [
                (*frame).data[0].cast_const(),
                (*frame).data[1].cast_const(),
                (*frame).data[2].cast_const(),
                (*frame).data[3].cast_const(),
            ];
            sws_scale(
                self.ptr,
                src_ptrs.as_ptr(),
                (*frame).linesize.as_ptr(),
                0,
                h,
                dst_data.as_ptr(),
                dst_linesize.as_ptr(),
            )
        };
        if out_h <= 0 {
            return Err(InvalidRequest::new(
                "libswscale failed to convert video frame",
            ));
        }
        Ok(rgb)
    }
}

impl Drop for SwsGuard {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` was allocated by `sws_getContext`.
            unsafe { sws_freeContext(self.ptr) };
        }
    }
}

/// Scales `(w, h)` down preserving aspect ratio so neither side exceeds [`MAX_DECODE_SIDE`].
fn scaled_dims(w: u32, h: u32) -> (u32, u32) {
    let max_side = w.max(h);
    if max_side <= MAX_DECODE_SIDE {
        return (w.max(1), h.max(1));
    }
    let scale = f64::from(MAX_DECODE_SIDE) / f64::from(max_side);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "scaled dimensions are positive and <= MAX_DECODE_SIDE"
    )]
    let nw = ((f64::from(w) * scale).round() as u32).clamp(1, MAX_DECODE_SIDE);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "scaled dimensions are positive and <= MAX_DECODE_SIDE"
    )]
    let nh = ((f64::from(h) * scale).round() as u32).clamp(1, MAX_DECODE_SIDE);
    (nw, nh)
}

fn frame_pts_sec(frame: *const AVFrame, time_base: f64, fallback_sec: f64) -> f64 {
    // SAFETY: `frame` is a decoded `AVFrame`.
    let raw_pts = unsafe {
        let best = (*frame).best_effort_timestamp;
        if best == AV_NOPTS_VALUE {
            (*frame).pts
        } else {
            best
        }
    };
    if raw_pts != AV_NOPTS_VALUE && time_base > 0.0 {
        #[expect(clippy::cast_precision_loss, reason = "timestamp in stream time_base")]
        let sec = raw_pts as f64 * time_base;
        if sec.is_finite() && sec >= 0.0 {
            return sec;
        }
    }
    fallback_sec
}

/// Decodes up to `max_frames` uniformly sampled RGB frames with exact PTS timestamps directly
/// from in-memory video container bytes using `libavformat` / `libavcodec` / `libswscale`.
#[expect(
    clippy::too_many_lines,
    reason = "orchestrates in-memory AVIO setup, codec open, seek/linear decode, and RGB conversion"
)]
pub(super) fn decode_container(
    bytes: &[u8],
    requested_fps: f64,
    max_frames: usize,
) -> Result<Vec<DecodedVideoFrame>, InvalidRequest> {
    ensure_ffmpeg_init()?;

    // Declaration order guarantees drop order: `fmt` -> `avio` -> `reader`.
    let mut reader = Box::new(MemReader { bytes, pos: 0 });
    let avio = AvioGuard::new(&mut reader)?;
    let fmt = FormatGuard::open(&avio)?;

    // SAFETY: `fmt.ptr` is an open format context.
    let stream_idx = unsafe {
        av_find_best_stream(
            fmt.ptr,
            AVMediaType::AVMEDIA_TYPE_VIDEO,
            -1,
            -1,
            ptr::null_mut(),
            0,
        )
    };
    if stream_idx < 0 {
        return Err(InvalidRequest::new(
            "the video container has no decodable video stream",
        ));
    }

    #[expect(clippy::cast_sign_loss, reason = "stream_idx >= 0 checked above")]
    // SAFETY: `stream_idx` is a valid index into `fmt.ptr->streams`.
    let stream = unsafe { *(*fmt.ptr).streams.add(stream_idx as usize) };
    // SAFETY: `stream` and `codecpar` are valid for the lifetime of `fmt`.
    let (codecpar, time_base, stream_dur, fmt_dur, avg_fps) = unsafe {
        let tb = av_q2d((*stream).time_base);
        let avg = av_q2d((*stream).avg_frame_rate);
        (
            (*stream).codecpar,
            tb,
            (*stream).duration,
            (*fmt.ptr).duration,
            if avg.is_finite() && avg > 0.0 {
                avg
            } else {
                30.0
            },
        )
    };
    // SAFETY: `codecpar` is non-null for a valid stream.
    let decoder = unsafe { avcodec_find_decoder((*codecpar).codec_id) };
    if decoder.is_null() {
        return Err(InvalidRequest::new(
            "unsupported video codec in container (no libavcodec decoder available)",
        ));
    }
    // SAFETY: allocates codec context for `decoder`.
    let codec_ptr = unsafe { avcodec_alloc_context3(decoder) };
    if codec_ptr.is_null() {
        return Err(InvalidRequest::new(
            "libav failed to allocate AVCodecContext",
        ));
    }
    let codec = CodecGuard { ptr: codec_ptr };
    // SAFETY: `codec.ptr` and `codecpar` are valid.
    let par_rc = unsafe { avcodec_parameters_to_context(codec.ptr, codecpar) };
    if par_rc < 0 {
        return Err(InvalidRequest::new(format!(
            "libav failed to copy codec parameters (error {par_rc})"
        )));
    }
    // SAFETY: `codec.ptr` is initialized; allow auto multi-threading before `avcodec_open2`.
    unsafe { (*codec.ptr).thread_count = 0 };
    // SAFETY: opens `decoder` on `codec.ptr`.
    let open_rc = unsafe { avcodec_open2(codec.ptr, decoder, ptr::null_mut()) };
    if open_rc < 0 {
        return Err(InvalidRequest::new(format!(
            "libav failed to open video decoder (error {open_rc})"
        )));
    }

    #[expect(clippy::cast_precision_loss, reason = "duration fits in f64")]
    let duration_sec = if stream_dur != AV_NOPTS_VALUE && stream_dur > 0 && time_base > 0.0 {
        Some(stream_dur as f64 * time_base)
    } else if fmt_dur != AV_NOPTS_VALUE && fmt_dur > 0 {
        Some(fmt_dur as f64 / f64::from(AV_TIME_BASE))
    } else {
        None
    };

    #[expect(clippy::cast_precision_loss, reason = "max_frames is small")]
    let eff_fps = match duration_sec {
        Some(dur) if dur > 0.0 && dur * requested_fps > max_frames as f64 => {
            (max_frames as f64 / dur).max(0.05)
        }
        _ => requested_fps,
    };

    let packet = PacketGuard::new()?;
    let frame = FrameGuard::new()?;
    let mut sws = SwsGuard::new();

    // For sparse sampling on long clips (stride >= 2s) with known duration, seek directly to
    // target timestamps instead of decoding thousands of discarded intermediate frames.
    let stride_sec = 1.0 / eff_fps;
    if let Some(dur) = duration_sec
        && stride_sec >= SEEK_STRIDE_THRESHOLD_SEC
        && time_base > 0.0
        && let Some(seeked) = decode_with_seeking(
            &fmt, &codec, &packet, &frame, &mut sws, stream_idx, time_base, dur, eff_fps,
            max_frames,
        )?
        && !seeked.is_empty()
    {
        return Ok(seeked);
    }

    // Linear decode pass (short clips, unknown-duration WebM, or seek fallback).
    // SAFETY: reset stream to start in case a seek probe moved the cursor.
    unsafe {
        let _ = av_seek_frame(fmt.ptr, stream_idx, 0, AVSEEK_FLAG_BACKWARD as c_int);
        avcodec_flush_buffers(codec.ptr);
    }
    let out = decode_linear(
        &fmt,
        &codec,
        &packet,
        &frame,
        &mut sws,
        stream_idx,
        time_base,
        avg_fps,
        duration_sec.is_some(),
        eff_fps,
        max_frames,
    )?;
    if out.is_empty() {
        return Err(InvalidRequest::new(
            "the video container yielded no decodable video frames",
        ));
    }
    Ok(out)
}

#[expect(
    clippy::too_many_arguments,
    reason = "self-contained seeking decoder helper"
)]
fn decode_with_seeking(
    fmt: &FormatGuard,
    codec: &CodecGuard,
    packet: &PacketGuard,
    frame: &FrameGuard,
    sws: &mut SwsGuard,
    stream_idx: c_int,
    time_base: f64,
    duration_sec: f64,
    eff_fps: f64,
    max_frames: usize,
) -> Result<Option<Vec<DecodedVideoFrame>>, InvalidRequest> {
    let mut out = Vec::with_capacity(max_frames);
    let tolerance = 0.25 / eff_fps;
    for k in 0..max_frames {
        #[expect(clippy::cast_precision_loss, reason = "k < max_frames")]
        let target_sec = (k as f64 + 0.5) / eff_fps;
        if target_sec > duration_sec + tolerance {
            break;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "timestamp in stream time_base"
        )]
        let target_ts = ((target_sec / time_base).max(0.0)) as i64;
        // SAFETY: `fmt.ptr` and `codec.ptr` are open.
        let seek_rc = unsafe {
            av_seek_frame(
                fmt.ptr,
                stream_idx,
                target_ts,
                AVSEEK_FLAG_BACKWARD as c_int,
            )
        };
        if seek_rc < 0 {
            return Ok(None);
        }
        // SAFETY: flush decoder state after seeking.
        unsafe { avcodec_flush_buffers(codec.ptr) };

        let mut picked: Option<(RgbImage, f64)> = None;
        let mut eof_sent = false;
        'decode_one: loop {
            // SAFETY: reads next demuxed packet.
            let read_rc = unsafe { av_read_frame(fmt.ptr, packet.ptr) };
            let send_rc = if read_rc >= 0 {
                // SAFETY: `packet.ptr` holds a valid packet.
                let pkt_stream = unsafe { (*packet.ptr).stream_index };
                if pkt_stream != stream_idx {
                    // SAFETY: release unneeded stream packet.
                    unsafe { av_packet_unref(packet.ptr) };
                    continue;
                }
                // SAFETY: sends packet to decoder and unrefs it.
                let rc = unsafe { avcodec_send_packet(codec.ptr, packet.ptr) };
                unsafe { av_packet_unref(packet.ptr) };
                rc
            } else if !eof_sent {
                eof_sent = true;
                // SAFETY: drain remaining buffered frames.
                unsafe { avcodec_send_packet(codec.ptr, ptr::null()) }
            } else {
                break;
            };
            if send_rc < 0 && send_rc != AVERROR_EOF {
                break;
            }
            loop {
                // SAFETY: pulls next decoded frame.
                let recv_rc = unsafe { avcodec_receive_frame(codec.ptr, frame.ptr) };
                if recv_rc < 0 {
                    break;
                }
                let pts = frame_pts_sec(frame.ptr, time_base, target_sec);
                if pts + tolerance >= target_sec {
                    let rgb = sws.convert_to_rgb(frame.ptr)?;
                    picked = Some((rgb, pts));
                    break 'decode_one;
                }
                // Keep latest decoded frame before target in case EOF arrives slightly early.
                let rgb = sws.convert_to_rgb(frame.ptr)?;
                picked = Some((rgb, pts));
            }
            if eof_sent {
                break;
            }
        }
        if let Some((rgb, pts)) = picked {
            let hash = hash_bytes(rgb.as_raw());
            out.push(DecodedVideoFrame {
                rgb,
                hash,
                time_sec: pts,
            });
        }
    }
    Ok(Some(out))
}

#[expect(
    clippy::too_many_arguments,
    reason = "self-contained linear decoder helper"
)]
fn decode_linear(
    fmt: &FormatGuard,
    codec: &CodecGuard,
    packet: &PacketGuard,
    frame: &FrameGuard,
    sws: &mut SwsGuard,
    stream_idx: c_int,
    time_base: f64,
    avg_fps: f64,
    known_duration: bool,
    eff_fps: f64,
    max_frames: usize,
) -> Result<Vec<DecodedVideoFrame>, InvalidRequest> {
    // When container duration is unknown (e.g. streaming WebM), collect up to `4 * max_frames`
    // frames at `eff_fps` and uniformly subsample at the end so we still span the whole clip.
    let collect_cap = if known_duration {
        max_frames
    } else {
        max_frames.saturating_mul(4).max(max_frames)
    };
    let mut out = Vec::with_capacity(max_frames);
    let mut first_fallback: Option<DecodedVideoFrame> = None;
    let mut decoded_count = 0usize;
    let mut eof_sent = false;

    'outer: loop {
        // SAFETY: reads next packet from `fmt.ptr`.
        let read_rc = unsafe { av_read_frame(fmt.ptr, packet.ptr) };
        let send_rc = if read_rc >= 0 {
            // SAFETY: `packet.ptr` holds a valid packet.
            let pkt_stream = unsafe { (*packet.ptr).stream_index };
            if pkt_stream != stream_idx {
                // SAFETY: release non-video packet.
                unsafe { av_packet_unref(packet.ptr) };
                continue;
            }
            // SAFETY: sends packet to decoder and releases packet ref.
            let rc = unsafe { avcodec_send_packet(codec.ptr, packet.ptr) };
            unsafe { av_packet_unref(packet.ptr) };
            rc
        } else if !eof_sent {
            eof_sent = true;
            // SAFETY: flush decoder at EOF.
            unsafe { avcodec_send_packet(codec.ptr, ptr::null()) }
        } else {
            break;
        };
        if send_rc < 0 && send_rc != AVERROR_EOF {
            break;
        }
        loop {
            // SAFETY: receives decoded frame from codec.
            let recv_rc = unsafe { avcodec_receive_frame(codec.ptr, frame.ptr) };
            if recv_rc < 0 {
                break;
            }
            #[expect(clippy::cast_precision_loss, reason = "frame index fits in f64")]
            let fallback_pts = (decoded_count as f64 + 0.5) / avg_fps;
            let pts = frame_pts_sec(frame.ptr, time_base, fallback_pts);
            decoded_count += 1;

            #[expect(clippy::cast_precision_loss, reason = "out.len() <= collect_cap")]
            let target_sec = (out.len() as f64 + 0.5) / eff_fps;
            if pts + 1e-3 >= target_sec {
                let rgb = sws.convert_to_rgb(frame.ptr)?;
                let hash = hash_bytes(rgb.as_raw());
                out.push(DecodedVideoFrame {
                    rgb,
                    hash,
                    time_sec: pts,
                });
                if out.len() >= collect_cap {
                    break 'outer;
                }
            } else if out.is_empty() && first_fallback.is_none() {
                let rgb = sws.convert_to_rgb(frame.ptr)?;
                let hash = hash_bytes(rgb.as_raw());
                first_fallback = Some(DecodedVideoFrame {
                    rgb,
                    hash,
                    time_sec: pts,
                });
            }
        }
        if eof_sent {
            break;
        }
    }

    if out.is_empty()
        && let Some(first) = first_fallback
    {
        out.push(first);
    }
    if out.len() > max_frames {
        let keep = uniform_sample_indices(out.len(), max_frames);
        let mut sampled = Vec::with_capacity(keep.len());
        let mut iter = out.into_iter().enumerate();
        for want in keep {
            for (idx, item) in iter.by_ref() {
                if idx == want {
                    sampled.push(item);
                    break;
                }
            }
        }
        return Ok(sampled);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use std::{fs, process::Command};

    use super::*;

    #[test]
    fn corrupt_container_returns_invalid_request() {
        let err = decode_container(b"not a valid mp4 container", 2.0, 8).unwrap_err();
        assert!(err.to_string().contains("libav"), "{err}");
    }

    #[test]
    fn native_libav_decodes_mp4_webm_and_long_seek() {
        let td = std::env::temp_dir();
        let pid = std::process::id();
        let make = |name: &str, args: &[&str]| -> Option<Vec<u8>> {
            let path = td.join(format!("siphon-libav-{pid}-{name}"));
            let status = Command::new("ffmpeg")
                .args(["-y", "-nostdin", "-v", "error"])
                .args(args)
                .arg(&path)
                .status()
                .ok()?;
            if !status.success() {
                let _ = fs::remove_file(&path);
                return None;
            }
            let data = fs::read(&path).ok();
            let _ = fs::remove_file(&path);
            data
        };

        // 1. Short 2s H.264 MP4 (linear decode path).
        if let Some(mp4) = make(
            "short.mp4",
            &[
                "-f",
                "lavfi",
                "-i",
                "testsrc=duration=2:size=96x64:rate=4",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-preset",
                "ultrafast",
            ],
        ) {
            let frames = decode_container(&mp4, 2.0, 16).unwrap();
            assert!(
                (3..=4).contains(&frames.len()),
                "got {} frames",
                frames.len()
            );
            assert_eq!(frames[0].rgb.dimensions(), (96, 64));
            assert!(frames.windows(2).all(|w| w[0].time_sec < w[1].time_sec));
        }

        // 2. Short 2s VP8 WebM.
        if let Some(webm) = make(
            "short.webm",
            &[
                "-f",
                "lavfi",
                "-i",
                "testsrc=duration=2:size=96x64:rate=4",
                "-c:v",
                "libvpx",
                "-b:v",
                "200k",
            ],
        ) {
            let frames = decode_container(&webm, 2.0, 16).unwrap();
            assert!(!frames.is_empty());
            assert_eq!(frames[0].rgb.dimensions(), (96, 64));
        }

        // 3. Long 20s MP4 sampled to 4 frames (stride = 5s >= 2s -> keyframe seeking path).
        if let Some(long_mp4) = make(
            "long.mp4",
            &[
                "-f",
                "lavfi",
                "-i",
                "testsrc=duration=20:size=96x64:rate=2",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-preset",
                "ultrafast",
            ],
        ) {
            let frames = decode_container(&long_mp4, 2.0, 4).unwrap();
            assert_eq!(frames.len(), 4);
            assert!(frames[0].time_sec < 5.0);
            assert!(
                frames[3].time_sec > 14.0,
                "last pts = {}",
                frames[3].time_sec
            );
        }
    }
}
