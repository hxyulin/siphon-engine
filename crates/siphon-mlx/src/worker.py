"""Serve any local MLX-LM checkpoint over a private pipe owned by the Rust process."""

import json
import os
import sys
from inspect import signature
from pathlib import Path


def sampler(options):
    temperature = options["temperature"]
    if temperature == 0:
        return None

    top_k = options["top_k"]
    top_p = options["top_p"]
    min_p = options["min_p"]

    def sample(logprobs):
        logits = logprobs.astype(mx.float32)
        logits = (logits - logits.max(axis=-1, keepdims=True)) / temperature
        if 0 < top_k < logits.shape[-1]:
            logits = apply_top_k(logits, top_k)
        if top_p < 1:
            logits = apply_top_p(logits, top_p)
        if min_p > 0:
            logits = apply_min_p(logits, min_p)
        return mx.random.categorical(logits)

    return sample


def extract_model_info(config, model):
    text = config.get("text_config")
    if not isinstance(text, dict):
        text = config
    max_context = (
        text.get("max_position_embeddings")
        or text.get("model_max_length")
        or config.get("max_position_embeddings")
        or config.get("model_max_length")
        or 131072
    )
    vocab_size = (
        text.get("vocab_size")
        or config.get("vocab_size")
        or getattr(model, "vocab_size", None)
    )
    if not isinstance(vocab_size, int) or vocab_size <= 0:
        raise ValueError("could not determine vocab_size from config.json or model")
    return {"max_context": int(max_context), "vocab_size": int(vocab_size)}


def common_prefix_len(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def reply(**message):
    print(json.dumps(message), file=protocol, flush=True)


def reply_error(error):
    reply(error=f"{type(error).__name__}: {error}")


# Keep the response pipe separate from Python and native-library diagnostics.
protocol = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8")
os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

try:
    import mlx.core as mx

    if not mx.metal.is_available():
        raise RuntimeError("Metal is unavailable")
    mx.set_default_device(mx.gpu)
    from mlx_lm.generate import generate_step
    from mlx_lm.sample_utils import apply_min_p, apply_top_k, apply_top_p
    from mlx_lm.utils import load_model

    try:
        from mlx_lm.models.cache import (
            can_trim_prompt_cache,
            make_prompt_cache,
            trim_prompt_cache,
        )

        has_cache_api = True
    except ImportError:
        has_cache_api = False

    gen_params = signature(generate_step).parameters
    has_progress_cb = "prompt_progress_callback" in gen_params
    supports_prompt_cache = has_cache_api and "prompt_cache" in gen_params

    model_path = Path(sys.argv[1])
    config = json.loads((model_path / "config.json").read_bytes())
    model, _ = load_model(model_path, trust_remote_code=False)
    reply(ok=extract_model_info(config, model))
# Report library exceptions through the startup protocol.
except Exception as error:  # noqa: BLE001
    reply_error(error)
    sys.exit(1)

tokens = None
cached_tokens = []
prompt_cache = None

for line in sys.stdin:
    try:
        request = json.loads(line)
        match request["op"]:
            case "generate":
                options = request["options"]
                prompt = list(request["prompt"])
                mx.random.seed(options["seed"])

                cache_kwargs = {}
                prefill_slice = prompt
                prefill_offset = 0
                if supports_prompt_cache:
                    # Reuse a trimmable KV cache when sharing a non-trivial prefix
                    # (always keep at least 1 token to prefill so boundary logits are fresh).
                    shared = common_prefix_len(cached_tokens, prompt)
                    keep = min(shared, len(prompt) - 1)
                    if (
                        prompt_cache is not None
                        and keep >= 32
                        and can_trim_prompt_cache(prompt_cache)
                    ):
                        drop = len(cached_tokens) - keep
                        if drop > 0:
                            trim_prompt_cache(prompt_cache, drop)
                        cached_tokens = cached_tokens[:keep]
                        prefill_slice = prompt[keep:]
                        prefill_offset = keep
                        if has_progress_cb:
                            reply(prefill=keep)
                    else:
                        prompt_cache = make_prompt_cache(model)
                        cached_tokens = []
                    cache_kwargs["prompt_cache"] = prompt_cache
                    cached_tokens.extend(prefill_slice)

                progress_kwargs = {}
                if has_progress_cb:
                    offset = prefill_offset
                    progress_kwargs["prompt_progress_callback"] = (
                        lambda done, _total, off=offset: reply(prefill=off + done)
                    )

                tokens = generate_step(
                    mx.array(prefill_slice, dtype=mx.uint32),
                    model,
                    max_tokens=options["max_tokens"],
                    prefill_step_size=options["prefill_chunk"],
                    sampler=sampler(options),
                    **progress_kwargs,
                    **cache_kwargs,
                )
                reply(ok=None)
            case "next":
                token = next(tokens)[0]
                if supports_prompt_cache:
                    cached_tokens.append(int(token))
                reply(ok=token)
            case "reset":
                tokens = None
                # Discard non-trimmable caches (e.g. recurrent/GDN/sliding-window) cleanly.
                if (
                    not supports_prompt_cache
                    or prompt_cache is None
                    or not can_trim_prompt_cache(prompt_cache)
                ):
                    prompt_cache = None
                    cached_tokens = []
                reply(ok=None)
            case _:
                raise ValueError("unknown worker operation")
    # Discard the request cache and keep serving after library errors.
    except Exception as error:  # noqa: BLE001
        tokens = None
        prompt_cache = None
        cached_tokens = []
        reply_error(error)
