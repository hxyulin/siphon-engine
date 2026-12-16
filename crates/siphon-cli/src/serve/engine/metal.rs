//! Native Apple Silicon Metal (`siphon-metal`) continuous-batching adapter for `siphon serve`.

use std::{fs, time::Instant};

use anyhow::{Context as _, ensure};
use siphon::TransformerConfig;
use siphon_metal::{MetalLoadOptions, MetalTransformerModel, MetalWeightFormat};

use super::{
    Engine, Options,
    batch::{ThinkReserve, start_continuous_batch_with_hook},
};
use crate::serve::log::log;

const DEFAULT_METAL_CONTEXT: usize = 8192;

pub(super) fn start(options: &Options, stop: Vec<u32>) -> anyhow::Result<Engine> {
    let queue_len = options.queue;
    let greedy = options.greedy;
    let think_reserve = options
        .think_ids
        .filter(|_| options.thinking_answer_reserve > 0)
        .map(|(think_start, think_end)| ThinkReserve {
            think_start,
            think_end,
            reserve: options.thinking_answer_reserve,
        });
    let options = options.clone();
    start_continuous_batch_with_hook(
        "metal-engine",
        queue_len,
        greedy,
        stop,
        think_reserve,
        move || load(&options),
        |_, _| {},
    )
}

fn load(options: &Options) -> anyhow::Result<(MetalTransformerModel, usize, usize)> {
    let t0 = Instant::now();
    let cfg_path = options.model_dir.join("config.json");
    let cfg_text =
        fs::read_to_string(&cfg_path).with_context(|| format!("reading {}", cfg_path.display()))?;
    let cfg = TransformerConfig::from_json_str(&cfg_text)
        .with_context(|| format!("parsing {}", cfg_path.display()))?;

    let capacity = options
        .capacity
        .unwrap_or_else(|| DEFAULT_METAL_CONTEXT.min(cfg.max_position_embeddings));
    ensure!(
        capacity <= cfg.max_position_embeddings,
        "--context {capacity} exceeds the checkpoint limit of {}",
        cfg.max_position_embeddings
    );
    let max_batch = options.streams.max(1);
    let weight_format: MetalWeightFormat = options.metal_weights.parse()?;

    let model = MetalTransformerModel::load(
        &options.model_dir,
        MetalLoadOptions {
            max_batch,
            capacity,
            weight_format,
        },
    )?;

    let dev = model.device_info();
    let sum = model.load_summary();
    let gib = 1024.0 * 1024.0 * 1024.0;
    log!(
        "Metal ready on {} ({:.1} GiB working set): {} layers, format={}, weights={:.2} GiB, \
         kv={:.2} GiB, streams={max_batch}, context={capacity} (loaded in {:.2}s)",
        dev.name,
        dev.recommended_max_working_set_size as f64 / gib,
        sum.num_layers,
        sum.format,
        sum.weight_bytes as f64 / gib,
        model.kv_cache_bytes() as f64 / gib,
        t0.elapsed().as_secs_f64(),
    );

    Ok((model, capacity, max_batch))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metal_weight_format_parses_q4_q4_g64_and_fp16() {
        assert_eq!(
            "q4".parse::<MetalWeightFormat>().expect("parse q4"),
            MetalWeightFormat::Q4
        );
        assert_eq!(
            "q4-g64".parse::<MetalWeightFormat>().expect("parse q4-g64"),
            MetalWeightFormat::Q4G64
        );
        assert_eq!(
            "fp16".parse::<MetalWeightFormat>().expect("parse fp16"),
            MetalWeightFormat::Fp16
        );
    }
}
