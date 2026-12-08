/**
 * Siphon Technical Writeup — Interactive Visualizers, Charts & Calculators
 * Pure vanilla ES module, zero external dependencies.
 * Automatically adapts to light/dark themes via CSS custom properties.
 */

const WIDGET_STYLE_ID = "siphon-widgets-inline-style";

function injectWidgetStyles() {
  if (document.getElementById(WIDGET_STYLE_ID)) return;
  const style = document.createElement("style");
  style.id = WIDGET_STYLE_ID;
  style.textContent = `
    .sw-toolbar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 0.65rem 1rem;
      margin-bottom: 1rem;
    }
    .sw-legend {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 0.45rem 0.9rem;
      font-family: var(--mono);
      font-size: 0.72rem;
      color: var(--muted);
    }
    .sw-legend-item {
      display: inline-flex;
      align-items: center;
      gap: 0.35rem;
    }
    .sw-dot {
      width: 9px;
      height: 9px;
      border-radius: 2px;
      display: inline-block;
      flex-shrink: 0;
    }
    .sw-group {
      margin-bottom: 1.05rem;
      padding-bottom: 0.85rem;
      border-bottom: 1px dashed var(--border);
    }
    .sw-group:last-child {
      margin-bottom: 0;
      padding-bottom: 0;
      border-bottom: none;
    }
    .sw-group-head {
      display: flex;
      flex-wrap: wrap;
      align-items: baseline;
      justify-content: space-between;
      gap: 0.3rem 0.8rem;
      margin-bottom: 0.5rem;
    }
    .sw-group-title {
      font-family: var(--mono);
      font-size: 0.76rem;
      font-weight: 600;
      color: var(--fg);
      letter-spacing: 0.02em;
    }
    .sw-group-meta {
      font-family: var(--mono);
      font-size: 0.71rem;
      color: var(--muted);
    }
    .sw-bar-sub {
      font-family: var(--mono);
      font-size: 0.7rem;
      color: var(--muted);
      display: block;
      margin-top: 0.08rem;
      font-weight: 400;
    }
    .sw-speedup {
      display: inline-block;
      margin-left: 0.38rem;
      padding: 0.06rem 0.34rem;
      border-radius: 4px;
      font-size: 0.69rem;
      background: var(--accent-soft);
      color: var(--accent);
      font-weight: 600;
    }
    .sw-speedup--teal {
      background: var(--teal-soft);
      color: var(--teal);
    }
    .sw-presets {
      display: flex;
      flex-wrap: wrap;
      gap: 0.4rem;
      margin-bottom: 1.15rem;
    }
    .sw-preset-btn {
      appearance: none;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--body);
      font-family: var(--mono);
      font-size: 0.73rem;
      font-weight: 500;
      padding: 0.34rem 0.66rem;
      border-radius: 999px;
      cursor: pointer;
      transition: background 140ms ease, color 140ms ease, border-color 140ms ease;
    }
    .sw-preset-btn:hover {
      border-color: var(--accent);
      color: var(--fg);
    }
    .sw-preset-btn[aria-pressed="true"] {
      background: var(--accent-soft);
      border-color: var(--accent);
      color: var(--accent);
      font-weight: 600;
    }
    .sw-meter-overflow {
      box-shadow: inset 0 0 0 1.5px var(--err);
    }
    .sw-svg {
      display: block;
      width: 100%;
      height: auto;
      font-family: var(--sans);
      user-select: none;
    }
    .sw-svg text {
      font-family: var(--sans);
    }
    .sw-svg .sw-mono {
      font-family: var(--mono);
    }
    .sw-svg .sw-node {
      fill: var(--surface-elevated);
      stroke: var(--border-strong);
      stroke-width: 1.25;
      transition: fill 220ms ease, stroke 220ms ease, opacity 220ms ease, stroke-width 220ms ease;
    }
    .sw-svg .sw-node--soft {
      fill: var(--surface);
      stroke: var(--border);
      stroke-width: 1;
      transition: fill 220ms ease, stroke 220ms ease, opacity 220ms ease;
    }
    .sw-svg .sw-node--active {
      fill: var(--accent-soft);
      stroke: var(--accent);
      stroke-width: 2;
    }
    .sw-svg .sw-node--teal {
      fill: var(--teal-soft);
      stroke: var(--teal);
      stroke-width: 2;
    }
    .sw-svg .sw-node--plum {
      fill: var(--plum-soft);
      stroke: var(--plum);
      stroke-width: 2;
    }
    .sw-svg .sw-node--amber {
      fill: var(--amber-soft);
      stroke: var(--amber);
      stroke-width: 2;
    }
    .sw-svg .sw-node--ok {
      fill: var(--ok-soft);
      stroke: var(--ok);
      stroke-width: 2;
    }
    .sw-svg .sw-dim {
      opacity: 0.38;
    }
    .sw-svg .sw-edge {
      fill: none;
      stroke: var(--border-strong);
      stroke-width: 1.5;
      transition: stroke 220ms ease, opacity 220ms ease;
    }
    .sw-svg .sw-edge--active {
      stroke: var(--accent);
      stroke-width: 2.25;
      stroke-dasharray: 6 4;
      animation: swDashFlow 0.85s linear infinite;
    }
    .sw-svg .sw-edge--teal {
      stroke: var(--teal);
      stroke-width: 2.25;
      stroke-dasharray: 6 4;
      animation: swDashFlow 0.85s linear infinite;
    }
    .sw-svg .sw-edge--plum {
      stroke: var(--plum);
      stroke-width: 2.25;
      stroke-dasharray: 6 4;
      animation: swDashFlow 0.85s linear infinite;
    }
    @keyframes swDashFlow {
      to {
        stroke-dashoffset: -20;
      }
    }
    .sw-gdn-split {
      display: flex;
      flex-direction: column;
      gap: 1.4rem;
    }
    .sw-gdn-panel {
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: var(--radius-md);
      padding: 1.05rem 1.15rem;
    }
    .sw-panel-head {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 0.5rem 0.9rem;
      margin-bottom: 0.85rem;
    }
    .sw-panel-title {
      font-family: var(--serif);
      font-size: 1.04rem;
      font-weight: 600;
      color: var(--fg);
      margin: 0;
    }
    .sw-slider-row {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 1rem;
      margin-bottom: 0.9rem;
    }
    .sw-sim-stats {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 0.55rem;
      margin-top: 0.85rem;
    }
    .sw-sim-stat {
      background: var(--surface-elevated);
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
      padding: 0.55rem 0.65rem;
    }
    .sw-sim-stat-name {
      display: flex;
      align-items: center;
      gap: 0.35rem;
      font-family: var(--mono);
      font-size: 0.72rem;
      font-weight: 600;
      color: var(--fg);
    }
    .sw-sim-stat-val {
      font-family: var(--mono);
      font-size: 0.84rem;
      font-weight: 600;
      color: var(--fg);
      margin-top: 0.25rem;
      font-variant-numeric: tabular-nums;
    }
    .sw-sim-stat-err {
      font-family: var(--mono);
      font-size: 0.7rem;
      color: var(--muted);
      margin-top: 0.1rem;
      font-variant-numeric: tabular-nums;
    }
    .sw-gdn-bar-meta {
      display: flex;
      flex-wrap: wrap;
      gap: 0.35rem 0.75rem;
      align-items: center;
      font-family: var(--mono);
      font-size: 0.73rem;
      color: var(--muted);
    }
    @media (max-width: 640px) {
      .bar-row {
        grid-template-columns: minmax(0, 1fr);
        gap: 0.28rem;
      }
      .bar-val {
        text-align: left;
      }
      .calc-grid {
        grid-template-columns: minmax(0, 1fr);
      }
      .sw-slider-row {
        grid-template-columns: minmax(0, 1fr);
      }
      .sw-sim-stats {
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }
      .calc-kpis {
        grid-template-columns: minmax(0, 1fr);
      }
    }
  `;
  document.head.appendChild(style);
}

function ensureCard(el) {
  if (!el.classList.contains("widget-card")) {
    el.classList.add("widget-card");
  }
  return el;
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function fmtNum(n, digits = 0) {
  return n.toLocaleString("en-US", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

/* ==========================================================================
   1. #widget-benchmarks — Interactive Hero Benchmark Explorer
   ========================================================================== */

function mountBenchmarks() {
  const root = document.getElementById("widget-benchmarks");
  if (!root || root.dataset.mounted === "true") return;
  root.dataset.mounted = "true";
  ensureCard(root);

  const TABS = [
    { id: "single", label: "Single-Stream MTP" },
    { id: "batched-gpu", label: "Batched GPU KV" },
    { id: "batched-host", label: "Batched Host KV (2M ctx)" },
    { id: "prefill", label: "Blackwell Prefill" },
  ];

  const SINGLE_ROWS = [
    { label: "Plain decode (4K GPU FP8)", sub: "511.6 tok/s w/ FP8 GDN", val: 505.4, tone: "muted", base: true },
    { label: "Plain decode (1M GPU FP8)", sub: "0.30 GiB VRAM free · O(1) GDN", val: 503.2, tone: "muted" },
    { label: "Novel prose (Adaptive MTP)", sub: "vs Round 5 741.8 tok/s", val: 752.7, tone: "teal" },
    { label: "Novel code (Adaptive MTP)", sub: "3.40 tok/round", val: 938.3, tone: "teal" },
    { label: "Math reasoning (Adaptive MTP)", sub: "3.87 tok/round", val: 1030.7, tone: "teal" },
    { label: "JSON extract from Rust (4.3K)", sub: "6.86 tok/round", val: 1423.5, tone: "plum" },
    { label: "Refactor prompt_lookup.rs (4.3K)", sub: "12.59 tok/round", val: 1963.2, tone: "plum" },
    { label: "Code edit (1.1K, 3-tier lookup w=32)", sub: "21.6 tok/round", val: 2777, tone: "accent" },
    { label: "Proofread AGENTS.md (1.1K, w=32)", sub: "24.3 tok/round", val: 2820, tone: "accent" },
  ];

  const BATCHED_GPU_GROUPS = [
    {
      batch: "B = 8",
      meta: "Weight-shared decode · K=3 spec doubles per-stream speed",
      rows: [
        { label: "Round 5 Plain (fp16)", agg: 1901, per: 237.6, tone: "muted" },
        { label: "Round 6 Plain (fp8)", agg: 1950, per: 243.7, tone: "teal" },
        { label: "Round 6 Spec K=3 · code", agg: 3945, per: 493.1, tone: "accent" },
      ],
    },
    {
      batch: "B = 16",
      meta: "9.27 GiB VRAM free under Spec K=3",
      rows: [
        { label: "Round 5 Plain (fp16)", agg: 2868, per: 179.3, tone: "muted" },
        { label: "Round 6 Spec K=3 · code", sub: "9.27 GiB free", agg: 5881, per: 367.6, tone: "accent" },
      ],
    },
    {
      batch: "B = 32",
      meta: "Interactive sweet spot · 8.15 GiB free",
      rows: [
        { label: "Round 5 Plain (fp16)", agg: 4074, per: 127.3, tone: "muted" },
        { label: "Round 6 Plain (fp8)", agg: 4445, per: 138.9, tone: "teal" },
        { label: "Round 6 Spec K=3 · code", sub: "8.15 GiB free", agg: 9204, per: 287.6, tone: "accent" },
        { label: "Round 6 Spec K=7 · edit", agg: 13368, per: 417.7, tone: "plum" },
      ],
    },
    {
      batch: "B = 64",
      meta: "Compute-balanced regime · K=1 optimal for novel code",
      rows: [
        { label: "Round 5 Plain (fp16)", agg: 5267, per: 82.3, tone: "muted" },
        { label: "Round 6 Plain (fp8)", agg: 6168, per: 96.4, tone: "teal" },
        { label: "Round 6 Spec K=1 · code", sub: "6.05 GiB free", agg: 10784, per: 168.5, tone: "accent" },
        { label: "Round 6 Spec K=3 · edit", agg: 12828, per: 200.4, tone: "plum" },
      ],
    },
    {
      batch: "B = 128",
      meta: "Peak GPU-KV batch · 1.74 GiB free",
      rows: [
        { label: "Round 5 Plain (fp16)", agg: 6845, per: 53.5, tone: "muted" },
        { label: "Round 6 Plain (fp8)", agg: 8743, per: 68.3, tone: "teal" },
        { label: "Round 6 Spec K=1 · math", sub: "1.74 GiB free", agg: 12040, per: 94.1, tone: "accent" },
        { label: "Round 6 Spec K=1 · code", agg: 11972, per: 93.5, tone: "plum" },
      ],
    },
  ];

  const HOST_KV_SINGLE = [
    { label: "B=1 · 1M reserved (short) · Plain", val: 479.8, sub: "Host-mapped FP8 KV", tone: "muted" },
    { label: "B=1 · 1M reserved (short) · Adaptive MTP", val: 919.8, sub: "1.92× vs plain", tone: "teal" },
    { label: "B=1 · 128K filled (1M cap) · Plain", val: 337.4, sub: "PCIe Gen5 sparse paging", tone: "muted" },
    { label: "B=1 · 128K filled (1M cap) · Adaptive MTP", val: 575.1, sub: "9.96 GiB VRAM free · 1.70×", tone: "accent" },
  ];

  const HOST_KV_BATCH = [
    {
      batch: "B = 64 × 16K (1M aggregate ctx)",
      meta: "8.34 GiB VRAM free under Spec K=1",
      rows: [
        { label: "Round 5 Plain", val: 4217, sub: "65.9 tok/s/stream", tone: "muted" },
        { label: "Round 6 Spec K=1 · code", val: 7986, sub: "124.8 tok/s/stream · 8.34 GiB free", tone: "accent" },
      ],
    },
    {
      batch: "B = 128 × 16K (2M aggregate ctx)",
      meta: "--kv fp8-host --capacity 16384 · 6.42 GiB VRAM free",
      rows: [
        { label: "Round 5 Plain", val: 4814, sub: "37.6 tok/s/stream", tone: "muted" },
        { label: "Round 6 Plain (fp16 GDN)", val: 5266, sub: "41.1 tok/s/stream", tone: "teal" },
        { label: "Round 6 Plain (fp8 GDN)", val: 5832, sub: "45.6 tok/s/stream", tone: "teal" },
        { label: "Round 6 Spec K=1 · code", val: 8331, sub: "65.1 tok/s/stream · 6.42 GiB free", tone: "accent" },
      ],
    },
  ];

  const PREFILL_GROUPS = [
    {
      len: "4K prompt",
      fp8: { tps: 44832, ms: "91.36 ms" },
      nvfp4: { tps: 46335, ms: "88.40 ms" },
    },
    {
      len: "16K prompt",
      fp8: { tps: 40783, ms: "401.74 ms" },
      nvfp4: { tps: 42280, ms: "387.51 ms" },
    },
    {
      len: "32K prompt",
      fp8: { tps: 39245, ms: "834.97 ms" },
      nvfp4: { tps: 40639, ms: "806.32 ms" },
    },
    {
      len: "128K prompt (130,869 tok)",
      fp8: { tps: 34779, ms: "3,763 ms" },
      nvfp4: { tps: 36004, ms: "3,635 ms" },
    },
  ];

  let activeTab = "single";
  let batchMetric = "agg"; // "agg" | "per"

  function renderBarRow(label, sub, val, maxVal, tone, formattedVal, badgeHtml = "") {
    const pct = Math.max(1.5, Math.min(100, (val / maxVal) * 100));
    return `
      <div class="bar-row">
        <div class="bar-label">
          ${escapeHtml(label)}
          ${sub ? `<span class="sw-bar-sub">${escapeHtml(sub)}</span>` : ""}
        </div>
        <div class="bar-track" role="img" aria-label="${escapeHtml(label)}: ${escapeHtml(formattedVal)}">
          <div class="bar-fill bar-fill--${tone}" style="width:${pct.toFixed(1)}%"></div>
        </div>
        <div class="bar-val">${escapeHtml(formattedVal)}${badgeHtml}</div>
      </div>
    `;
  }

  function renderPanel() {
    if (activeTab === "single") {
      const maxVal = 2850;
      const base = 505.4;
      const rowsHtml = SINGLE_ROWS.map((r) => {
        const mult = r.val / base;
        const badge = !r.base && mult >= 1.15
          ? `<span class="sw-speedup">${mult.toFixed(2)}×</span>`
          : "";
        return renderBarRow(
          r.label,
          r.sub,
          r.val,
          maxVal,
          r.tone,
          `${fmtNum(r.val, r.val >= 2000 ? 0 : 1)} tok/s`,
          badge
        );
      }).join("");
      return `
        <div class="sw-toolbar">
          <div class="sw-legend">
            <span class="sw-legend-item"><span class="sw-dot" style="background:var(--muted)"></span>Plain Decode</span>
            <span class="sw-legend-item"><span class="sw-dot" style="background:var(--teal)"></span>Adaptive MTP (Novel)</span>
            <span class="sw-legend-item"><span class="sw-dot" style="background:var(--plum)"></span>Grounded Extract / Refactor</span>
            <span class="sw-legend-item"><span class="sw-dot" style="background:var(--accent)"></span>3-Tier PromptLookup (w=32)</span>
          </div>
        </div>
        <div class="bar-list">${rowsHtml}</div>
        <p class="widget-footnote">
          Measured on RTX 5090 (32 GiB) with <code>--weights nvfp4 --kv fp8 --gdn-state fp16 --lm-head nvfp4</code>. All speculative modes are 100% lossless (bit-exact greedy / coupled stochastic match against the target distribution).
        </p>
      `;
    }

    if (activeTab === "batched-gpu") {
      const isAgg = batchMetric === "agg";
      const maxVal = isAgg ? 13500 : 510;
      const groupsHtml = BATCHED_GPU_GROUPS.map((g) => {
        const rows = g.rows.map((r) => {
          const val = isAgg ? r.agg : r.per;
          const secondary = isAgg
            ? `${fmtNum(r.per, 1)}/stream${r.sub ? ` · ${r.sub}` : ""}`
            : `${fmtNum(r.agg)} agg${r.sub ? ` · ${r.sub}` : ""}`;
          const formatted = isAgg
            ? `${fmtNum(r.agg)} tok/s`
            : `${fmtNum(r.per, 1)} /s`;
          return renderBarRow(r.label, secondary, val, maxVal, r.tone, formatted);
        }).join("");
        return `
          <div class="sw-group">
            <div class="sw-group-head">
              <span class="sw-group-title">${escapeHtml(g.batch)}</span>
              <span class="sw-group-meta">${escapeHtml(g.meta)}</span>
            </div>
            <div class="bar-list">${rows}</div>
          </div>
        `;
      }).join("");

      return `
        <div class="sw-toolbar">
          <div class="sw-legend">
            <span class="sw-legend-item"><span class="sw-dot" style="background:var(--muted)"></span>R5 Plain</span>
            <span class="sw-legend-item"><span class="sw-dot" style="background:var(--teal)"></span>R6 Plain (FP8 GDN)</span>
            <span class="sw-legend-item"><span class="sw-dot" style="background:var(--accent)"></span>R6 Spec (Code / Math)</span>
            <span class="sw-legend-item"><span class="sw-dot" style="background:var(--plum)"></span>R6 Spec (Edit / Code Alt)</span>
          </div>
          <div class="calc-seg-group" role="group" aria-label="Throughput view">
            <button type="button" class="calc-seg-btn" data-metric="agg" aria-pressed="${isAgg}">Aggregate tok/s</button>
            <button type="button" class="calc-seg-btn" data-metric="per" aria-pressed="${!isAgg}">Per-Stream tok/s</button>
          </div>
        </div>
        ${groupsHtml}
        <p class="widget-footnote">
          Toggle between <strong>Aggregate tok/s</strong> (server throughput) and <strong>Per-Stream tok/s</strong> (user latency). At B=32, batched K=3 speculation reaches 287.6 tok/s per user while sustaining 9,204 tok/s total; at B=128, K=1 hits 12,040 tok/s aggregate.
        </p>
      `;
    }

    if (activeTab === "batched-host") {
      const singleHtml = HOST_KV_SINGLE.map((r) =>
        renderBarRow(r.label, r.sub, r.val, 960, r.tone, `${fmtNum(r.val, 1)} tok/s`)
      ).join("");

      const batchHtml = HOST_KV_BATCH.map((g) => {
        const rows = g.rows.map((r) =>
          renderBarRow(r.label, r.sub, r.val, 8600, r.tone, `${fmtNum(r.val)} tok/s`)
        ).join("");
        return `
          <div class="sw-group">
            <div class="sw-group-head">
              <span class="sw-group-title">${escapeHtml(g.batch)}</span>
              <span class="sw-group-meta">${escapeHtml(g.meta)}</span>
            </div>
            <div class="bar-list">${rows}</div>
          </div>
        `;
      }).join("");

      return `
        <div class="sw-group">
          <div class="sw-group-head">
            <span class="sw-group-title">Single-Stream 1M Host-KV (scale: 0–960 tok/s)</span>
            <span class="sw-group-meta">--kv fp8-host · 10.625 KiB/tok in pinned RAM</span>
          </div>
          <div class="bar-list">${singleHtml}</div>
        </div>
        ${batchHtml}
        <p class="widget-footnote">
          With <code>--kv fp8-host --capacity 16384</code>, 128 concurrent streams share 2M tokens of aggregate KV across PCIe Gen5 while keeping 6.42 GiB VRAM free and delivering 8,331 tok/s under lossless K=1 speculation.
        </p>
      `;
    }

    // prefill
    const maxP = 48000;
    const prefillHtml = PREFILL_GROUPS.map((g) => {
      const gain = ((g.nvfp4.tps / g.fp8.tps) - 1) * 100;
      return `
        <div class="sw-group">
          <div class="sw-group-head">
            <span class="sw-group-title">${escapeHtml(g.len)}</span>
            <span class="sw-group-meta">NVFP4 TMA Stream-K saves latency across every context length</span>
          </div>
          <div class="bar-list">
            ${renderBarRow("FP8 Dense GEMM", g.fp8.ms, g.fp8.tps, maxP, "muted", `${fmtNum(g.fp8.tps)} tok/s`)}
            ${renderBarRow(
              "NVFP4 TMA Stream-K",
              g.nvfp4.ms,
              g.nvfp4.tps,
              maxP,
              "accent",
              `${fmtNum(g.nvfp4.tps)} tok/s`,
              `<span class="sw-speedup sw-speedup--teal">+${gain.toFixed(1)}%</span>`
            )}
          </div>
        </div>
      `;
    }).join("");

    return `
      <div class="sw-toolbar">
        <div class="sw-legend">
          <span class="sw-legend-item"><span class="sw-dot" style="background:var(--muted)"></span>FP8 Dense Baseline</span>
          <span class="sw-legend-item"><span class="sw-dot" style="background:var(--accent)"></span>NVFP4 4/6 TMA Stream-K (sm_120a)</span>
        </div>
      </div>
      ${prefillHtml}
      <p class="widget-footnote">
        Warp-specialized <code>tma_load_2d</code> + 4-stage 98 KiB SMEM + <code>mma.sync.aligned...mxf4nvf4.m16n8k64</code> beats FP8 dense prefill even at 128K (130,869 tokens processed in 3.635 s).
      </p>
    `;
  }

  function render() {
    root.innerHTML = `
      <div class="widget-header">
        <h3 class="widget-title">RTX 5090 Measured Throughput Explorer</h3>
        <p class="widget-subtitle">Qwen4-35B-A3B across single-stream MTP, batched GPU KV, 2M-context Host KV, and Blackwell NVFP4 prefill.</p>
      </div>
      <div class="widget-tabs" role="tablist" aria-label="Benchmark categories">
        ${TABS.map((t) => `
          <button
            type="button"
            class="widget-tab"
            role="tab"
            data-tab="${t.id}"
            aria-selected="${t.id === activeTab}"
          >${escapeHtml(t.label)}</button>
        `).join("")}
      </div>
      <div class="sw-bench-body" role="tabpanel">
        ${renderPanel()}
      </div>
    `;

    root.querySelectorAll(".widget-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        activeTab = btn.dataset.tab;
        render();
      });
    });

    root.querySelectorAll("[data-metric]").forEach((btn) => {
      btn.addEventListener("click", () => {
        batchMetric = btn.dataset.metric;
        render();
      });
    });
  }

  render();
}

/* ==========================================================================
   2. #widget-calculator — Interactive VRAM, Host-RAM & Roofline Planner
   ========================================================================== */

function mountCalculator() {
  const root = document.getElementById("widget-calculator");
  if (!root || root.dataset.mounted === "true") return;
  root.dataset.mounted = "true";
  ensureCard(root);

  const GIB = 1024 * 1024 * 1024;
  const VRAM_LIMIT = 31.40;
  const HOST_RAM_TOTAL = 128.0;
  const HOST_PINNED_LIMIT = 92.0;
  const HOST_OS_RESERVE = HOST_RAM_TOTAL - HOST_PINNED_LIMIT; // 36.0 GiB

  const STREAMS = [1, 4, 8, 16, 32, 64, 128];
  const CONTEXTS = [
    { label: "4K", tok: 4096 },
    { label: "16K", tok: 16384 },
    { label: "32K", tok: 32768 },
    { label: "64K", tok: 65536 },
    { label: "128K", tok: 131072 },
    { label: "256K", tok: 262144 },
    { label: "512K", tok: 524288 },
    { label: "1M", tok: 1048576 },
  ];

  const KV_MODES = [
    { id: "gpu-bf16", label: "GPU BF16", sub: "20.625 KiB/tok", gpuBpt: 21120, gpuMtpBpt: 2112, hostBpt: 0, hostMtpBpt: 0 },
    { id: "gpu-fp8", label: "GPU FP8", sub: "11.25 KiB/tok", gpuBpt: 11520, gpuMtpBpt: 1152, hostBpt: 0, hostMtpBpt: 0 },
    { id: "host-fp8", label: "Host FP8", sub: "0.625 KiB GPU + 10.625 KiB RAM", gpuBpt: 640, gpuMtpBpt: 64, hostBpt: 10880, hostMtpBpt: 1088 },
  ];

  const PRESETS = [
    { id: "1x1m", label: "1×1M All-GPU", b: 1, ctx: 1048576, kv: "gpu-fp8", gdn: "fp16", mtp: false },
    { id: "32x4k", label: "32×4K Interactive", b: 32, ctx: 4096, kv: "gpu-fp8", gdn: "fp16", mtp: true },
    { id: "64x131k", label: "64×131K Host (8.4M)", b: 64, ctx: 131072, kv: "host-fp8", gdn: "fp16", mtp: false },
    { id: "128x16k", label: "128×16K Spec (2M)", b: 128, ctx: 16384, kv: "host-fp8", gdn: "fp16", mtp: true },
    { id: "128x64k", label: "128×64K Host (8.4M)", b: 128, ctx: 65536, kv: "host-fp8", gdn: "fp16", mtp: false },
  ];

  const state = {
    b: 128,
    ctx: 16384,
    kv: "host-fp8",
    gdn: "fp16",
    mtp: true,
  };

  function matchesPreset(p) {
    return (
      state.b === p.b &&
      state.ctx === p.ctx &&
      state.kv === p.kv &&
      state.gdn === p.gdn &&
      state.mtp === p.mtp
    );
  }

  function formatTokCount(total) {
    if (total >= 1_000_000) return `${(total / 1_000_000).toFixed(2)}M tok`;
    if (total >= 1_000) return `${Math.round(total / 1024)}K tok`;
    return `${total} tok`;
  }

  function compute() {
    const kvCfg = KV_MODES.find((m) => m.id === state.kv);
    const weightsGib = 18.29;
    const scratchGib = 0.95 + (state.mtp ? (state.b > 1 ? 0.40 : 0.15) : 0);
    const baseGib = weightsGib + scratchGib;

    const fixedPerStream = state.gdn === "fp16" ? 33_079_296 : 17_842_176;
    const fixedStateGib = (state.b * fixedPerStream) / GIB;

    const aggCtx = state.b * state.ctx;
    const gpuBpt = kvCfg.gpuBpt + (state.mtp ? kvCfg.gpuMtpBpt : 0);
    const hostBpt = kvCfg.hostBpt + (state.mtp ? kvCfg.hostMtpBpt : 0);

    const gpuKvGib = (aggCtx * gpuBpt) / GIB;
    const hostKvGib = (aggCtx * hostBpt) / GIB;

    const vramUsed = baseGib + fixedStateGib + gpuKvGib;
    const vramFree = VRAM_LIMIT - vramUsed;
    const hostFree = HOST_PINNED_LIMIT - hostKvGib;

    const vramOom = vramUsed > VRAM_LIMIT;
    const hostOom = hostKvGib > HOST_PINNED_LIMIT;

    const pcieMib = state.kv === "host-fp8" && state.ctx > 2048 ? 21.25 * state.b : 0;

    let regime = "";
    if (vramOom || hostOom) {
      regime = "Exceeds Budget";
    } else if (state.b === 1 && state.kv !== "host-fp8") {
      regime = state.mtp ? "HBM Roofline + MTP (753–2.8K/s)" : "HBM Roofline (~505 tok/s)";
    } else if (state.b === 1 && state.kv === "host-fp8") {
      regime = state.mtp ? "PCIe-Paged MTP (575–920/s)" : "PCIe-Paged Plain (337–480/s)";
    } else if (state.b <= 32 && state.kv !== "host-fp8") {
      regime = state.mtp ? "Weight-Shared Spec (K=3..7, 4–13.4K/s)" : "Weight-Shared Plain (2–4.4K/s)";
    } else if (state.b >= 64 && state.kv !== "host-fp8") {
      regime = state.mtp ? "MoE Compute Spec (K=1, 10.8–12.0K/s)" : "MoE Compute Plain (6.2–8.7K/s)";
    } else {
      regime = state.mtp ? "PCIe Gen5 Paged Spec (K=1, 8.0–8.3K/s)" : "PCIe Gen5 Paged Plain (4.2–5.8K/s)";
    }

    let badgeClass = "status-badge--ok";
    let badgeText = "Fits RTX 5090";
    if (vramOom && hostOom) {
      badgeClass = "status-badge--err";
      badgeText = "VRAM + RAM OOM";
    } else if (vramOom) {
      badgeClass = "status-badge--err";
      badgeText = `VRAM OOM (+${(vramUsed - VRAM_LIMIT).toFixed(2)} GiB)`;
    } else if (hostOom) {
      badgeClass = "status-badge--err";
      badgeText = `Host RAM OOM (+${(hostKvGib - HOST_PINNED_LIMIT).toFixed(1)} GiB)`;
    } else if (vramFree < 1.2 || hostFree < 6.0) {
      badgeClass = "status-badge--warn";
      badgeText = "Tight Fit";
    }

    return {
      weightsGib,
      scratchGib,
      baseGib,
      fixedStateGib,
      gpuKvGib,
      hostKvGib,
      vramUsed,
      vramFree,
      hostFree,
      vramOom,
      hostOom,
      aggCtx,
      pcieMib,
      regime,
      badgeClass,
      badgeText,
    };
  }

  function render() {
    const r = compute();
    const vramScale = Math.max(VRAM_LIMIT, r.vramUsed);
    const wPct = (r.baseGib / vramScale) * 100;
    const fPct = (r.fixedStateGib / vramScale) * 100;
    const kPct = (r.gpuKvGib / vramScale) * 100;
    const freeVPct = r.vramFree > 0 ? (r.vramFree / vramScale) * 100 : 0;

    const hostScale = Math.max(HOST_RAM_TOTAL, r.hostKvGib + HOST_OS_RESERVE);
    const hKvPct = (r.hostKvGib / hostScale) * 100;
    const hFreePct = r.hostFree > 0 ? (r.hostFree / hostScale) * 100 : 0;
    const hOsPct = (HOST_OS_RESERVE / hostScale) * 100;

    const pcieStr = r.pcieMib === 0
      ? "0 MiB"
      : r.pcieMib >= 1024
        ? `${(r.pcieMib / 1024).toFixed(2)} GiB/step`
        : `${r.pcieMib.toFixed(1)} MiB/step`;

    root.innerHTML = `
      <div class="widget-header">
        <h3 class="widget-title">Interactive VRAM, Host-RAM &amp; Roofline Planner</h3>
        <span class="${r.badgeClass}">${escapeHtml(r.badgeText)}</span>
        <p class="widget-subtitle">Explore exact RTX 5090 (31.40 GiB usable VRAM) and 128 GB host-memory budgets for Qwen4-35B-A3B.</p>
      </div>

      <div class="sw-presets" role="group" aria-label="Deployment presets">
        ${PRESETS.map((p) => `
          <button type="button" class="sw-preset-btn" data-preset="${p.id}" aria-pressed="${matchesPreset(p)}">
            ${escapeHtml(p.label)}
          </button>
        `).join("")}
      </div>

      <div class="calc-grid">
        <div class="calc-controls">
          <div class="calc-control">
            <label>Concurrent Streams (B) <span>B = ${state.b}</span></label>
            <div class="calc-seg-group" role="group" aria-label="Concurrent streams">
              ${STREAMS.map((n) => `
                <button type="button" class="calc-seg-btn" data-b="${n}" aria-pressed="${state.b === n}">${n}</button>
              `).join("")}
            </div>
          </div>

          <div class="calc-control">
            <label>Context per Stream <span>${CONTEXTS.find((c) => c.tok === state.ctx).label}</span></label>
            <div class="calc-seg-group" role="group" aria-label="Context length per stream">
              ${CONTEXTS.map((c) => `
                <button type="button" class="calc-seg-btn" data-ctx="${c.tok}" aria-pressed="${state.ctx === c.tok}">${c.label}</button>
              `).join("")}
            </div>
          </div>

          <div class="calc-control">
            <label>KV Cache Mode <span>${KV_MODES.find((m) => m.id === state.kv).sub}</span></label>
            <div class="calc-seg-group" role="group" aria-label="KV cache mode">
              ${KV_MODES.map((m) => `
                <button type="button" class="calc-seg-btn" data-kv="${m.id}" aria-pressed="${state.kv === m.id}">${m.label}</button>
              `).join("")}
            </div>
          </div>

          <div class="calc-control">
            <label>GDN Recurrent State <span>${state.gdn === "fp16" ? "31.55 MiB/stream (lossless)" : "17.02 MiB/stream (opt-in)"}</span></label>
            <div class="calc-seg-group" role="group" aria-label="GDN state precision">
              <button type="button" class="calc-seg-btn" data-gdn="fp16" aria-pressed="${state.gdn === "fp16"}">FP16 (30 MiB GDN · lossless)</button>
              <button type="button" class="calc-seg-btn" data-gdn="fp8" aria-pressed="${state.gdn === "fp8"}">FP8 (15.47 MiB GDN · opt-in)</button>
            </div>
          </div>

          <div class="calc-control">
            <label>Bundled MTP Speculation <span>${state.mtp ? "+1 QSA layer + spec scratch" : "Disabled"}</span></label>
            <div class="calc-seg-group" role="group" aria-label="Bundled MTP">
              <button type="button" class="calc-seg-btn" data-mtp="true" aria-pressed="${state.mtp}">On</button>
              <button type="button" class="calc-seg-btn" data-mtp="false" aria-pressed="${!state.mtp}">Off</button>
            </div>
          </div>
        </div>

        <div class="calc-meters">
          <div class="meter-block">
            <div class="meter-head">
              RTX 5090 VRAM
              <span>${r.vramUsed.toFixed(2)} / ${VRAM_LIMIT.toFixed(2)} GiB (${r.vramFree >= 0 ? `${r.vramFree.toFixed(2)} GiB free` : `${Math.abs(r.vramFree).toFixed(2)} GiB over`})</span>
            </div>
            <div class="meter-bar ${r.vramOom ? "sw-meter-overflow" : ""}" role="img" aria-label="VRAM usage ${r.vramUsed.toFixed(2)} GiB of ${VRAM_LIMIT.toFixed(2)} GiB">
              <div class="meter-seg" style="width:${wPct.toFixed(2)}%;background:var(--accent)" title="Weights + Scratch: ${r.baseGib.toFixed(2)} GiB"></div>
              <div class="meter-seg" style="width:${fPct.toFixed(2)}%;background:var(--plum)" title="Fixed State: ${r.fixedStateGib.toFixed(2)} GiB"></div>
              <div class="meter-seg" style="width:${kPct.toFixed(2)}%;background:var(--teal)" title="GPU KV / Indexer: ${r.gpuKvGib.toFixed(2)} GiB"></div>
              ${freeVPct > 0 ? `<div class="meter-seg" style="width:${freeVPct.toFixed(2)}%;background:transparent" title="Free: ${r.vramFree.toFixed(2)} GiB"></div>` : ""}
            </div>
            <div class="meter-legend">
              <span class="meter-legend-item"><span class="meter-swatch" style="background:var(--accent)"></span>Weights+Scratch ${r.baseGib.toFixed(2)}G</span>
              <span class="meter-legend-item"><span class="meter-swatch" style="background:var(--plum)"></span>State ${r.fixedStateGib.toFixed(2)}G</span>
              <span class="meter-legend-item"><span class="meter-swatch" style="background:var(--teal)"></span>${state.kv === "host-fp8" ? "Indexer" : "GPU KV"} ${r.gpuKvGib.toFixed(2)}G</span>
              <span class="meter-legend-item"><span class="meter-swatch" style="background:var(--surface);border:1px solid var(--border)"></span>${r.vramFree >= 0 ? `Free ${r.vramFree.toFixed(2)}G` : `Over +${Math.abs(r.vramFree).toFixed(2)}G`}</span>
            </div>
          </div>

          <div class="meter-block">
            <div class="meter-head">
              Host Pinned RAM (128 GB Machine)
              <span>${r.hostKvGib.toFixed(2)} / ${HOST_PINNED_LIMIT.toFixed(1)} GiB pinned (${r.hostFree >= 0 ? `${r.hostFree.toFixed(1)} GiB free` : `${Math.abs(r.hostFree).toFixed(1)} GiB over`})</span>
            </div>
            <div class="meter-bar ${r.hostOom ? "sw-meter-overflow" : ""}" role="img" aria-label="Pinned Host RAM ${r.hostKvGib.toFixed(2)} GiB of ${HOST_PINNED_LIMIT.toFixed(1)} GiB">
              <div class="meter-seg" style="width:${hKvPct.toFixed(2)}%;background:var(--teal)" title="Pinned Host KV: ${r.hostKvGib.toFixed(2)} GiB"></div>
              ${hFreePct > 0 ? `<div class="meter-seg" style="width:${hFreePct.toFixed(2)}%;background:transparent" title="Free Pinned Budget: ${r.hostFree.toFixed(1)} GiB"></div>` : ""}
              <div class="meter-seg" style="width:${hOsPct.toFixed(2)}%;background:var(--border-strong)" title="OS Reserve: ${HOST_OS_RESERVE.toFixed(1)} GiB"></div>
            </div>
            <div class="meter-legend">
              <span class="meter-legend-item"><span class="meter-swatch" style="background:var(--teal)"></span>Pinned KV ${r.hostKvGib.toFixed(2)}G</span>
              <span class="meter-legend-item"><span class="meter-swatch" style="background:var(--surface);border:1px solid var(--border)"></span>Free Pinned ${Math.max(0, r.hostFree).toFixed(1)}G</span>
              <span class="meter-legend-item"><span class="meter-swatch" style="background:var(--border-strong)"></span>OS Reserve ${HOST_OS_RESERVE.toFixed(0)}G</span>
            </div>
          </div>

          <div class="calc-kpis">
            <div class="kpi-box">
              <div class="kpi-val">${escapeHtml(formatTokCount(r.aggCtx))}</div>
              <div class="kpi-label">Aggregate Context (${state.b} × ${CONTEXTS.find((c) => c.tok === state.ctx).label})</div>
            </div>
            <div class="kpi-box">
              <div class="kpi-val">${escapeHtml(pcieStr)}</div>
              <div class="kpi-label">Per-Step PCIe Read (2,048 sparse tok)</div>
            </div>
            <div class="kpi-box">
              <div class="kpi-val" style="font-size:0.86rem">${escapeHtml(r.regime)}</div>
              <div class="kpi-label">Est. Decode Regime</div>
            </div>
            <div class="kpi-box">
              <div class="kpi-val"><span class="${r.badgeClass}">${escapeHtml(r.badgeText)}</span></div>
              <div class="kpi-label">Fit Status (${VRAM_LIMIT}G VRAM / ${HOST_PINNED_LIMIT}G RAM)</div>
            </div>
          </div>
        </div>
      </div>

      <p class="widget-footnote">
        Model weights: 18.29 GiB NVFP4 + ~0.95 GiB CUDA scratch (${state.mtp ? (state.b > 1 ? "+0.40 GiB batch spec buffers" : "+0.15 GiB MTP scratch") : "MTP off"}). Fixed per-stream state includes 30× GDN recurrent matrices + PLE/conv rings.
      </p>
    `;

    root.querySelectorAll("[data-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const p = PRESETS.find((item) => item.id === btn.dataset.preset);
        if (!p) return;
        state.b = p.b;
        state.ctx = p.ctx;
        state.kv = p.kv;
        state.gdn = p.gdn;
        state.mtp = p.mtp;
        render();
      });
    });
    root.querySelectorAll("[data-b]").forEach((btn) => {
      btn.addEventListener("click", () => { state.b = Number(btn.dataset.b); render(); });
    });
    root.querySelectorAll("[data-ctx]").forEach((btn) => {
      btn.addEventListener("click", () => { state.ctx = Number(btn.dataset.ctx); render(); });
    });
    root.querySelectorAll("[data-kv]").forEach((btn) => {
      btn.addEventListener("click", () => { state.kv = btn.dataset.kv; render(); });
    });
    root.querySelectorAll("[data-gdn]").forEach((btn) => {
      btn.addEventListener("click", () => { state.gdn = btn.dataset.gdn; render(); });
    });
    root.querySelectorAll("[data-mtp]").forEach((btn) => {
      btn.addEventListener("click", () => { state.mtp = btn.dataset.mtp === "true"; render(); });
    });
  }

  render();
}

/* ==========================================================================
   Reusable Step-Through Builder for Modules 3, 4, 5, 6
   ========================================================================== */

function createStepThrough({ id, title, subtitle, steps, renderSvg }) {
  const root = document.getElementById(id);
  if (!root || root.dataset.mounted === "true") return;
  root.dataset.mounted = "true";
  ensureCard(root);

  let idx = 0;

  function render() {
    const s = steps[idx];
    root.innerHTML = `
      <div class="widget-header">
        <h3 class="widget-title">${escapeHtml(title)}</h3>
        <p class="widget-subtitle">${escapeHtml(subtitle)}</p>
      </div>
      <div class="step-through">
        <div class="step-pills" role="tablist" aria-label="${escapeHtml(title)} steps">
          ${steps.map((item, i) => `
            <button
              type="button"
              class="step-pill"
              data-step="${i}"
              aria-current="${i === idx ? "step" : "false"}"
            >${i + 1}. ${escapeHtml(item.short)}</button>
          `).join("")}
        </div>
        <div class="step-stage">${renderSvg(idx)}</div>
        <div class="step-caption">
          <h4>${idx + 1}. ${escapeHtml(s.title)}</h4>
          <p>${s.body}</p>
          <div class="step-metrics">
            ${s.metrics.map((m) => `<span class="step-metric">${escapeHtml(m)}</span>`).join("")}
          </div>
        </div>
        <div class="step-controls">
          <button type="button" class="btn-step" data-dir="-1" ${idx === 0 ? "disabled" : ""}>← Prev</button>
          <span>Step ${idx + 1} / ${steps.length}</span>
          <button type="button" class="btn-step" data-dir="1" ${idx === steps.length - 1 ? "disabled" : ""}>Next →</button>
        </div>
      </div>
    `;

    root.querySelectorAll(".step-pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        idx = Number(btn.dataset.step);
        render();
      });
    });

    root.querySelectorAll("[data-dir]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const next = idx + Number(btn.dataset.dir);
        if (next >= 0 && next < steps.length) {
          idx = next;
          render();
        }
      });
    });
  }

  root.addEventListener("keydown", (e) => {
    if (e.key === "ArrowRight" && idx < steps.length - 1) {
      idx += 1;
      render();
    } else if (e.key === "ArrowLeft" && idx > 0) {
      idx -= 1;
      render();
    }
  });

  render();
}

/* ==========================================================================
   3. #step-architecture — One Token Through Qwen4-35B-A3B on RTX 5090
   ========================================================================== */

function mountStepArchitecture() {
  const steps = [
    {
      short: "Embed + 4× HC",
      title: "Embed + 4-Stream Hyper-Connections",
      body: "Token IDs look up a <code>2048</code>-dim embedding and expand into <strong>4 parallel residual streams</strong> (<code>4 × 2048 = 8192</code>). Learned per-layer mixing matrices let attention and MoE sublayers read and write orthogonal residual highways without inflating attention head width.",
      metrics: ["Hidden: 2048", "HC Streams: 4× (8192)", "40 Total Layers"],
    },
    {
      short: "Layer 1 PLE",
      title: "Layer 1 PLE Host-Mapped N-Gram Gather",
      body: "Per-Layer Embedding (PLE) fetches <code>16 × 128</code> n-gram embeddings from pinned host memory asynchronously on <code>aux_stream</code>, overlapping the GPU embedding path before feeding a depthwise dilated convolution (<code>9 × 8192</code>) at Layer 1.",
      metrics: ["Gather: 16 × 128", "Stream: aux_stream", "Dilated Conv: 9 × 8192"],
    },
    {
      short: "30× DeltaNet",
      title: "30× Gated DeltaNet Recurrent Layers",
      body: "Three-quarters of all layers are linear-time Gated DeltaNet blocks holding <code>32</code> value heads of fixed <code>128 × 128</code> FP16 recurrent matrices. Memory stays strictly <strong>O(1)</strong> from 4K to 1M tokens — zero KV growth across 30 layers.",
      metrics: ["30 / 40 Layers", "32 V-Heads × 128×128", "30 MiB/stream (FP16)", "O(1) Context Cost"],
    },
    {
      short: "10× Sparse QSA",
      title: "10× Qwen Sparse Attention Layers",
      body: "Every 4th layer runs Qwen Sparse Attention (<code>16Q / 2KV</code> GQA-8, <code>256</code> head dim). A lightweight compressed indexer scores 4-token groups and caps active attention to a <code>2,048</code>-token sparse budget regardless of prompt length.",
      metrics: ["10 / 40 Layers", "16Q / 2KV (GQA-8)", "Head Dim: 256", "Sparse Budget: 2,048 tok"],
    },
    {
      short: "256-Expert MoE",
      title: "256-Expert Top-8 NVFP4 MoE + Shared Expert",
      body: "Every layer routes each token to the <strong>top-8 of 256</strong> routed NVFP4 experts (<code>inter = 512</code> each) alongside an always-active shared expert (<code>inter = 512</code>). Only ~3B of the 35B parameters fire per token.",
      metrics: ["256 Experts (Top-8)", "Routed inter: 512", "Shared inter: 512", "Weights: NVFP4 4/6"],
    },
    {
      short: "LM Head + HBM",
      title: "NVFP4 LM Head & RTX 5090 HBM Roofline",
      body: "The final hidden state projects to <code>248,320</code> vocabulary logits via an NVFP4 LM head. Streaming ~3.49 GB of active weights over RTX 5090's <code>1,792 GB/s</code> GDDR7 gives a <code>1.95 ms/tok</code> (<code>512 tok/s</code>) hardware ceiling — Siphon achieves <code>505.4–511.6 tok/s</code> (~99% of roofline).",
      metrics: ["Vocab: 248,320 (NVFP4)", "GDDR7: 1,792 GB/s", "Roofline: 1.95 ms = 512 tok/s", "Measured: 505.4–511.6 tok/s"],
    },
  ];

  function renderSvg(step) {
    const cls = (i, tone = "active") => (step === i ? `sw-node sw-node--${tone}` : "sw-node sw-dim");
    const eCls = (active, tone = "active") => (active ? `sw-edge sw-edge--${tone}` : "sw-edge sw-dim");

    // 8 highlighted routed experts out of 16 representative squares
    const expertSquares = Array.from({ length: 16 }, (_, i) => {
      const lit = i % 2 === 0;
      const x = 180 + i * 24;
      const fill = step === 4
        ? (lit ? "var(--accent)" : "var(--surface)")
        : (lit ? "var(--border-strong)" : "var(--surface)");
      return `<rect x="${x}" y="198" width="17" height="14" rx="3" fill="${fill}" stroke="var(--border)" stroke-width="0.8" />`;
    }).join("");

    return `
      <svg class="sw-svg" viewBox="0 0 720 280" role="img" aria-label="Qwen4-35B-A3B token dataflow step ${step + 1}">
        <defs>
          <marker id="arch-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M0 1 L9 5 L0 9 z" fill="var(--border-strong)" />
          </marker>
          <marker id="arch-arr-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M0 1 L9 5 L0 9 z" fill="var(--accent)" />
          </marker>
        </defs>

        <!-- aux_stream badge above PLE -->
        <rect x="170" y="10" width="104" height="20" rx="10" class="${step === 1 ? "sw-node sw-node--teal" : "sw-node--soft sw-dim"}" />
        <text x="222" y="24" text-anchor="middle" class="sw-mono" font-size="9.5" fill="var(--fg)">aux_stream (host)</text>
        <path d="M222 30 L222 44" class="${eCls(step === 1, "teal")}" />

        <!-- Top Pipeline Row -->
        <!-- Step 0: Embed + 4x HC -->
        <g>
          <rect x="14" y="46" width="120" height="72" rx="8" class="${cls(0, "active")}" />
          <text x="74" y="69" text-anchor="middle" font-size="11.5" font-weight="600" fill="var(--fg)">Embed + 4× HC</text>
          <text x="74" y="87" text-anchor="middle" class="sw-mono" font-size="9.5" fill="var(--muted)">2048 → 4×2048</text>
          <text x="74" y="103" text-anchor="middle" class="sw-mono" font-size="9.5" fill="var(--muted)">8192-wide state</text>
        </g>

        <!-- Step 1: Layer 1 PLE -->
        <g>
          <rect x="156" y="46" width="132" height="72" rx="8" class="${cls(1, "teal")}" />
          <text x="222" y="69" text-anchor="middle" font-size="11.5" font-weight="600" fill="var(--fg)">Layer 1 PLE</text>
          <text x="222" y="87" text-anchor="middle" class="sw-mono" font-size="9.5" fill="var(--muted)">16×128 N-gram</text>
          <text x="222" y="103" text-anchor="middle" class="sw-mono" font-size="9.5" fill="var(--muted)">+ Conv 9×8192</text>
        </g>

        <!-- Step 2: 30x GDN -->
        <g>
          <rect x="310" y="46" width="132" height="72" rx="8" class="${cls(2, "plum")}" />
          <text x="376" y="69" text-anchor="middle" font-size="11.5" font-weight="600" fill="var(--fg)">30× DeltaNet</text>
          <text x="376" y="87" text-anchor="middle" class="sw-mono" font-size="9.5" fill="var(--muted)">32V × 128×128</text>
          <text x="376" y="103" text-anchor="middle" class="sw-mono" font-size="9.5" fill="var(--muted)">O(1) FP16 state</text>
        </g>

        <!-- Step 3: 10x QSA -->
        <g>
          <rect x="464" y="46" width="122" height="72" rx="8" class="${cls(3, "amber")}" />
          <text x="525" y="69" text-anchor="middle" font-size="11.5" font-weight="600" fill="var(--fg)">10× Sparse QSA</text>
          <text x="525" y="87" text-anchor="middle" class="sw-mono" font-size="9.5" fill="var(--muted)">16Q/2KV · d=256</text>
          <text x="525" y="103" text-anchor="middle" class="sw-mono" font-size="9.5" fill="var(--muted)">2,048 tok budget</text>
        </g>

        <!-- Step 5: NVFP4 LM Head -->
        <g>
          <rect x="606" y="46" width="100" height="72" rx="8" class="${cls(5, "active")}" />
          <text x="656" y="69" text-anchor="middle" font-size="11.5" font-weight="600" fill="var(--fg)">LM Head</text>
          <text x="656" y="87" text-anchor="middle" class="sw-mono" font-size="9.5" fill="var(--muted)">NVFP4</text>
          <text x="656" y="103" text-anchor="middle" class="sw-mono" font-size="9.5" fill="var(--muted)">248,320 vocab</text>
        </g>

        <!-- Top connectors -->
        <path d="M134 82 L154 82" class="${eCls(step === 0 || step === 1)}" marker-end="${step <= 1 ? "url(#arch-arr-acc)" : "url(#arch-arr)"}" />
        <path d="M288 82 L308 82" class="${eCls(step === 1 || step === 2)}" marker-end="${step === 1 || step === 2 ? "url(#arch-arr-acc)" : "url(#arch-arr)"}" />
        <path d="M442 82 L462 82" class="${eCls(step === 2 || step === 3)}" marker-end="${step === 2 || step === 3 ? "url(#arch-arr-acc)" : "url(#arch-arr)"}" />
        <path d="M586 82 L604 82" class="${eCls(step === 5)}" marker-end="${step === 5 ? "url(#arch-arr-acc)" : "url(#arch-arr)"}" />

        <!-- Bidirectional links into MoE block -->
        <path d="M376 118 L376 150" class="${eCls(step === 2 || step === 4, "plum")}" />
        <path d="M525 118 L525 150" class="${eCls(step === 3 || step === 4, "active")}" />

        <!-- Step 4: 40x MoE Block -->
        <g>
          <rect x="156" y="152" width="430" height="72" rx="8" class="${cls(4, "active")}" />
          <text x="371" y="172" text-anchor="middle" font-size="11.5" font-weight="600" fill="var(--fg)">40× Layer FFN: 256-Expert Top-8 NVFP4 MoE + Shared Expert</text>
          <text x="371" y="188" text-anchor="middle" class="sw-mono" font-size="9.5" fill="var(--muted)">Routed top-8 (inter=512) + Shared (inter=512) · ~3B active of 35B</text>
          ${expertSquares}
        </g>

        <!-- Bottom Roofline Bar (Step 5) -->
        <g>
          <rect x="14" y="238" width="692" height="32" rx="6" class="${step === 5 ? "sw-node sw-node--ok" : "sw-node--soft sw-dim"}" />
          <rect x="20" y="244" width="${step === 5 ? 672 : 420}" height="20" rx="4" fill="var(--ok)" fill-opacity="${step === 5 ? "0.22" : "0.1"}" />
          <text x="360" y="258" text-anchor="middle" class="sw-mono" font-size="10.2" font-weight="600" fill="var(--fg)">
            RTX 5090 GDDR7 Roofline: 1,792 GB/s → 1.95 ms/tok (512 tok/s ceiling) · Measured: 505.4–511.6 tok/s (~99%)
          </text>
        </g>
      </svg>
    `;
  }

  createStepThrough({
    id: "step-architecture",
    title: "Step-Through 1: One Token Through Qwen4-35B-A3B",
    subtitle: "Follow a single decode token across 4-stream hyper-connections, hybrid DeltaNet/QSA layers, NVFP4 MoE, and the HBM roofline.",
    steps,
    renderSvg,
  });
}

/* ==========================================================================
   4. #step-blackwell-pdl — Blackwell NVFP4 TMA Stream-K & Static PDL Auditing
   ========================================================================== */

function mountStepBlackwellPdl() {
  const steps = [
    {
      short: "4/6 NVFP4",
      title: "Four-Over-Six NVFP4 Quantization",
      body: "Weights pack into 4-bit <code>E2M1</code> values with per-16 <code>UE4M3</code> micro-scales and an F32 tensor scale. Four-over-six scaling protects outlier blocks from clipping while keeping bandwidth at 0.5625 B/weight.",
      metrics: ["Data: E2M1 (4b)", "Group: 16 elems (UE4M3)", "Outer Scale: FP32"],
    },
    {
      short: "TMA Producer",
      title: "Warp-Specialized TMA Producer (Warp 0)",
      body: "A single producer warp issues 64B-swizzled <code>tma_load_2d</code> bulk transfers for weight/activation tiles alongside <code>cp.async</code> micro-scale loads into a 4-stage <code>98 KiB</code> SMEM ring buffer.",
      metrics: ["1 Producer Warp", "64B-Swizzled TMA", "4-Stage · 98 KiB SMEM"],
    },
    {
      short: "Tensor Core K-Loop",
      title: "12-Warp Consumer Tensor Core K-Loop",
      body: "Twelve consumer warps drain the SMEM ring using Blackwell's native <code>mma.sync.aligned...mxf4nvf4.m16n8k64</code> instruction with <strong>zero global memory loads</strong> inside the inner K-loop.",
      metrics: ["12 Consumer Warps", "mxf4nvf4.m16n8k64", "0 GMEM Loads in K-Loop"],
    },
    {
      short: "DP + Stream-K",
      title: "Hybrid Data-Parallel + Stream-K Tail Balancing",
      body: "Full output tiles execute purely data-parallel; leftover wave tails split across SMs with Stream-K, accumulating F32 partials via <code>st.release</code> / <code>ld.acquire</code> and writing coalesced <code>STG.128</code> BF16 outputs.",
      metrics: ["Zero Wave Quantization", "st.release / ld.acquire", "Coalesced STG.128 BF16"],
    },
    {
      short: "PDL Overlap",
      title: "Programmatic Dependent Launch (PDL) Overlap",
      body: "Producer kernels emit <code>griddepcontrol.launch_dependents</code> once outputs finish, waking the dependent kernel early so it preloads read-only NVFP4 weights before synchronizing on <code>ACQBULK</code> (<code>pdl_wait()</code>).",
      metrics: ["griddepcontrol", "RO Weight Preload", "ACQBULK pdl_wait()"],
    },
    {
      short: "SASS Audit",
      title: "Static SASS Verification (scripts/pdl_audit.py)",
      body: "Every compiled cubin passes an automated <code>cuobjdump</code> SASS audit: <strong>240/240 kernels verified</strong>, zero non-read-only loads hoisted before <code>ACQBULK</code>, and zero register spills (<code>STACK:0 LOCAL:0</code>).",
      metrics: ["240 / 240 Kernels Verified", "0 Pre-ACQBULK RW Loads", "STACK:0 LOCAL:0"],
    },
  ];

  function renderSvg(step) {
    const cls = (active, tone = "active") => (active ? `sw-node sw-node--${tone}` : "sw-node sw-dim");
    const eCls = (active, tone = "active") => (active ? `sw-edge sw-edge--${tone}` : "sw-edge sw-dim");

    const stages = [0, 1, 2, 3].map((s) => {
      const x = 194 + s * 34;
      const lit = step === 1 || step === 2;
      return `
        <rect x="${x}" y="140" width="28" height="22" rx="4" fill="${lit ? (s === 0 ? "var(--teal)" : "var(--accent-soft)") : "var(--surface)"}" stroke="${lit ? "var(--teal)" : "var(--border)"}" stroke-width="1" />
        <text x="${x + 14}" y="155" text-anchor="middle" class="sw-mono" font-size="9" fill="var(--fg)">S${s}</text>
      `;
    }).join("");

    return `
      <svg class="sw-svg" viewBox="0 0 720 270" role="img" aria-label="Blackwell NVFP4 TMA Stream-K and PDL step ${step + 1}">
        <defs>
          <marker id="pdl-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M0 1 L9 5 L0 9 z" fill="var(--border-strong)" />
          </marker>
          <marker id="pdl-arr-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M0 1 L9 5 L0 9 z" fill="var(--accent)" />
          </marker>
        </defs>

        <!-- Col 1: GMEM NVFP4 (Step 0) -->
        <rect x="14" y="20" width="144" height="154" rx="8" class="${cls(step === 0, "active")}" />
        <text x="86" y="45" text-anchor="middle" font-size="11.5" font-weight="600" fill="var(--fg)">GMEM · NVFP4 4/6</text>
        <rect x="26" y="58" width="120" height="28" rx="5" class="sw-node--soft" />
        <text x="86" y="76" text-anchor="middle" class="sw-mono" font-size="9.5" fill="var(--fg)">E2M1 4-bit Weights</text>
        <rect x="26" y="94" width="120" height="28" rx="5" class="sw-node--soft" />
        <text x="86" y="112" text-anchor="middle" class="sw-mono" font-size="9.5" fill="var(--fg)">UE4M3 / 16 Scales</text>
        <rect x="26" y="130" width="120" height="28" rx="5" class="sw-node--soft" />
        <text x="86" y="148" text-anchor="middle" class="sw-mono" font-size="9.5" fill="var(--fg)">FP32 Outer Scale</text>

        <!-- Col 2 Top: TMA Producer (Step 1) -->
        <rect x="182" y="20" width="156" height="68" rx="8" class="${cls(step === 1, "teal")}" />
        <text x="260" y="42" text-anchor="middle" font-size="11.5" font-weight="600" fill="var(--fg)">Warp 0 · TMA Producer</text>
        <text x="260" y="60" text-anchor="middle" class="sw-mono" font-size="9.2" fill="var(--muted)">64B-swizzled tma_load_2d</text>
        <text x="260" y="75" text-anchor="middle" class="sw-mono" font-size="9.2" fill="var(--muted)">+ cp.async micro-scales</text>

        <!-- Col 2 Bottom: SMEM 4-Stage Ring (Step 1 & 2) -->
        <rect x="182" y="106" width="156" height="68" rx="8" class="${cls(step === 1 || step === 2, "teal")}" />
        <text x="260" y="126" text-anchor="middle" font-size="11" font-weight="600" fill="var(--fg)">98 KiB SMEM Ring</text>
        ${stages}

        <!-- Col 3 Top: Consumer Tensor Cores (Step 2) -->
        <rect x="362" y="20" width="178" height="68" rx="8" class="${cls(step === 2, "active")}" />
        <text x="451" y="42" text-anchor="middle" font-size="11.5" font-weight="600" fill="var(--fg)">Warps 1–12 · Tensor Cores</text>
        <text x="451" y="60" text-anchor="middle" class="sw-mono" font-size="9" fill="var(--muted)">mma.sync...mxf4nvf4.m16n8k64</text>
        <text x="451" y="75" text-anchor="middle" class="sw-mono" font-size="9.2" fill="var(--muted)">0 global loads in K-loop</text>

        <!-- Col 3 Bottom: DP + Stream-K Epilogue (Step 3) -->
        <rect x="362" y="106" width="178" height="68" rx="8" class="${cls(step === 3, "plum")}" />
        <text x="451" y="128" text-anchor="middle" font-size="11.5" font-weight="600" fill="var(--fg)">DP + Stream-K Epilogue</text>
        <text x="451" y="146" text-anchor="middle" class="sw-mono" font-size="9.2" fill="var(--muted)">st.release / ld.acquire F32</text>
        <text x="451" y="161" text-anchor="middle" class="sw-mono" font-size="9.2" fill="var(--muted)">Coalesced STG.128 BF16</text>

        <!-- Col 4: SASS Audit (Step 5) -->
        <rect x="564" y="20" width="142" height="154" rx="8" class="${cls(step === 5, "ok")}" />
        <text x="635" y="45" text-anchor="middle" font-size="11.5" font-weight="600" fill="var(--fg)">SASS Audit Gate</text>
        <text x="635" y="66" text-anchor="middle" class="sw-mono" font-size="9.2" fill="var(--muted)">scripts/pdl_audit.py</text>
        <rect x="576" y="78" width="118" height="24" rx="4" class="sw-node--soft" />
        <text x="635" y="94" text-anchor="middle" class="sw-mono" font-size="9.2" font-weight="600" fill="var(--ok)">240/240 verified</text>
        <rect x="576" y="108" width="118" height="24" rx="4" class="sw-node--soft" />
        <text x="635" y="124" text-anchor="middle" class="sw-mono" font-size="9" fill="var(--fg)">0 pre-ACQBULK RW</text>
        <rect x="576" y="138" width="118" height="24" rx="4" class="sw-node--soft" />
        <text x="635" y="154" text-anchor="middle" class="sw-mono" font-size="9" fill="var(--fg)">STACK:0 LOCAL:0</text>

        <!-- Dataflow arrows -->
        <path d="M158 54 L180 54" class="${eCls(step === 0 || step === 1, "teal")}" marker-end="${step <= 1 ? "url(#pdl-arr-acc)" : "url(#pdl-arr)"}" />
        <path d="M260 88 L260 104" class="${eCls(step === 1, "teal")}" />
        <path d="M338 140 L350 140 L350 54 L360 54" class="${eCls(step === 2, "active")}" marker-end="${step === 2 ? "url(#pdl-arr-acc)" : "url(#pdl-arr)"}" />
        <path d="M451 88 L451 104" class="${eCls(step === 3, "plum")}" />
        <path d="M540 140 L562 140" class="${eCls(step === 5, "teal")}" />

        <!-- Bottom PDL Overlap Timeline (Step 4) -->
        <rect x="14" y="190" width="692" height="68" rx="8" class="${step === 4 ? "sw-node sw-node--amber" : "sw-node--soft sw-dim"}" />
        <text x="26" y="208" class="sw-mono" font-size="9.5" font-weight="600" fill="var(--fg)">PDL TIMELINE (Kernel N → Kernel N+1 Overlap)</text>

        <!-- Kernel N bar -->
        <rect x="26" y="216" width="230" height="16" rx="3" fill="var(--teal)" fill-opacity="0.35" stroke="var(--teal)" />
        <text x="141" y="227" text-anchor="middle" class="sw-mono" font-size="8.8" fill="var(--fg)">Kernel N compute</text>
        <rect x="256" y="216" width="136" height="16" rx="3" fill="var(--amber)" fill-opacity="0.45" stroke="var(--amber)" />
        <text x="324" y="227" text-anchor="middle" class="sw-mono" font-size="8.6" fill="var(--fg)">launch_dependents + epil.</text>

        <!-- Kernel N+1 bar overlapping epilogue -->
        <rect x="268" y="236" width="142" height="16" rx="3" fill="var(--accent-soft)" stroke="var(--accent)" />
        <text x="339" y="247" text-anchor="middle" class="sw-mono" font-size="8.6" fill="var(--fg)">RO weight preload</text>
        <rect x="410" y="236" width="76" height="16" rx="3" fill="var(--plum-soft)" stroke="var(--plum)" />
        <text x="448" y="247" text-anchor="middle" class="sw-mono" font-size="8.5" font-weight="600" fill="var(--fg)">ACQBULK</text>
        <rect x="486" y="236" width="206" height="16" rx="3" fill="var(--accent)" fill-opacity="0.3" stroke="var(--accent)" />
        <text x="589" y="247" text-anchor="middle" class="sw-mono" font-size="8.8" fill="var(--fg)">Kernel N+1 dependent compute</text>
      </svg>
    `;
  }

  createStepThrough({
    id: "step-blackwell-pdl",
    title: "Step-Through 2: Blackwell NVFP4 TMA Stream-K & PDL Audit",
    subtitle: "How Siphon hits 46,335 tok/s NVFP4 prefill and mathematically verifies zero race conditions across 240 CUDA kernels.",
    steps,
    renderSvg,
  });
}

/* ==========================================================================
   5. #step-batch-spec — Lossless Batched Speculative Decoding (B=1 -> B=128)
   ========================================================================== */

function mountStepBatchSpec() {
  const steps = [
    {
      short: "Phase A: Draft",
      title: "Phase A — Zero-Sync Batched MTP + PromptLookup",
      body: "On <code>self.stream</code>, the bundled MTP head runs <code>K</code> autoregressive draft steps completely on-GPU with zero host syncs, while per-stream <code>PromptLookup</code> checks a <code>7→15→31</code> trigram hash table for instant grounded drafts.",
      metrics: ["Zero Host Sync", "MTP K steps on GPU", "PromptLookup: 7→15→31"],
    },
    {
      short: "Pack Verify",
      title: "On-Device Contiguous Packing",
      body: "<code>qwen4_pack_batch_verify_tokens</code> compacts all active streams' root + <code>K</code> draft tokens into a single dense <code>B × (K + 1)</code> verify batch (capped at <code>≤ 256</code> rows) with zero CPU round-trips.",
      metrics: ["qwen4_pack_batch_verify_tokens", "Shape: B × (K+1)", "Cap: ≤ 256 rows"],
    },
    {
      short: "Phase B: Verify",
      title: "Phase B — Read-Only Target Verification",
      body: "The 35B target model scores all <code>B × (K + 1)</code> candidate tokens in one forward pass while keeping slot GDN/QSA/PLE state strictly read-only — recording per-slot deltas instead of mutating live state.",
      metrics: ["1 Target Forward Pass", "Read-Only Slot State", "Records GDN/QSA/PLE Deltas"],
    },
    {
      short: "Coupled Verify",
      title: "Single Host Sync & 100% Lossless Coupled Verification",
      body: "One lightweight host sync reads target vs. draft logits to accept prefixes via exact greedy match or deterministic coupled Gumbel-Max / residual racing (<code>mix64</code>), guaranteeing zero quality loss.",
      metrics: ["1 Sync / Round", "Exact Greedy or Gumbel-Max", "Deterministic mix64"],
    },
    {
      short: "Phase C Overlap",
      title: "Phase C — Concurrent commit_stream Replay",
      body: "Accepted tokens replay their multi-slot GDN, QSA, and PLE updates on dedicated <code>commit_stream</code> — overlapping both ragged MTP KV synchronization and the next round's Phase A drafting on <code>self.stream</code> (awaited before the next Phase B verify)!",
      metrics: ["commit_stream Replay", "Overlaps Ragged MTP Sync", "Overlaps Next Phase A"],
    },
    {
      short: "K=1 vs K=3..7",
      title: "Optimal Draft Depth Across Batch Regimes",
      body: "At <code>B = 1..32</code>, weight reads dominate so deeper drafts (<code>K = 3..7</code>) amortize HBM traffic to <code>9,204–13,368 tok/s</code>. At <code>B = 64..128</code>, MoE GEMMs become compute-bound so shallow <code>K = 1</code> keeps rows <code>≤ 256</code> and peaks at <code>12,040 tok/s</code>.",
      metrics: ["B=32 K=3..7: 9.2K–13.4K/s", "B=64 K=1: 10,784 tok/s", "B=128 K=1: 12,040 tok/s"],
    },
  ];

  function renderSvg(step) {
    const blk = (active, tone = "active") => (active ? `sw-node sw-node--${tone}` : "sw-node--soft sw-dim");
    const eCls = (active, tone = "active") => (active ? `sw-edge sw-edge--${tone}` : "sw-edge sw-dim");

    return `
      <svg class="sw-svg" viewBox="0 0 720 270" role="img" aria-label="Batched speculative decoding multi-stream timeline step ${step + 1}">
        <!-- Lane backgrounds -->
        <rect x="12" y="24" width="696" height="56" rx="7" class="sw-node--soft" />
        <rect x="12" y="92" width="696" height="56" rx="7" class="sw-node--soft" />
        <rect x="12" y="160" width="696" height="48" rx="7" class="sw-node--soft" />

        <!-- Lane Labels -->
        <text x="24" y="49" class="sw-mono" font-size="10.2" font-weight="600" fill="var(--fg)">self.stream</text>
        <text x="24" y="64" class="sw-mono" font-size="8.8" fill="var(--muted)">Main GPU</text>

        <text x="24" y="117" class="sw-mono" font-size="10.2" font-weight="600" fill="var(--fg)">commit_stream</text>
        <text x="24" y="132" class="sw-mono" font-size="8.8" fill="var(--muted)">State Replay</text>

        <text x="24" y="182" class="sw-mono" font-size="10.2" font-weight="600" fill="var(--fg)">aux_stream</text>
        <text x="24" y="196" class="sw-mono" font-size="8.8" fill="var(--muted)">PLE / Shared</text>

        <!-- Lane 1 blocks -->
        <rect x="122" y="32" width="132" height="40" rx="6" class="${blk(step === 0, "teal")}" />
        <text x="188" y="49" text-anchor="middle" font-size="10.2" font-weight="600" fill="var(--fg)">Phase A: MTP K</text>
        <text x="188" y="63" text-anchor="middle" class="sw-mono" font-size="8.5" fill="var(--muted)">+ PromptLookup</text>

        <rect x="262" y="32" width="84" height="40" rx="6" class="${blk(step === 1, "plum")}" />
        <text x="304" y="49" text-anchor="middle" font-size="10.2" font-weight="600" fill="var(--fg)">Pack</text>
        <text x="304" y="63" text-anchor="middle" class="sw-mono" font-size="8.5" fill="var(--muted)">B×(K+1)≤256</text>

        <rect x="354" y="32" width="124" height="40" rx="6" class="${blk(step === 2, "active")}" />
        <text x="416" y="49" text-anchor="middle" font-size="10.2" font-weight="600" fill="var(--fg)">Phase B: RO Verify</text>
        <text x="416" y="63" text-anchor="middle" class="sw-mono" font-size="8.5" fill="var(--muted)">35B Target · Δ only</text>

        <rect x="486" y="32" width="82" height="40" rx="6" class="${blk(step === 3, "amber")}" />
        <text x="527" y="49" text-anchor="middle" font-size="10" font-weight="600" fill="var(--fg)">Sync+Couple</text>
        <text x="527" y="63" text-anchor="middle" class="sw-mono" font-size="8.5" fill="var(--muted)">mix64 exact</text>

        <rect x="576" y="32" width="122" height="40" rx="6" class="${blk(step === 4, "teal")}" />
        <text x="637" y="49" text-anchor="middle" font-size="9.6" font-weight="600" fill="var(--fg)">Ragged Sync + A</text>
        <text x="637" y="63" text-anchor="middle" class="sw-mono" font-size="8.3" fill="var(--muted)">overlaps commit!</text>

        <!-- Lane 2: commit_stream Phase C aligned right under Ragged Sync + Next Phase A -->
        <rect x="546" y="100" width="152" height="40" rx="6" class="${blk(step === 4, "active")}" />
        <text x="622" y="117" text-anchor="middle" font-size="10.2" font-weight="600" fill="var(--fg)">Phase C: Multi-Slot Commit</text>
        <text x="622" y="131" text-anchor="middle" class="sw-mono" font-size="8.5" fill="var(--muted)">GDN + QSA + PLE replay</text>

        <!-- Lane 3: aux_stream -->
        <rect x="354" y="166" width="144" height="36" rx="6" class="${blk(step === 2, "teal")}" />
        <text x="426" y="182" text-anchor="middle" font-size="9.8" font-weight="600" fill="var(--fg)">L1 PLE Host Gather</text>
        <text x="426" y="195" text-anchor="middle" class="sw-mono" font-size="8.4" fill="var(--muted)">overlaps target verify</text>

        <rect x="546" y="166" width="152" height="36" rx="6" class="${blk(step === 4, "plum")}" />
        <text x="622" y="182" text-anchor="middle" font-size="9.8" font-weight="600" fill="var(--fg)">commit_done Event</text>
        <text x="622" y="195" text-anchor="middle" class="sw-mono" font-size="8.4" fill="var(--muted)">joined before next Phase B</text>

        <!-- Cross-stream event sync arrows -->
        <path d="M527 72 L527 120 L544 120" class="${eCls(step === 3 || step === 4, "active")}" />
        <path d="M527 120 L527 184 L544 184" class="${eCls(step === 4, "plum")}" />

        <!-- Bottom Regime Summary (Step 5) -->
        <rect x="12" y="220" width="340" height="38" rx="6" class="${step === 5 ? "sw-node sw-node--plum" : "sw-node--soft sw-dim"}" />
        <text x="182" y="236" text-anchor="middle" class="sw-mono" font-size="9.8" font-weight="600" fill="var(--fg)">B = 1..32 → K = 3..7 (Weight-Shared)</text>
        <text x="182" y="250" text-anchor="middle" class="sw-mono" font-size="9" fill="var(--muted)">9,204 tok/s code · 13,368 tok/s edit</text>

        <rect x="368" y="220" width="340" height="38" rx="6" class="${step === 5 ? "sw-node sw-node--active" : "sw-node--soft sw-dim"}" />
        <text x="538" y="236" text-anchor="middle" class="sw-mono" font-size="9.8" font-weight="600" fill="var(--fg)">B = 64..128 → K = 1 (Compute-Optimal)</text>
        <text x="538" y="250" text-anchor="middle" class="sw-mono" font-size="9" fill="var(--muted)">10,784–12,040 tok/s GPU · 8,331 tok/s 2M Host</text>
      </svg>
    `;
  }

  createStepThrough({
    id: "step-batch-spec",
    title: "Step-Through 3: Lossless Batched Speculative Decoding",
    subtitle: "How three CUDA streams overlap drafting, read-only verification, and state replay from B=1 to B=128.",
    steps,
    renderSvg,
  });
}

/* ==========================================================================
   6. #step-host-kv — 1M–2M Context Over PCIe Gen5 (--kv fp8-host)
   ========================================================================== */

function mountStepHostKv() {
  const steps = [
    {
      short: "Split Storage",
      title: "Split Storage: Pinned Host RAM + Compact GPU Indexer",
      body: "Each token's FP8-g32 K/V vectors (<code>10.625 KiB/tok</code> across 10 QSA layers) live in pinned 128 GB host RAM, while only a <code>0.625 KiB/tok</code> compressed group indexer resides in VRAM — cutting GPU KV footprint by <strong>18×</strong>.",
      metrics: ["Host RAM: 10.625 KiB/tok", "VRAM Index: 0.625 KiB/tok", "18× GPU KV Reduction"],
    },
    {
      short: "GPU Indexer",
      title: "GPU-Resident Sparse Indexer",
      body: "At every QSA layer, the GPU scores compressed 4-token groups entirely inside VRAM and selects only the <strong>top-512 groups</strong> (<code>2,048</code> tokens) needed for attention — never scanning host RAM linearly.",
      metrics: ["4-Token Groups", "Top-512 Selected", "2,048 Active Tokens"],
    },
    {
      short: "Dedup PCIe Stage",
      title: "Deduplicated PCIe Gen5 Staging",
      body: "<code>qwen4_qsa_stage_dedup_groups</code> deduplicates overlapping group indices across verify rows and calls <code>stage_kv_fp8</code>, bounding PCIe reads to a fixed <strong>21.25 MiB/tok/step</strong> across all 10 layers even at 1M context.",
      metrics: ["qwen4_qsa_stage_dedup_groups", "stage_kv_fp8", "Bounded 21.25 MiB/tok/step"],
    },
    {
      short: "split_gqa8 SMEM",
      title: "Double-Buffered split_gqa8 Attention",
      body: "<code>split_gqa8</code> double-buffers staged FP8 pages in SMEM (<code>s_kv[2][2][16][40]</code>), adapts split-K from <code>64 → 2</code> as batch size grows, and lifts FP8 to BF16 in a single <code>HMUL2</code> instruction.",
      metrics: ["s_kv[2][2][16][40]", "Adaptive Splits: 64 → 2", "Single-HMUL2 FP8→BF16"],
    },
    {
      short: "Deferred PDL",
      title: "Deferred pdl_trigger() Eliminates PCIe Stalls",
      body: "Firing PDL too early launched <code>16,384</code> <code>reduce_n</code> CTAs that contended with PCIe staging waves. Deferring <code>pdl_trigger()</code> removes the stall and unlocks <strong>8,331 tok/s</strong> at <code>B=128 × 16K</code> (2M aggregate context, 6.42 GiB VRAM free).",
      metrics: ["16,384 reduce_n CTAs Unblocked", "B=128 × 16K = 2M ctx", "8,331 tok/s · 6.42 GiB Free"],
    },
  ];

  function renderSvg(step) {
    const cls = (active, tone = "active") => (active ? `sw-node sw-node--${tone}` : "sw-node sw-dim");
    const eCls = (active, tone = "active") => (active ? `sw-edge sw-edge--${tone}` : "sw-edge sw-dim");

    return `
      <svg class="sw-svg" viewBox="0 0 720 260" role="img" aria-label="Host-KV PCIe Gen5 architecture step ${step + 1}">
        <defs>
          <marker id="hkv-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M0 1 L9 5 L0 9 z" fill="var(--border-strong)" />
          </marker>
          <marker id="hkv-arr-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M0 1 L9 5 L0 9 z" fill="var(--accent)" />
          </marker>
        </defs>

        <!-- Box 1: Pinned Host RAM -->
        <rect x="14" y="24" width="166" height="162" rx="8" class="${cls(step === 0 || step === 2, "teal")}" />
        <text x="97" y="48" text-anchor="middle" font-size="11.5" font-weight="600" fill="var(--fg)">Pinned Host RAM</text>
        <text x="97" y="65" text-anchor="middle" class="sw-mono" font-size="9.2" fill="var(--muted)">128 GB · 92 GiB pinned</text>
        <rect x="26" y="78" width="142" height="44" rx="5" class="sw-node--soft" />
        <text x="97" y="96" text-anchor="middle" class="sw-mono" font-size="9.4" font-weight="600" fill="var(--fg)">FP8-g32 K/V Pages</text>
        <text x="97" y="112" text-anchor="middle" class="sw-mono" font-size="9" fill="var(--muted)">10.625 KiB / tok</text>
        <rect x="26" y="132" width="142" height="40" rx="5" class="sw-node--soft" />
        <text x="97" y="149" text-anchor="middle" class="sw-mono" font-size="9" fill="var(--fg)">Up to 8.4M tokens</text>
        <text x="97" y="164" text-anchor="middle" class="sw-mono" font-size="8.8" fill="var(--muted)">(85 GiB host KV)</text>

        <!-- Box 2: PCIe Gen5 Bridge -->
        <rect x="202" y="62" width="102" height="86" rx="8" class="${cls(step === 2, "active")}" />
        <text x="253" y="85" text-anchor="middle" font-size="11" font-weight="600" fill="var(--fg)">PCIe Gen5</text>
        <text x="253" y="103" text-anchor="middle" class="sw-mono" font-size="9" fill="var(--muted)">Top-512 groups</text>
        <text x="253" y="119" text-anchor="middle" class="sw-mono" font-size="9" fill="var(--muted)">deduped reads</text>
        <text x="253" y="137" text-anchor="middle" class="sw-mono" font-size="9.2" font-weight="600" fill="var(--accent)">21.25 MiB/tok</text>

        <!-- Box 3: RTX 5090 VRAM (Indexer + Staging) -->
        <rect x="326" y="24" width="178" height="162" rx="8" class="sw-node--soft" />
        <text x="415" y="44" text-anchor="middle" class="sw-mono" font-size="9.5" font-weight="600" fill="var(--muted)">RTX 5090 VRAM (32 GiB)</text>

        <rect x="338" y="54" width="154" height="54" rx="6" class="${cls(step === 0 || step === 1, "plum")}" />
        <text x="415" y="74" text-anchor="middle" font-size="10.8" font-weight="600" fill="var(--fg)">Sparse Indexer</text>
        <text x="415" y="90" text-anchor="middle" class="sw-mono" font-size="8.8" fill="var(--muted)">0.625 KiB/tok · 4-tok grp</text>
        <text x="415" y="102" text-anchor="middle" class="sw-mono" font-size="8.8" fill="var(--muted)">picks 512 → 2,048 tok</text>

        <rect x="338" y="118" width="154" height="56" rx="6" class="${cls(step === 2, "active")}" />
        <text x="415" y="138" text-anchor="middle" font-size="10.8" font-weight="600" fill="var(--fg)">Dedup Staging</text>
        <text x="415" y="154" text-anchor="middle" class="sw-mono" font-size="8.6" fill="var(--muted)">stage_dedup_groups</text>
        <text x="415" y="167" text-anchor="middle" class="sw-mono" font-size="8.6" fill="var(--muted)">+ stage_kv_fp8</text>

        <!-- Box 4: SMEM & Attention -->
        <rect x="526" y="24" width="180" height="162" rx="8" class="sw-node--soft" />
        <text x="616" y="44" text-anchor="middle" class="sw-mono" font-size="9.5" font-weight="600" fill="var(--muted)">SMEM &amp; ATTENTION</text>

        <rect x="538" y="54" width="156" height="58" rx="6" class="${cls(step === 3, "amber")}" />
        <text x="616" y="73" text-anchor="middle" font-size="10.8" font-weight="600" fill="var(--fg)">split_gqa8</text>
        <text x="616" y="88" text-anchor="middle" class="sw-mono" font-size="8.6" fill="var(--muted)">s_kv[2][2][16][40]</text>
        <text x="616" y="102" text-anchor="middle" class="sw-mono" font-size="8.6" fill="var(--muted)">splits 64→2 · HMUL2 lift</text>

        <rect x="538" y="122" width="156" height="52" rx="6" class="${cls(step === 4, "ok")}" />
        <text x="616" y="141" text-anchor="middle" font-size="10.5" font-weight="600" fill="var(--fg)">Deferred pdl_trigger()</text>
        <text x="616" y="156" text-anchor="middle" class="sw-mono" font-size="8.5" fill="var(--muted)">keeps 16,384 reduce_n</text>
        <text x="616" y="168" text-anchor="middle" class="sw-mono" font-size="8.5" fill="var(--muted)">CTAs off PCIe path</text>

        <!-- Arrows -->
        <path d="M180 105 L200 105" class="${eCls(step === 2, "active")}" marker-end="${step === 2 ? "url(#hkv-arr-acc)" : "url(#hkv-arr)"}" />
        <path d="M304 105 L316 105 L316 146 L336 146" class="${eCls(step === 2, "active")}" marker-end="${step === 2 ? "url(#hkv-arr-acc)" : "url(#hkv-arr)"}" />
        <path d="M415 108 L415 117" class="${eCls(step === 1 || step === 2, "plum")}" />
        <path d="M492 146 L514 146 L514 83 L536 83" class="${eCls(step === 3, "active")}" marker-end="${step === 3 ? "url(#hkv-arr-acc)" : "url(#hkv-arr)"}" />
        <path d="M616 112 L616 121" class="${eCls(step === 4, "teal")}" />

        <!-- Bottom result strip -->
        <rect x="14" y="204" width="692" height="40" rx="7" class="${step === 4 ? "sw-node sw-node--ok" : "sw-node--soft sw-dim"}" />
        <text x="360" y="221" text-anchor="middle" class="sw-mono" font-size="10.2" font-weight="600" fill="var(--fg)">
          B = 128 × 16K = 2M Aggregate Context (--kv fp8-host --capacity 16384)
        </text>
        <text x="360" y="236" text-anchor="middle" class="sw-mono" font-size="9.2" fill="var(--muted)">
          8,331 tok/s Spec K=1 (65.1 tok/s/stream) · 6.42 GiB VRAM free · 100% lossless
        </text>
      </svg>
    `;
  }

  createStepThrough({
    id: "step-host-kv",
    title: "Step-Through 4: 1M–2M Context Over PCIe Gen5",
    subtitle: "How --kv fp8-host streams only 2,048 sparse tokens per step across PCIe without starving attention.",
    steps,
    renderSvg,
  });
}

/* ==========================================================================
   7. #widget-gdn-mantissa — GDN Mantissa Precision Cliff + Live Decay Sim
   ========================================================================== */

function mountGdnMantissa() {
  const root = document.getElementById("widget-gdn-mantissa");
  if (!root || root.dataset.mounted === "true") return;
  root.dataset.mounted = "true";
  ensureCard(root);

  const MEASURED = [
    { name: "FP32 (23-bit mantissa)", recall: 46.98, nll: 5.16, edit: "128/128", tone: "teal", tag: "Reference" },
    { name: "FP16 (10-bit · default)", recall: 45.86, nll: 5.26, edit: "128/128", tone: "accent", tag: "Default" },
    { name: "BF16 (7-bit mantissa)", recall: 35.58, nll: 6.30, edit: "128/128", tone: "amber", tag: "-10.3 pp" },
    { name: "FP8 E4M3 (3-bit · opt-in)", recall: 7.42, nll: 9.70, edit: "128/128", tone: "plum", tag: "Collapse" },
  ];

  // Exact IEEE / OCP float quantizers for decay simulation
  const f32Buf = new Float32Array(1);
  const u32Buf = new Uint32Array(f32Buf.buffer);

  function roundTiesToEven(r) {
    const f = Math.floor(r);
    const diff = r - f;
    if (diff > 0.5) return f + 1;
    if (diff < 0.5) return f;
    return f % 2 === 0 ? f : f + 1;
  }

  function quantBF16(x) {
    if (x === 0) return 0;
    f32Buf[0] = x;
    let u = u32Buf[0];
    const lsb = (u >>> 16) & 1;
    u = (u + 0x7fff + lsb) & 0xffff0000;
    u32Buf[0] = u;
    return f32Buf[0];
  }

  function quantFP16(x) {
    if (x <= 0) return 0;
    if (x >= 65504) return 65504;
    const exp = Math.floor(Math.log2(x));
    if (exp < -25) return 0;
    const e = Math.max(exp, -14);
    const step = Math.pow(2, e - 10);
    return Math.min(65504, roundTiesToEven(x / step) * step);
  }

  // Dynamic-scale E4M3 FP8 with a pinned large column neighbor (scale held fixed at 1.0)
  function quantE4M3FixedScale(x) {
    if (x <= 0) return 0;
    if (x >= 448) return 448;
    const exp = Math.floor(Math.log2(x));
    if (exp < -10) return 0;
    const e = Math.max(exp, -6);
    const step = Math.pow(2, e - 3);
    return Math.min(448, roundTiesToEven(x / step) * step);
  }

  let gamma = 0.985;
  let stepsT = 512;
  let yScale = "linear"; // "linear" | "log"

  function simulate(g, T) {
    const sampleCount = 128;
    const stride = Math.max(1, Math.floor(T / sampleCount));
    const pts = { fp32: [], fp16: [], bf16: [], fp8: [], ts: [] };

    let s32 = 1.0;
    let s16 = 1.0;
    let sbf = 1.0;
    let s8 = 1.0;

    pts.ts.push(0);
    pts.fp32.push(s32);
    pts.fp16.push(s16);
    pts.bf16.push(sbf);
    pts.fp8.push(s8);

    for (let t = 1; t <= T; t++) {
      s32 = Math.fround(s32 * g);
      s16 = quantFP16(s16 * g);
      sbf = quantBF16(sbf * g);
      s8 = quantE4M3FixedScale(s8 * g);

      if (t % stride === 0 || t === T) {
        pts.ts.push(t);
        pts.fp32.push(s32);
        pts.fp16.push(s16);
        pts.bf16.push(sbf);
        pts.fp8.push(s8);
      }
    }

    return {
      pts,
      final: { fp32: s32, fp16: s16, bf16: sbf, fp8: s8 },
    };
  }

  function formatVal(v) {
    if (v === 0) return "0.000";
    if (v >= 0.01) return v.toFixed(4);
    return v.toExponential(2);
  }

  function formatError(val, ref) {
    if (ref < 1e-6) {
      const absErr = Math.abs(val - ref);
      return absErr < 1e-5 ? `|Δ| ${absErr.toExponential(1)}` : `stalled (${formatVal(val)})`;
    }
    const rel = ((val - ref) / ref) * 100;
    if (Math.abs(rel) > 999) {
      return `${(val / ref).toFixed(1)}× ref`;
    }
    const sign = rel >= 0 ? "+" : "";
    return `${sign}${rel.toFixed(2)}% rel`;
  }

  function buildChartSvg(sim, T) {
    const W = 640;
    const H = 220;
    const padL = 48;
    const padR = 16;
    const padT = 16;
    const padB = 34;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const mapX = (t) => padL + (t / T) * plotW;
    const mapY = (v) => {
      if (yScale === "log") {
        const clamped = Math.max(1e-4, Math.min(1, v));
        const norm = (Math.log10(clamped) - (-4)) / 4; // 0..1
        return padT + (1 - norm) * plotH;
      }
      const clamped = Math.max(0, Math.min(1, v));
      return padT + (1 - clamped) * plotH;
    };

    const toPath = (arr) =>
      arr
        .map((v, i) => `${i === 0 ? "M" : "L"}${mapX(sim.pts.ts[i]).toFixed(1)} ${mapY(v).toFixed(1)}`)
        .join(" ");

    const yTicks = yScale === "log"
      ? [
          { v: 1, label: "1.0" },
          { v: 0.1, label: "10⁻¹" },
          { v: 0.01, label: "10⁻²" },
          { v: 0.001, label: "10⁻³" },
          { v: 0.0001, label: "10⁻⁴" },
        ]
      : [
          { v: 1, label: "1.00" },
          { v: 0.75, label: "0.75" },
          { v: 0.5, label: "0.50" },
          { v: 0.25, label: "0.25" },
          { v: 0, label: "0.00" },
        ];

    const xTicks = [0, 0.25, 0.5, 0.75, 1].map((frac) => ({
      t: Math.round(T * frac),
      x: padL + frac * plotW,
    }));

    const frozen = sim.final.fp8 > 0.5 && (1 - gamma) < 0.0625;

    return `
      <svg class="sw-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="GDN recurrent decay simulation across FP32, FP16, BF16, and E4M3 FP8">
        <!-- Grid lines -->
        ${yTicks.map((tk) => {
          const y = mapY(tk.v).toFixed(1);
          return `
            <line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="var(--border)" stroke-width="1" stroke-dasharray="${tk.v === 0 ? "" : "3 3"}" />
            <text x="${padL - 7}" y="${Number(y) + 3.5}" text-anchor="end" class="sw-mono" font-size="9.5" fill="var(--muted)">${tk.label}</text>
          `;
        }).join("")}

        ${xTicks.map((tk) => `
          <line x1="${tk.x.toFixed(1)}" y1="${padT}" x2="${tk.x.toFixed(1)}" y2="${H - padB}" stroke="var(--border)" stroke-width="0.75" opacity="0.55" />
          <text x="${tk.x.toFixed(1)}" y="${H - 12}" text-anchor="middle" class="sw-mono" font-size="9.5" fill="var(--muted)">${tk.t}</text>
        `).join("")}

        <text x="${padL + plotW / 2}" y="${H - 1}" text-anchor="middle" class="sw-mono" font-size="9" fill="var(--muted)">Recurrent steps t (s_t = γ · s_{t-1}, s_0 = 1.0)</text>

        <!-- Curves: FP32 reference (thick teal), FP16 (dashed accent), BF16 (amber), E4M3 FP8 (plum) -->
        <path d="${toPath(sim.pts.fp32)}" fill="none" stroke="var(--teal)" stroke-width="3" opacity="0.85" />
        <path d="${toPath(sim.pts.fp16)}" fill="none" stroke="var(--accent)" stroke-width="2" stroke-dasharray="5 3" />
        <path d="${toPath(sim.pts.bf16)}" fill="none" stroke="var(--amber)" stroke-width="2" />
        <path d="${toPath(sim.pts.fp8)}" fill="none" stroke="var(--plum)" stroke-width="2.5" />

        ${frozen ? `
          <rect x="${W - 226}" y="${mapY(sim.final.fp8) + 8}" width="202" height="22" rx="4" fill="var(--plum-soft)" stroke="var(--plum)" stroke-width="1" />
          <text x="${W - 125}" y="${mapY(sim.final.fp8) + 22}" text-anchor="middle" class="sw-mono" font-size="9.2" font-weight="600" fill="var(--fg)">
            E4M3 frozen at ${sim.final.fp8.toFixed(3)} (1−γ &lt; 0.0625)
          </text>
        ` : ""}
      </svg>
    `;
  }

  function render() {
    const sim = simulate(gamma, stepsT);
    const delta = 1 - gamma;
    const isFreezeZone = delta < 0.0625;

    const measuredHtml = MEASURED.map((m) => {
      const pct = Math.max(2, (m.recall / 50) * 100);
      return `
        <div class="bar-row">
          <div class="bar-label">
            ${escapeHtml(m.name)}
            <span class="sw-bar-sub">NLL ${m.nll.toFixed(2)} · edit 128-tok: ${m.edit} exact</span>
          </div>
          <div class="bar-track" role="img" aria-label="${escapeHtml(m.name)} recall ${m.recall}%">
            <div class="bar-fill bar-fill--${m.tone}" style="width:${pct.toFixed(1)}%"></div>
          </div>
          <div class="bar-val">${m.recall.toFixed(2)}%</div>
        </div>
      `;
    }).join("");

    root.innerHTML = `
      <div class="widget-header">
        <h3 class="widget-title">The GDN Mantissa Precision Cliff &amp; Live Decay Simulator</h3>
        <p class="widget-subtitle">Why short 128-token decodes look 100% lossless in FP8 while 4K long-context recall collapses from 45.86% to 7.42%.</p>
      </div>

      <div class="sw-gdn-split">
        <!-- Panel 1: Measured ctx4k Recall & NLL -->
        <div class="sw-gdn-panel">
          <div class="sw-panel-head">
            <h4 class="sw-panel-title">Measured ctx4k (4,095 positions) Top-1 Recall &amp; NLL</h4>
            <span class="status-badge--ok">All 4 formats pass edit 128/128 exact</span>
          </div>
          <div class="bar-list">${measuredHtml}</div>
        </div>

        <!-- Panel 2: Live Decay Stalling Simulator -->
        <div class="sw-gdn-panel">
          <div class="sw-panel-head">
            <h4 class="sw-panel-title">Live Recurrent Decay Stalling Simulator (sₜ = γ · sₜ₋₁)</h4>
            <div class="calc-seg-group" role="group" aria-label="Y-axis scale">
              <button type="button" class="calc-seg-btn" data-yscale="linear" aria-pressed="${yScale === "linear"}">Linear Y</button>
              <button type="button" class="calc-seg-btn" data-yscale="log" aria-pressed="${yScale === "log"}">Log Y (10⁻⁴–1)</button>
            </div>
          </div>

          <div class="sw-slider-row">
            <div class="calc-control">
              <label for="sw-gdn-gamma">
                Decay γ (1 − γ = ${delta.toFixed(3)})
                <span>γ = ${gamma.toFixed(3)} ${isFreezeZone ? "· E4M3 Stall Zone" : "· E4M3 Active"}</span>
              </label>
              <input id="sw-gdn-gamma" type="range" min="0.900" max="0.995" step="0.001" value="${gamma.toFixed(3)}" />
            </div>
            <div class="calc-control">
              <label for="sw-gdn-steps">
                Recurrent Steps T
                <span>T = ${stepsT}</span>
              </label>
              <input id="sw-gdn-steps" type="range" min="64" max="2048" step="64" value="${stepsT}" />
            </div>
          </div>

          <div class="sw-legend" style="margin-bottom:0.55rem">
            <span class="sw-legend-item"><span class="sw-dot" style="background:var(--teal)"></span>FP32 (23b ref)</span>
            <span class="sw-legend-item"><span class="sw-dot" style="background:var(--accent)"></span>FP16 (10b · dashed)</span>
            <span class="sw-legend-item"><span class="sw-dot" style="background:var(--amber)"></span>BF16 (7b)</span>
            <span class="sw-legend-item"><span class="sw-dot" style="background:var(--plum)"></span>E4M3 FP8 (3b · pinned col scale)</span>
          </div>

          <div class="step-stage" style="padding:0.75rem;min-height:auto">
            ${buildChartSvg(sim, stepsT)}
          </div>

          <div class="sw-sim-stats">
            <div class="sw-sim-stat">
              <div class="sw-sim-stat-name"><span class="sw-dot" style="background:var(--teal)"></span>FP32 (23b)</div>
              <div class="sw-sim-stat-val">${formatVal(sim.final.fp32)}</div>
              <div class="sw-sim-stat-err">exact reference</div>
            </div>
            <div class="sw-sim-stat">
              <div class="sw-sim-stat-name"><span class="sw-dot" style="background:var(--accent)"></span>FP16 (10b)</div>
              <div class="sw-sim-stat-val">${formatVal(sim.final.fp16)}</div>
              <div class="sw-sim-stat-err">${escapeHtml(formatError(sim.final.fp16, sim.final.fp32))}</div>
            </div>
            <div class="sw-sim-stat">
              <div class="sw-sim-stat-name"><span class="sw-dot" style="background:var(--amber)"></span>BF16 (7b)</div>
              <div class="sw-sim-stat-val">${formatVal(sim.final.bf16)}</div>
              <div class="sw-sim-stat-err">${escapeHtml(formatError(sim.final.bf16, sim.final.fp32))}</div>
            </div>
            <div class="sw-sim-stat">
              <div class="sw-sim-stat-name"><span class="sw-dot" style="background:var(--plum)"></span>FP8 E4M3 (3b)</div>
              <div class="sw-sim-stat-val">${formatVal(sim.final.fp8)}</div>
              <div class="sw-sim-stat-err">${escapeHtml(formatError(sim.final.fp8, sim.final.fp32))}</div>
            </div>
          </div>
        </div>
      </div>

      <p class="widget-footnote">
        With a pinned large column neighbor holding the per-column FP8 scale fixed, E4M3's 3-bit mantissa cannot represent steps smaller than half-ULP: once <code>1 − γ &lt; 0.0625</code> (<code>γ &gt; 0.9375</code>), decay stalls flat while FP16 (10-bit mantissa) tracks FP32 closely — which is why Siphon defaults to <code>--gdn-state fp16</code>.
      </p>
    `;

    const gammaInput = root.querySelector("#sw-gdn-gamma");
    const stepsInput = root.querySelector("#sw-gdn-steps");
    if (gammaInput) {
      gammaInput.addEventListener("input", (e) => {
        gamma = Number(e.target.value);
        updateSimulatorLive();
      });
    }
    if (stepsInput) {
      stepsInput.addEventListener("input", (e) => {
        stepsT = Number(e.target.value);
        updateSimulatorLive();
      });
    }
    root.querySelectorAll("[data-yscale]").forEach((btn) => {
      btn.addEventListener("click", () => {
        yScale = btn.dataset.yscale;
        render();
      });
    });
  }

  // Smooth live DOM updates while dragging range sliders without losing input focus
  function updateSimulatorLive() {
    const sim = simulate(gamma, stepsT);
    const delta = 1 - gamma;
    const isFreezeZone = delta < 0.0625;

    const gammaLabel = root.querySelector('label[for="sw-gdn-gamma"]');
    if (gammaLabel) {
      gammaLabel.innerHTML = `Decay γ (1 − γ = ${delta.toFixed(3)}) <span>γ = ${gamma.toFixed(3)} ${isFreezeZone ? "· E4M3 Stall Zone" : "· E4M3 Active"}</span>`;
    }
    const stepsLabel = root.querySelector('label[for="sw-gdn-steps"]');
    if (stepsLabel) {
      stepsLabel.innerHTML = `Recurrent Steps T <span>T = ${stepsT}</span>`;
    }

    const stage = root.querySelector(".step-stage");
    if (stage) {
      stage.innerHTML = buildChartSvg(sim, stepsT);
    }

    const stats = root.querySelectorAll(".sw-sim-stat");
    if (stats.length === 4) {
      const entries = [
        [sim.final.fp32, "exact reference"],
        [sim.final.fp16, formatError(sim.final.fp16, sim.final.fp32)],
        [sim.final.bf16, formatError(sim.final.bf16, sim.final.fp32)],
        [sim.final.fp8, formatError(sim.final.fp8, sim.final.fp32)],
      ];
      entries.forEach(([v, err], i) => {
        const valEl = stats[i].querySelector(".sw-sim-stat-val");
        const errEl = stats[i].querySelector(".sw-sim-stat-err");
        if (valEl) valEl.textContent = formatVal(v);
        if (errEl) errEl.textContent = err;
      });
    }
  }

  render();
}

/* ==========================================================================
   Bootstrap
   ========================================================================== */

export function initWidgets() {
  injectWidgetStyles();
  mountBenchmarks();
  mountCalculator();
  mountStepArchitecture();
  mountStepBlackwellPdl();
  mountStepBatchSpec();
  mountStepHostKv();
  mountGdnMantissa();
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", initWidgets, { once: true });
} else {
  initWidgets();
}
