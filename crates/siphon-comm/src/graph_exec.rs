//! Multi-rank `siphon-graph` execution supporting [`OpKind::AllReduce`] and
//! [`OpKind::KvTransfer`] over any [`CollectiveComm`] and [`KvTransport`].

use std::collections::HashMap;

use anyhow::{Context as _, Result, bail, ensure};
use siphon::graph::{
    BackendCaps, BufferKind, DEFAULT_BUFFER_ALIGN, DType, GraphBackend, GraphInputs, GraphOutputs,
    KvTransferDirection, MemoryPlan, ModelGraph, Node, OpKind, ReferenceCpuBackend, Shape,
    TensorData, TensorId, plan_memory,
};

use crate::{
    collective::{CollectiveComm, ReduceOp},
    kv::{KvTransport, RegionId, RemoteKey, TransferStatus},
};

/// Optional KV-cache transfer binding for [`OpKind::KvTransfer`] nodes inside a [`ModelGraph`].
pub struct KvTransferBinding<'a> {
    /// Transport used to execute [`KvTransferDirection::Send`] writes.
    pub transport: Option<&'a mut dyn KvTransport>,
    /// Registered local region handle used for [`KvTransferDirection::Send`].
    pub local_region: Option<RegionId>,
    /// Remote peer key used for [`KvTransferDirection::Send`].
    pub remote_key: Option<RemoteKey>,
    /// Backing host buffer populated by a sender (read during [`KvTransferDirection::Recv`])
    /// or staged into before [`KvTransferDirection::Send`].
    pub staging_buffer: &'a mut [u8],
}

/// [`GraphBackend`] executing canonical & fused `siphon-graph` ops on the planned activation
/// arena while dispatching [`OpKind::AllReduce`] to a [`CollectiveComm`] and
/// [`OpKind::KvTransfer`] to an optional [`KvTransferBinding`].
pub struct DistributedGraphBackend<'a, C: CollectiveComm + ?Sized> {
    comm: &'a C,
    kv: Option<KvTransferBinding<'a>>,
    caps: BackendCaps,
}

impl<'a, C: CollectiveComm + ?Sized> DistributedGraphBackend<'a, C> {
    /// Creates a distributed graph backend bound to collective communicator `comm`.
    #[must_use]
    pub fn new(comm: &'a C) -> Self {
        Self {
            comm,
            kv: None,
            caps: BackendCaps::cpu_simd(),
        }
    }

    /// Attaches a [`KvTransferBinding`] for executing [`OpKind::KvTransfer`] graph nodes.
    #[must_use]
    pub fn with_kv_binding(mut self, kv: KvTransferBinding<'a>) -> Self {
        self.kv = Some(kv);
        self
    }

    /// Overrides the advertised [`BackendCaps`].
    #[must_use]
    pub const fn with_caps(mut self, caps: BackendCaps) -> Self {
        self.caps = caps;
        self
    }
}

impl<C: CollectiveComm + ?Sized> GraphBackend for DistributedGraphBackend<'_, C> {
    fn name(&self) -> &'static str {
        "siphon-comm-distributed"
    }

    fn caps(&self) -> BackendCaps {
        self.caps
    }

    fn execute(
        &mut self,
        graph: &ModelGraph,
        plan: &MemoryPlan,
        inputs: &GraphInputs,
    ) -> Result<GraphOutputs> {
        graph.validate()?;
        plan.verify_no_overlap()?;
        ensure!(
            inputs.batch == plan.batch && inputs.seq_len == plan.seq_len,
            "input dims ({}, {}) do not match memory plan ({}, {})",
            inputs.batch,
            inputs.seq_len,
            plan.batch,
            plan.seq_len
        );

        let mut arena = vec![0u8; plan.arena_bytes];
        let mut ref_backend = ReferenceCpuBackend::with_caps(self.caps);

        for node in &graph.nodes {
            match &node.op {
                OpKind::AllReduce { world_size } => {
                    ensure!(
                        self.comm.world_size() == *world_size,
                        "AllReduce node {} expects world_size={}, communicator has {}",
                        node.label,
                        world_size,
                        self.comm.world_size()
                    );
                    let mut data = read_f32(graph, plan, inputs, &arena, node.inputs[0])?;
                    self.comm.all_reduce_f32(&mut data, ReduceOp::Sum)?;
                    write_f32(plan, &mut arena, node.outputs[0], &data)?;
                }
                OpKind::KvTransfer { direction } => {
                    self.exec_kv_transfer(graph, plan, inputs, &mut arena, node, *direction)?;
                }
                _ => {
                    exec_single_node_via_ref(
                        &mut ref_backend,
                        graph,
                        plan,
                        inputs,
                        &mut arena,
                        node,
                    )?;
                }
            }
        }

        let mut outputs = HashMap::new();
        for &out_id in &graph.outputs {
            let desc = graph.tensor(out_id);
            let data = match desc.dtype {
                DType::U32 => TensorData::U32(read_u32(graph, plan, inputs, &arena, out_id)?),
                _ => TensorData::F32(read_f32(graph, plan, inputs, &arena, out_id)?),
            };
            outputs.insert(out_id, data);
        }

        Ok(GraphOutputs { tensors: outputs })
    }
}

impl<C: CollectiveComm + ?Sized> DistributedGraphBackend<'_, C> {
    fn exec_kv_transfer(
        &mut self,
        graph: &ModelGraph,
        plan: &MemoryPlan,
        inputs: &GraphInputs,
        arena: &mut [u8],
        node: &Node,
        direction: KvTransferDirection,
    ) -> Result<()> {
        let kv = self.kv.as_mut().with_context(|| {
            format!("KvTransfer node {} requires KvTransferBinding", node.label)
        })?;
        match direction {
            KvTransferDirection::Send => {
                let data = read_f32(graph, plan, inputs, arena, node.inputs[0])?;
                let byte_len = data.len() * 4;
                ensure!(
                    byte_len <= kv.staging_buffer.len(),
                    "KvTransfer Send payload {byte_len} B exceeds staging buffer {} B",
                    kv.staging_buffer.len()
                );
                for (chunk, &val) in kv.staging_buffer[..byte_len]
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(&data)
                {
                    *chunk = val.to_le_bytes();
                }
                let transport = kv
                    .transport
                    .as_deref_mut()
                    .context("KvTransfer Send requires a KvTransport")?;
                let local_region = kv
                    .local_region
                    .context("KvTransfer Send requires local_region")?;
                let remote_key = kv
                    .remote_key
                    .context("KvTransfer Send requires remote_key")?;
                let tid = transport.write_kv_pages(local_region, 0, remote_key, 0, byte_len)?;
                match transport.poll(tid)? {
                    TransferStatus::Completed => {}
                    TransferStatus::Pending => {
                        bail!("KvTransfer Send {tid:?} remained pending after write")
                    }
                    TransferStatus::Failed(msg) => bail!("KvTransfer Send failed: {msg}"),
                }
                if let Some(&out_id) = node.outputs.first() {
                    write_f32(plan, arena, out_id, &data)?;
                }
                Ok(())
            }
            KvTransferDirection::Recv => {
                let out_id = *node
                    .outputs
                    .first()
                    .context("KvTransfer Recv node has no output tensor")?;
                let alloc = plan.arena.get(out_id).with_context(|| {
                    format!("KvTransfer Recv output {out_id} missing from plan")
                })?;
                ensure!(
                    alloc.byte_size <= kv.staging_buffer.len(),
                    "KvTransfer Recv expects {} B, staging buffer has {} B",
                    alloc.byte_size,
                    kv.staging_buffer.len()
                );
                ensure!(
                    alloc.byte_size.is_multiple_of(4),
                    "KvTransfer Recv output size {} not divisible by 4",
                    alloc.byte_size
                );
                let values: Vec<f32> = kv.staging_buffer[..alloc.byte_size]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&c| f32::from_le_bytes(c))
                    .collect();
                write_f32(plan, arena, out_id, &values)?;
                Ok(())
            }
        }
    }
}

fn exec_single_node_via_ref(
    ref_backend: &mut ReferenceCpuBackend,
    graph: &ModelGraph,
    plan: &MemoryPlan,
    inputs: &GraphInputs,
    arena: &mut [u8],
    node: &Node,
) -> Result<()> {
    let mut sub = ModelGraph::new(&node.label);
    let mut sub_inputs = GraphInputs {
        batch: inputs.batch,
        seq_len: inputs.seq_len,
        tensors: HashMap::new(),
        weights: HashMap::new(),
    };

    let mut mapped_inputs = Vec::with_capacity(node.inputs.len());
    for &in_id in &node.inputs {
        let desc = graph.tensor(in_id);
        match desc.kind {
            BufferKind::Weight => {
                let key = desc.weight_key.clone().unwrap_or_else(|| desc.name.clone());
                let w = inputs
                    .weights
                    .get(&key)
                    .or_else(|| inputs.weights.get(&desc.name))
                    .cloned()
                    .with_context(|| format!("missing weight {key:?} for node {}", node.label))?;
                let sub_id = sub.add_weight(
                    &desc.name,
                    desc.dtype,
                    desc.shape.clone(),
                    Some(key.clone()),
                );
                sub_inputs.weights.insert(key, w);
                mapped_inputs.push(sub_id);
            }
            BufferKind::Input | BufferKind::Activation | BufferKind::Output => {
                let sub_id = sub.add_input(&desc.name, desc.dtype, desc.shape.clone());
                let data = match desc.dtype {
                    DType::U32 => TensorData::U32(read_u32(graph, plan, inputs, arena, in_id)?),
                    _ => TensorData::F32(read_f32(graph, plan, inputs, arena, in_id)?),
                };
                sub_inputs.tensors.insert(sub_id, data);
                mapped_inputs.push(sub_id);
            }
            BufferKind::KvCache | BufferKind::RecurrentState => {
                let sub_id = sub.add_tensor(
                    &desc.name,
                    desc.dtype,
                    desc.shape.clone(),
                    desc.kind,
                    None,
                    desc.align,
                );
                mapped_inputs.push(sub_id);
            }
        }
    }

    let mut mapped_outputs = Vec::with_capacity(node.outputs.len());
    for &out_id in &node.outputs {
        let desc = graph.tensor(out_id);
        let sub_id = sub.add_activation(&desc.name, desc.dtype, desc.shape.clone());
        sub.mark_output(sub_id);
        mapped_outputs.push(sub_id);
    }

    sub.add_node(
        node.op.clone(),
        mapped_inputs,
        mapped_outputs.clone(),
        node.layer,
        &node.label,
    );

    let sub_plan = plan_memory(&sub, inputs.batch, inputs.seq_len, DEFAULT_BUFFER_ALIGN)?;
    let sub_out = ref_backend.execute(&sub, &sub_plan, &sub_inputs)?;

    for (&orig_out_id, &sub_out_id) in node.outputs.iter().zip(&mapped_outputs) {
        let data = sub_out
            .tensors
            .get(&sub_out_id)
            .with_context(|| format!("subgraph missing output {sub_out_id}"))?;
        match data {
            TensorData::F32(v) => write_f32(plan, arena, orig_out_id, v)?,
            TensorData::U32(v) => write_u32(plan, arena, orig_out_id, v)?,
            TensorData::I32(_) => bail!("I32 activation writes are not supported"),
        }
    }
    Ok(())
}

fn read_f32(
    graph: &ModelGraph,
    plan: &MemoryPlan,
    inputs: &GraphInputs,
    arena: &[u8],
    id: TensorId,
) -> Result<Vec<f32>> {
    let desc = graph.tensor(id);
    match desc.kind {
        BufferKind::Input => inputs
            .tensors
            .get(&id)
            .with_context(|| format!("missing graph input {id} ({})", desc.name))?
            .as_f32()
            .map(<[f32]>::to_vec),
        BufferKind::Activation | BufferKind::Output => {
            let alloc = plan
                .arena
                .get(id)
                .with_context(|| format!("activation {id} ({}) missing from arena", desc.name))?;
            let bytes = &arena[alloc.offset..alloc.offset + alloc.byte_size];
            ensure!(
                bytes.len().is_multiple_of(4),
                "f32 activation {} byte_size {} not divisible by 4",
                desc.name,
                bytes.len()
            );
            Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect())
        }
        other => bail!(
            "unsupported read_f32 buffer kind {other:?} for {}",
            desc.name
        ),
    }
}

fn read_u32(
    graph: &ModelGraph,
    plan: &MemoryPlan,
    inputs: &GraphInputs,
    arena: &[u8],
    id: TensorId,
) -> Result<Vec<u32>> {
    let desc = graph.tensor(id);
    match desc.kind {
        BufferKind::Input => inputs
            .tensors
            .get(&id)
            .with_context(|| format!("missing graph input {id} ({})", desc.name))?
            .as_u32()
            .map(<[u32]>::to_vec),
        BufferKind::Activation | BufferKind::Output => {
            let alloc = plan
                .arena
                .get(id)
                .with_context(|| format!("activation {id} ({}) missing from arena", desc.name))?;
            let bytes = &arena[alloc.offset..alloc.offset + alloc.byte_size];
            ensure!(
                bytes.len().is_multiple_of(4),
                "u32 activation {} byte_size {} not divisible by 4",
                desc.name,
                bytes.len()
            );
            Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| u32::from_le_bytes(c))
                .collect())
        }
        other => bail!(
            "unsupported read_u32 buffer kind {other:?} for {}",
            desc.name
        ),
    }
}

fn write_f32(plan: &MemoryPlan, arena: &mut [u8], id: TensorId, data: &[f32]) -> Result<()> {
    let alloc = plan
        .arena
        .get(id)
        .with_context(|| format!("activation {id} missing from memory plan"))?;
    let expected = data.len() * 4;
    ensure!(
        alloc.byte_size == expected,
        "arena write mismatch for {id} ({}): planned {} B, writing {} B",
        alloc.name,
        alloc.byte_size,
        expected
    );
    let dst = &mut arena[alloc.offset..alloc.offset + alloc.byte_size];
    for (chunk, &val) in dst.as_chunks_mut::<4>().0.iter_mut().zip(data) {
        *chunk = val.to_le_bytes();
    }
    Ok(())
}

fn write_u32(plan: &MemoryPlan, arena: &mut [u8], id: TensorId, data: &[u32]) -> Result<()> {
    let alloc = plan
        .arena
        .get(id)
        .with_context(|| format!("activation {id} missing from memory plan"))?;
    let expected = data.len() * 4;
    ensure!(
        alloc.byte_size == expected,
        "arena write mismatch for {id} ({}): planned {} B, writing {} B",
        alloc.name,
        alloc.byte_size,
        expected
    );
    let dst = &mut arena[alloc.offset..alloc.offset + alloc.byte_size];
    for (chunk, &val) in dst.as_chunks_mut::<4>().0.iter_mut().zip(data) {
        *chunk = val.to_le_bytes();
    }
    Ok(())
}

/// Builds a 2-rank Tensor-Parallel SwiGLU MLP graph shard:
/// `x -> Linear(gate_shard) & Linear(up_shard) -> SiluMul -> Linear(down_shard) -> AllReduce(world_size)`.
#[must_use]
pub fn build_tp_swiglu_graph(
    hidden_size: usize,
    shard_intermediate: usize,
    world_size: usize,
) -> (ModelGraph, TensorId, TensorId) {
    let mut g = ModelGraph::new("tp_swiglu_mlp");
    let x = g.add_input("x", DType::F32, Shape::tokens(hidden_size));
    let w_gate = g.add_weight(
        "w_gate",
        DType::F32,
        Shape::matrix(shard_intermediate, hidden_size),
        Some("w_gate".to_owned()),
    );
    let w_up = g.add_weight(
        "w_up",
        DType::F32,
        Shape::matrix(shard_intermediate, hidden_size),
        Some("w_up".to_owned()),
    );
    let w_down = g.add_weight(
        "w_down",
        DType::F32,
        Shape::matrix(hidden_size, shard_intermediate),
        Some("w_down".to_owned()),
    );

    let gate = g.add_activation("gate", DType::F32, Shape::tokens(shard_intermediate));
    let up = g.add_activation("up", DType::F32, Shape::tokens(shard_intermediate));
    let act = g.add_activation("act", DType::F32, Shape::tokens(shard_intermediate));
    let partial = g.add_activation("partial", DType::F32, Shape::tokens(hidden_size));
    let reduced = g.add_activation("reduced", DType::F32, Shape::tokens(hidden_size));

    g.add_node(
        OpKind::Linear {
            in_features: hidden_size,
            out_features: shard_intermediate,
            weight_dtype: DType::F32,
            has_bias: false,
        },
        vec![x, w_gate],
        vec![gate],
        Some(0),
        "gate_proj",
    );
    g.add_node(
        OpKind::Linear {
            in_features: hidden_size,
            out_features: shard_intermediate,
            weight_dtype: DType::F32,
            has_bias: false,
        },
        vec![x, w_up],
        vec![up],
        Some(0),
        "up_proj",
    );
    g.add_node(
        OpKind::SiluMul,
        vec![gate, up],
        vec![act],
        Some(0),
        "swiglu",
    );
    g.add_node(
        OpKind::Linear {
            in_features: shard_intermediate,
            out_features: hidden_size,
            weight_dtype: DType::F32,
            has_bias: false,
        },
        vec![act, w_down],
        vec![partial],
        Some(0),
        "down_proj",
    );
    g.add_node(
        OpKind::AllReduce { world_size },
        vec![partial],
        vec![reduced],
        Some(0),
        "tp_all_reduce",
    );
    g.mark_output(reduced);
    (g, x, reduced)
}

#[cfg(test)]
mod tests {
    use std::thread;

    use super::*;
    use crate::{
        collective::{InProcessCollectiveGroup, TcpCollectiveComm},
        kv::{LoopbackKvTransport, MemoryDomain, TcpKvTransport},
    };

    fn shard_rows(full: &[f32], cols: usize, rank: usize, world_size: usize) -> Vec<f32> {
        let total_rows = full.len() / cols;
        let rows_per_rank = total_rows / world_size;
        full[rank * rows_per_rank * cols..(rank + 1) * rows_per_rank * cols].to_vec()
    }

    fn shard_cols(
        full: &[f32],
        rows: usize,
        full_cols: usize,
        rank: usize,
        world_size: usize,
    ) -> Vec<f32> {
        let cols_per_rank = full_cols / world_size;
        let mut out = Vec::with_capacity(rows * cols_per_rank);
        for r in 0..rows {
            let start = r * full_cols + rank * cols_per_rank;
            out.extend_from_slice(&full[start..start + cols_per_rank]);
        }
        out
    }

    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end 2-rank tensor-parallel graph parity test vs single-rank reference"
    )]
    fn verify_2_rank_tp_parity<C: CollectiveComm + 'static>(comms: Vec<C>) {
        let hidden = 8usize;
        let inter = 16usize;
        let batch = 2usize;
        let seq = 3usize;
        let world_size = 2usize;
        let shard_inter = inter / world_size;

        let x_data: Vec<f32> = (0..batch * seq * hidden)
            .map(|i| ((i as f32) * 0.13).sin() * 0.5)
            .collect();
        let w_gate: Vec<f32> = (0..inter * hidden)
            .map(|i| ((i as f32) * 0.17).cos() * 0.25)
            .collect();
        let w_up: Vec<f32> = (0..inter * hidden)
            .map(|i| ((i as f32) * 0.23).sin() * 0.25)
            .collect();
        let w_down: Vec<f32> = (0..hidden * inter)
            .map(|i| ((i as f32) * 0.19).cos() * 0.25)
            .collect();

        // Single-rank reference graph without AllReduce.
        let mut ref_graph = ModelGraph::new("ref_swiglu");
        let rx = ref_graph.add_input("x", DType::F32, Shape::tokens(hidden));
        let rgw = ref_graph.add_weight(
            "w_gate",
            DType::F32,
            Shape::matrix(inter, hidden),
            Some("w_gate".into()),
        );
        let ruw = ref_graph.add_weight(
            "w_up",
            DType::F32,
            Shape::matrix(inter, hidden),
            Some("w_up".into()),
        );
        let rdw = ref_graph.add_weight(
            "w_down",
            DType::F32,
            Shape::matrix(hidden, inter),
            Some("w_down".into()),
        );
        let rg = ref_graph.add_activation("g", DType::F32, Shape::tokens(inter));
        let ru = ref_graph.add_activation("u", DType::F32, Shape::tokens(inter));
        let ra = ref_graph.add_activation("a", DType::F32, Shape::tokens(inter));
        let ro = ref_graph.add_activation("o", DType::F32, Shape::tokens(hidden));
        ref_graph.add_node(
            OpKind::Linear {
                in_features: hidden,
                out_features: inter,
                weight_dtype: DType::F32,
                has_bias: false,
            },
            vec![rx, rgw],
            vec![rg],
            Some(0),
            "g",
        );
        ref_graph.add_node(
            OpKind::Linear {
                in_features: hidden,
                out_features: inter,
                weight_dtype: DType::F32,
                has_bias: false,
            },
            vec![rx, ruw],
            vec![ru],
            Some(0),
            "u",
        );
        ref_graph.add_node(OpKind::SiluMul, vec![rg, ru], vec![ra], Some(0), "act");
        ref_graph.add_node(
            OpKind::Linear {
                in_features: inter,
                out_features: hidden,
                weight_dtype: DType::F32,
                has_bias: false,
            },
            vec![ra, rdw],
            vec![ro],
            Some(0),
            "d",
        );
        ref_graph.mark_output(ro);
        let ref_plan = plan_memory(&ref_graph, batch, seq, DEFAULT_BUFFER_ALIGN).unwrap();
        let mut ref_in = GraphInputs {
            batch,
            seq_len: seq,
            tensors: HashMap::from([(rx, TensorData::F32(x_data.clone()))]),
            weights: HashMap::from([
                ("w_gate".into(), w_gate.clone()),
                ("w_up".into(), w_up.clone()),
                ("w_down".into(), w_down.clone()),
            ]),
        };
        let ref_out = ReferenceCpuBackend::new()
            .execute(&ref_graph, &ref_plan, &ref_in)
            .unwrap();
        let expected = ref_out.tensors[&ro].as_f32().unwrap().to_vec();
        ref_in.weights.clear();

        // Execute 2-rank TP graph in parallel.
        let handles: Vec<_> = comms
            .into_iter()
            .map(|comm| {
                let rank = comm.rank();
                let x_c = x_data.clone();
                let g_shard = shard_rows(&w_gate, hidden, rank, world_size);
                let u_shard = shard_rows(&w_up, hidden, rank, world_size);
                let d_shard = shard_cols(&w_down, hidden, inter, rank, world_size);
                thread::spawn(move || {
                    let (tp_graph, tx, tout) =
                        build_tp_swiglu_graph(hidden, shard_inter, world_size);
                    let tp_plan = plan_memory(&tp_graph, batch, seq, DEFAULT_BUFFER_ALIGN).unwrap();
                    let tp_inputs = GraphInputs {
                        batch,
                        seq_len: seq,
                        tensors: HashMap::from([(tx, TensorData::F32(x_c))]),
                        weights: HashMap::from([
                            ("w_gate".into(), g_shard),
                            ("w_up".into(), u_shard),
                            ("w_down".into(), d_shard),
                        ]),
                    };
                    let mut backend = DistributedGraphBackend::new(&comm);
                    let out = backend.execute(&tp_graph, &tp_plan, &tp_inputs).unwrap();
                    out.tensors[&tout].as_f32().unwrap().to_vec()
                })
            })
            .collect();

        let outputs: Vec<Vec<f32>> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        // Both ranks must match bit-for-bit and match single-rank reference within f32 accumulation tolerance.
        assert_eq!(outputs[0], outputs[1]);
        let max_err = outputs[0]
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err < 1e-5,
            "2-rank TP AllReduce parity error too high: {max_err}"
        );
    }

    #[test]
    fn tp_graph_all_reduce_matches_single_rank_in_process_and_tcp() {
        verify_2_rank_tp_parity(InProcessCollectiveGroup::spawn(2).unwrap());
        verify_2_rank_tp_parity(TcpCollectiveComm::spawn_local_group(2).unwrap());
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "exercises disaggregated KvTransfer Send/Recv graphs over both loopback and TCP"
    )]
    fn disaggregated_kv_transfer_graph_executes_over_loopback_and_tcp() {
        let kv_elems = 16usize;
        let kv_payload: Vec<f32> = (0..kv_elems).map(|i| (i as f32) * 0.75 - 3.0).collect();

        // Build prefill Send graph and decode Recv graph.
        let mut send_g = ModelGraph::new("prefill_kv_send");
        let s_in = send_g.add_input("kv_in", DType::F32, Shape::tokens(kv_elems));
        let s_out = send_g.add_activation("kv_sent", DType::F32, Shape::tokens(kv_elems));
        send_g.add_node(
            OpKind::KvTransfer {
                direction: KvTransferDirection::Send,
            },
            vec![s_in],
            vec![s_out],
            Some(0),
            "kv_send",
        );
        send_g.mark_output(s_out);
        let send_plan = plan_memory(&send_g, 1, 1, DEFAULT_BUFFER_ALIGN).unwrap();

        let mut recv_g = ModelGraph::new("decode_kv_recv");
        let r_dummy = recv_g.add_input("kv_slot", DType::F32, Shape::tokens(kv_elems));
        let r_out = recv_g.add_activation("kv_recvd", DType::F32, Shape::tokens(kv_elems));
        recv_g.add_node(
            OpKind::KvTransfer {
                direction: KvTransferDirection::Recv,
            },
            vec![r_dummy],
            vec![r_out],
            Some(0),
            "kv_recv",
        );
        recv_g.mark_output(r_out);
        let recv_plan = plan_memory(&recv_g, 1, 1, DEFAULT_BUFFER_ALIGN).unwrap();

        let comm_single = InProcessCollectiveGroup::spawn(1).unwrap().pop().unwrap();

        // 1. Loopback KV transfer
        {
            let mut xport = LoopbackKvTransport::new();
            let mut src_buf = vec![0u8; kv_elems * 4];
            let mut dst_buf = vec![0u8; kv_elems * 4];
            let src_key = xport
                .register_region(
                    src_buf.as_mut_ptr(),
                    src_buf.len(),
                    MemoryDomain::HostPinned,
                )
                .unwrap();
            let dst_key = xport
                .register_region(
                    dst_buf.as_mut_ptr(),
                    dst_buf.len(),
                    MemoryDomain::HostPinned,
                )
                .unwrap();

            let send_inputs = GraphInputs {
                batch: 1,
                seq_len: 1,
                tensors: HashMap::from([(s_in, TensorData::F32(kv_payload.clone()))]),
                weights: HashMap::new(),
            };
            let mut send_be =
                DistributedGraphBackend::new(&comm_single).with_kv_binding(KvTransferBinding {
                    transport: Some(&mut xport),
                    local_region: Some(src_key.region_id),
                    remote_key: Some(dst_key),
                    staging_buffer: &mut src_buf,
                });
            send_be.execute(&send_g, &send_plan, &send_inputs).unwrap();

            let recv_inputs = GraphInputs {
                batch: 1,
                seq_len: 1,
                tensors: HashMap::from([(r_dummy, TensorData::F32(vec![0.0; kv_elems]))]),
                weights: HashMap::new(),
            };
            let mut recv_be =
                DistributedGraphBackend::new(&comm_single).with_kv_binding(KvTransferBinding {
                    transport: None,
                    local_region: None,
                    remote_key: None,
                    staging_buffer: &mut dst_buf,
                });
            let out = recv_be.execute(&recv_g, &recv_plan, &recv_inputs).unwrap();
            assert_eq!(out.tensors[&r_out].as_f32().unwrap(), kv_payload.as_slice());
        }

        // 2. TCP KV transfer
        {
            let mut server = TcpKvTransport::bind("127.0.0.1:0").unwrap();
            let mut client = TcpKvTransport::connect(server.local_addr().unwrap()).unwrap();
            let mut src_buf = vec![0u8; kv_elems * 4];
            let mut dst_buf = vec![0u8; kv_elems * 4];
            let dst_key = server
                .register_region(
                    dst_buf.as_mut_ptr(),
                    dst_buf.len(),
                    MemoryDomain::HostPinned,
                )
                .unwrap();
            let src_key = client
                .register_region(
                    src_buf.as_mut_ptr(),
                    src_buf.len(),
                    MemoryDomain::HostPinned,
                )
                .unwrap();

            let send_inputs = GraphInputs {
                batch: 1,
                seq_len: 1,
                tensors: HashMap::from([(s_in, TensorData::F32(kv_payload.clone()))]),
                weights: HashMap::new(),
            };
            let mut send_be =
                DistributedGraphBackend::new(&comm_single).with_kv_binding(KvTransferBinding {
                    transport: Some(&mut client),
                    local_region: Some(src_key.region_id),
                    remote_key: Some(dst_key),
                    staging_buffer: &mut src_buf,
                });
            send_be.execute(&send_g, &send_plan, &send_inputs).unwrap();

            let recv_inputs = GraphInputs {
                batch: 1,
                seq_len: 1,
                tensors: HashMap::from([(r_dummy, TensorData::F32(vec![0.0; kv_elems]))]),
                weights: HashMap::new(),
            };
            let mut recv_be =
                DistributedGraphBackend::new(&comm_single).with_kv_binding(KvTransferBinding {
                    transport: None,
                    local_region: None,
                    remote_key: None,
                    staging_buffer: &mut dst_buf,
                });
            let out = recv_be.execute(&recv_g, &recv_plan, &recv_inputs).unwrap();
            assert_eq!(out.tensors[&r_out].as_f32().unwrap(), kv_payload.as_slice());
        }
    }
}
