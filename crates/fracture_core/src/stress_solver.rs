//! Unified 2D 3-DOF Micro-Rigidbody Spring Model (RBSM) + 2-Gauss-Point Fiber Stress Solver.
//!
//! Replaces heuristic scalar degree-averaging and tree bending propagation with an exact
//! Newton-Euler equilibrium solver over each connected component:
//! - Every unpinned active `SupportNode2D` solves 3 virtual displacement DOFs `(ux, uy, theta)`.
//! - Every unbroken bond (internal, external static anchor, or dynamic graph-only connection) is
//!   discretized into 2 Gauss-Legendre spring fibers at `c +/- (L / (2*sqrt(3))) * t` with
//!   analytical `3x3` node-block Symmetric Gauss-Seidel (exact on 1-node anchors in 1 sweep, plus
//!   2-level L2 coarse cluster warmstart for long multi-node spans).
//! - Unanchored free components subtract exact rigid-body CoM translational and rotational
//!   d'Alembert acceleration `(a_cm, alpha_cm)` so free fall creates zero internal stress while
//!   localized impacts induce real internal shear, bending, and neck fracture.
//! - Failure evaluation combines Tension-Shear Ellipse (`sigma_n > 0`) and Compression-Shear
//!   Mohr-Coulomb (`sigma_n <= 0`, internal friction `mu_int = 0.25`) envelopes per Gauss fiber.

use std::collections::{BTreeMap, BTreeSet};

use super::{
    BondId, CompressionDamageMode2D, ConnectionId, DamageSource, DeterministicOrderKey,
    DynamicConnectionPolicy, ExternalBondId, FractureCommand, FractureTarget, FxActorId, FxAsset,
    FxFamily, StressBaselineEdge2D, StressBaselineTarget2D, StressContext2D, StressFailureMode2D,
    StressFractureCandidate, StressInput, StressLoadBaseline2D, StressNodeContext2D,
    StressProfile, StressSectionKey, StressSettings, StressSolveReport, SupportNodeId, Vec2,
    aggregate_stress_section_candidates, canonical_stress_axis, normalized_valid,
    quantize_stress_value, rotate_vec2, sort_fracture_commands, sort_stress_fracture_candidates,
    stress_candidate_selection_enabled, valid_vec2,
};

const INV_TWO_SQRT3: f32 = 0.288_675_13; // 1 / (2 * sqrt(3))
const MOHR_COULOMB_MU: f32 = 0.25;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum StressEdgeKind {
    Internal,
    External,
    DynamicStructural,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct StressEdgeKey {
    pub(crate) kind: StressEdgeKind,
    pub(crate) id: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum StressEdgeTarget {
    Bond(BondId),
    ExternalBond(ExternalBondId),
    Connection(ConnectionId),
}

#[derive(Clone, Debug, PartialEq)]
struct SolverNode {
    id: SupportNodeId,
    actor: FxActorId,
    position: Vec2,
    mass: f32,
    inertia: f32,
    pinned: bool,
    force: Vec2,
    torque: f32,
    cluster: u32,
    // Virtual displacement unknowns (ux, uy, theta)
    u: [f64; 3],
    // CSR incident edge indices (into `edges`)
    edge_indices: Vec<usize>,
    // 3x3 diagonal stiffness block inverse
    d_inv: [[f64; 3]; 3],
}

#[derive(Clone, Copy, Debug)]
struct SolverFiber {
    r_a: Vec2,
    r_b: Vec2,
    k_n: f64,
    k_t: f64,
    lam_n: f32,
    lam_t: f32,
}

#[derive(Clone, Debug)]
struct SolverEdge {
    key: StressEdgeKey,
    target: StressEdgeTarget,
    node_a_idx: usize,
    node_b_idx: Option<usize>,
    normal: Vec2,
    tangent: Vec2,
    center: Vec2,
    base_health: f32,
    tension_limit: f32,
    compression_limit: f32,
    shear_limit: f32,
    effective_length: f32,
    health: f32,
    fibers: [SolverFiber; 2],
}

#[derive(Clone, Debug)]
struct CoarseNode {
    position: Vec2,
    mass: f32,
    pinned: bool,
    force: Vec2,
    torque: f32,
    u: [f64; 3],
    edge_indices: Vec<usize>,
    d_inv: [[f64; 3]; 3],
}

#[derive(Clone, Debug)]
struct CoarseEdge {
    cluster_a: usize,
    cluster_b: Option<usize>,
    normal: Vec2,
    tangent: Vec2,
    fibers: [SolverFiber; 2],
}

pub(crate) struct StressWorkspace;

impl StressWorkspace {
    pub(crate) fn capture_load_baseline(
        settings: StressSettings,
        family: &FxFamily,
        context: &StressContext2D,
    ) -> StressLoadBaseline2D {
        let mut profile = StressProfile::default();
        let solved = solve_family_system(settings, family, context, &[], &mut profile);
        let loads = solved
            .edges
            .iter()
            .map(|edge| {
                let n_sum = edge.fibers[0].lam_n + edge.fibers[1].lam_n;
                let t_sum = edge.fibers[0].lam_t + edge.fibers[1].lam_t;
                let world_force = edge.normal * n_sum + edge.tangent * t_sum;
                let diff = Vec2::new(
                    edge.fibers[1].lam_n - edge.fibers[0].lam_n,
                    edge.fibers[1].lam_t - edge.fibers[0].lam_t,
                );
                StressBaselineEdge2D {
                    target: stress_baseline_target(edge.target),
                    node_a_force: world_force,
                    node_b_force: diff,
                }
            })
            .collect();
        StressLoadBaseline2D {
            topology_signature: solved.topology_signature,
            gravity: context.gravity,
            loads,
        }
    }

    pub(crate) fn generate_with_context_and_profile(
        settings: StressSettings,
        family: &FxFamily,
        context: &StressContext2D,
        inputs: &[StressInput],
    ) -> StressSolveReport {
        let mut reordered;
        let sorted_inputs = if inputs.is_sorted_by_key(|input| input.order_key) {
            inputs
        } else {
            reordered = inputs.to_vec();
            reordered.sort_by_key(|input| input.order_key);
            &reordered
        };

        let mut first_key_by_actor: BTreeMap<FxActorId, DeterministicOrderKey> = BTreeMap::new();
        let mut source_by_actor: BTreeMap<FxActorId, DamageSource> = BTreeMap::new();
        for input in sorted_inputs {
            first_key_by_actor
                .entry(input.actor)
                .and_modify(|key| *key = (*key).min(input.order_key))
                .or_insert(input.order_key);
            source_by_actor.entry(input.actor).or_insert(input.source);
        }

        let fallback_order_keys = context
            .fallback_order_keys
            .iter()
            .copied()
            .collect::<BTreeMap<_, _>>();
        if settings.enable_gravity
            && valid_vec2(context.gravity)
            && (context.gravity.x != 0.0 || context.gravity.y != 0.0)
        {
            for &actor in family.actors.keys() {
                if let Some(order_key) = fallback_order_keys.get(&actor).copied() {
                    first_key_by_actor
                        .entry(actor)
                        .and_modify(|key| *key = (*key).min(order_key))
                        .or_insert(order_key);
                }
                source_by_actor.entry(actor).or_insert(DamageSource::Stress);
            }
        }

        let mut dynamic_connection_actor: BTreeMap<
            ConnectionId,
            (FxActorId, DeterministicOrderKey),
        > = BTreeMap::new();
        for bond in family.dynamic_structural_bonds.values() {
            if bond.policy != DynamicConnectionPolicy::GraphOnly || bond.runtime.is_broken() {
                continue;
            }
            let mut candidates = Vec::new();
            for node in [bond.node_a, bond.node_b] {
                let Some(actor) = family.node_owner.get(&node).copied() else {
                    continue;
                };
                let Some(order_key) = first_key_by_actor.get(&actor).copied() else {
                    continue;
                };
                candidates.push((order_key, actor));
            }
            candidates.sort_unstable();
            candidates.dedup();
            if let Some((order_key, actor)) = candidates.first().copied() {
                dynamic_connection_actor.insert(bond.id, (actor, order_key));
            }
        }

        let mut profile = StressProfile {
            input_count: inputs.len(),
            actors_with_input: first_key_by_actor.len(),
            actor_count_visited: family.actors.len(),
            frame_cap: settings.max_fractures_per_frame,
            fracture_energy_budget: settings.fracture_energy_budget,
            section_aggregation_max_bonds: settings.section_aggregation_max_bonds,
            ..StressProfile::default()
        };

        let has_contact_impulse = sorted_inputs
            .iter()
            .any(|input| input.source == DamageSource::ContactImpulse);
        let incremental_dynamic_impact = has_contact_impulse
            && settings.impact_inertial_stiffness.is_finite()
            && settings.impact_inertial_stiffness > 0.0
            && context.load_baseline.is_some();

        let mut solved = solve_family_system(settings, family, context, sorted_inputs, &mut profile);

        if !incremental_dynamic_impact {
            if let Some(baseline) = &context.load_baseline {
                apply_baseline_to_edges(&mut solved.edges, solved.topology_signature, baseline);
            }
        }

        let candidate_selection_enabled = stress_candidate_selection_enabled(settings);
        let mut candidates_by_actor = BTreeMap::<FxActorId, Vec<StressFractureCandidate>>::new();
        let mut commands_by_actor = BTreeMap::<FxActorId, Vec<FractureCommand>>::new();
        let progressive_impact = settings.damage_per_overload < 1.0
            && settings.impact_inertial_stiffness.is_finite()
            && settings.impact_inertial_stiffness > 0.0;

        for edge in &solved.edges {
            let Some((actor, order_key)) = command_actor_and_order(
                family,
                edge,
                &first_key_by_actor,
                &dynamic_connection_actor,
            ) else {
                continue;
            };
            let health_ratio = if edge.base_health > 0.0 {
                (edge.health / edge.base_health).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let tension_limit =
                edge.tension_limit * settings.tension_limit_scale * health_ratio.max(0.001);
            let compression_limit = edge.compression_limit
                * settings.compression_limit_scale
                * health_ratio.max(0.001);
            let shear_limit =
                edge.shear_limit * settings.shear_limit_scale * health_ratio.max(0.001);

            let Some(decision) = evaluate_edge_fibers(
                edge,
                tension_limit,
                compression_limit,
                shear_limit,
                settings.compression_damage_mode,
            ) else {
                continue;
            };

            let raw_loss = settings.damage_per_overload.max(0.0);
            let health_loss = if progressive_impact && edge.base_health > 0.0 {
                let mult = if decision.overload_ratio >= 1.6 {
                    decision.overload_ratio.min(3.0)
                } else {
                    decision.overload_ratio.clamp(0.75, 1.4)
                };
                (raw_loss * mult).min(edge.base_health)
            } else {
                raw_loss
            };
            let damage_frac = if edge.base_health > 0.0 {
                (health_loss / edge.base_health).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let effective_length_loss = match decision.mode {
                StressFailureMode2D::Tension => {
                    if health_loss >= edge.health || !progressive_impact {
                        edge.effective_length
                    } else {
                        edge.effective_length * damage_frac * 0.65
                    }
                }
                StressFailureMode2D::Shear => {
                    if progressive_impact && health_loss < edge.health {
                        edge.effective_length * damage_frac * 0.35
                    } else {
                        0.0
                    }
                }
                StressFailureMode2D::Compression => match settings.compression_damage_mode {
                    CompressionDamageMode2D::Ignore => continue,
                    CompressionDamageMode2D::DamageOnly => 0.0,
                    CompressionDamageMode2D::Break => {
                        if health_loss >= edge.health || !progressive_impact {
                            edge.effective_length
                        } else {
                            edge.effective_length * damage_frac * 0.65
                        }
                    }
                },
            };

            let command = FractureCommand {
                order_key,
                actor,
                target: match edge.target {
                    StressEdgeTarget::Bond(id) => FractureTarget::Bond(id),
                    StressEdgeTarget::ExternalBond(id) => FractureTarget::ExternalBond(id),
                    StressEdgeTarget::Connection(id) => FractureTarget::Connection(id),
                },
                health_loss,
                effective_length_loss,
                source: *source_by_actor.get(&actor).unwrap_or(&DamageSource::Stress),
            };

            if candidate_selection_enabled {
                let overload_excess = (decision.overload_ratio - 1.0).max(0.0);
                let energy_proxy = overload_excess * edge.effective_length.max(0.0);
                let fracture_cost = (edge.base_health * edge.effective_length).max(f32::EPSILON);
                let section_key = compute_section_key(edge, settings);
                candidates_by_actor
                    .entry(actor)
                    .or_default()
                    .push(StressFractureCandidate {
                        commands: vec![command],
                        overload_ratio: decision.overload_ratio,
                        energy_proxy,
                        fracture_cost,
                        section_key,
                    });
            } else {
                commands_by_actor.entry(actor).or_default().push(command);
            }
        }

        let mut command_groups = Vec::new();
        let mut commands = Vec::new();
        if candidate_selection_enabled {
            let mut candidates = Vec::new();
            for actor_id in family.actors.keys() {
                let Some(actor_candidates) = candidates_by_actor.remove(actor_id) else {
                    continue;
                };
                candidates.extend(aggregate_stress_section_candidates(actor_candidates, settings));
            }
            profile.generated_commands_before_cap = candidates
                .iter()
                .map(StressFractureCandidate::command_count)
                .sum::<usize>();
            sort_stress_fracture_candidates(&mut candidates);
            let selected = select_stress_fracture_candidates(candidates, settings, &mut profile);
            profile.generated_commands_after_cap = selected
                .iter()
                .map(StressFractureCandidate::command_count)
                .sum::<usize>();
            command_groups.extend(
                selected
                    .into_iter()
                    .map(StressFractureCandidate::into_group),
            );
            commands = command_groups
                .iter()
                .flat_map(|group| group.commands.iter().cloned())
                .collect::<Vec<_>>();
        } else {
            for actor_id in family.actors.keys() {
                let Some(mut actor_commands) = commands_by_actor.remove(actor_id) else {
                    continue;
                };
                sort_fracture_commands(&mut actor_commands);
                profile.generated_commands_before_cap += actor_commands.len();
                actor_commands.truncate(settings.max_fractures_per_frame as usize);
                profile.generated_commands_after_cap += actor_commands.len();
                commands.extend(actor_commands);
            }
        }
        sort_fracture_commands(&mut commands);

        StressSolveReport {
            commands,
            command_groups,
            profile,
        }
    }
}

struct SolvedSystem {
    edges: Vec<SolverEdge>,
    topology_signature: u64,
}

#[derive(Clone, Copy, Debug)]
struct EdgeFailureDecision {
    mode: StressFailureMode2D,
    overload_ratio: f32,
}

fn evaluate_edge_fibers(
    edge: &SolverEdge,
    tension_limit: f32,
    compression_limit: f32,
    shear_limit: f32,
    compression_mode: CompressionDamageMode2D,
) -> Option<EdgeFailureDecision> {
    if !edge.effective_length.is_finite() || edge.effective_length <= 0.000_001 {
        return None;
    }
    let fiber_length = edge.effective_length * 0.5;
    let mut best: Option<EdgeFailureDecision> = None;

    for fiber in &edge.fibers {
        let sigma_n = fiber.lam_n / fiber_length;
        let tau = fiber.lam_t.abs() / fiber_length;

        let candidate = if sigma_n > 1e-6 {
            let nt = if tension_limit > 0.0 {
                sigma_n / tension_limit
            } else {
                f32::INFINITY
            };
            let ts = if shear_limit > 0.0 {
                tau / shear_limit
            } else if tau > 1e-6 {
                f32::INFINITY
            } else {
                0.0
            };
            let combined = (nt * nt + ts * ts).sqrt();
            if combined > 1.0 {
                let mode = if nt >= ts {
                    StressFailureMode2D::Tension
                } else {
                    StressFailureMode2D::Shear
                };
                Some(EdgeFailureDecision {
                    mode,
                    overload_ratio: combined,
                })
            } else {
                None
            }
        } else {
            let comp = (-sigma_n).max(0.0);
            let eff_shear = (tau - MOHR_COULOMB_MU * comp).max(0.0);
            let shear_ratio = if eff_shear > 1e-6 {
                if shear_limit > 0.0 {
                    eff_shear / shear_limit
                } else {
                    f32::INFINITY
                }
            } else {
                0.0
            };
            let comp_ratio = match compression_mode {
                CompressionDamageMode2D::Ignore => 0.0,
                CompressionDamageMode2D::DamageOnly | CompressionDamageMode2D::Break => {
                    if comp > 1e-6 {
                        if compression_limit > 0.0 {
                            comp / compression_limit
                        } else {
                            f32::INFINITY
                        }
                    } else {
                        0.0
                    }
                }
            };
            if shear_ratio > 1.0 || comp_ratio > 1.0 {
                if comp_ratio > shear_ratio {
                    Some(EdgeFailureDecision {
                        mode: StressFailureMode2D::Compression,
                        overload_ratio: comp_ratio,
                    })
                } else {
                    Some(EdgeFailureDecision {
                        mode: StressFailureMode2D::Shear,
                        overload_ratio: shear_ratio,
                    })
                }
            } else {
                None
            }
        };

        if let Some(decision) = candidate {
            if best.is_none_or(|prev| decision.overload_ratio > prev.overload_ratio) {
                best = Some(decision);
            }
        }
    }

    best
}

fn solve_family_system(
    settings: StressSettings,
    family: &FxFamily,
    context: &StressContext2D,
    inputs: &[StressInput],
    profile: &mut StressProfile,
) -> SolvedSystem {
    let asset = family.asset();
    let mut context_by_node = vec![None; asset.support_nodes().len()];
    for (index, node) in context.nodes.iter().enumerate() {
        if !valid_vec2(node.position) || family.node_owner(node.node).is_none() {
            continue;
        }
        // Runtime contexts follow asset order. External callers may supply
        // sparse, reordered or duplicate entries; the last valid entry wins.
        let slot = if asset.support_nodes().get(index).is_some_and(|n| n.id == node.node) {
            index
        } else if let Some(slot) = asset.node_index(node.node) {
            slot
        } else {
            continue;
        };
        context_by_node[slot] = Some(node);
    }
    if asset.internal_bonds().is_empty() && family.external_bonds.is_empty()
        && family.dynamic_structural_bonds.is_empty()
    {
        return SolvedSystem {
            topology_signature: compute_topology_signature(&[], &context_by_node),
            edges: Vec::new(),
        };
    }

    let mut has_external_anchor = BTreeSet::new();
    for bond in family.external_bonds.values() {
        if !bond.runtime.is_broken() {
            has_external_anchor.insert(bond.node);
        }
    }

    let voxel_size = asset.voxel_size();
    let mut nodes = Vec::<SolverNode>::new();

    for (asset_node_idx, node_desc) in asset.support_nodes().iter().enumerate() {
        let Some(actor) = family.node_owner(node_desc.id) else {
            continue;
        };
        let Some(ctx) = context_by_node[asset_node_idx] else {
            continue;
        };
        let mass = ctx.mass.max(1e-4);
        let live_voxels = family
            .node_alive_counts
            .get(asset_node_idx)
            .copied()
            .unwrap_or(node_desc.voxels.len() as u16)
            .max(1) as f32;
        let inertia = (mass * voxel_size * voxel_size * (live_voxels / 6.0).max(1.0 / 6.0)).max(1e-4);
        let pinned = ctx.fixed && !has_external_anchor.contains(&node_desc.id);
        let cluster = asset.coarse_cluster_of_node_index(asset_node_idx);
        nodes.push(SolverNode {
            id: node_desc.id,
            actor,
            position: ctx.position,
            mass,
            inertia,
            pinned,
            force: Vec2::ZERO,
            torque: 0.0,
            cluster,
            u: [0.0; 3],
            edge_indices: Vec::new(),
            d_inv: [[0.0; 3]; 3],
        });
    }

    let mut is_impact_node = vec![false; nodes.len()];
    for input in inputs {
        if let Ok(idx) = nodes.binary_search_by_key(&input.node, |n| n.id) {
            if valid_vec2(input.force) {
                nodes[idx].force += input.force;
            }
            if input.source == DamageSource::ContactImpulse {
                is_impact_node[idx] = true;
            }
        }
    }

    let mut edges = build_solver_edges(family, asset, &nodes, profile);
    let topology_signature = compute_topology_signature(&edges, &context_by_node);

    for (ei, e) in edges.iter().enumerate() {
        nodes[e.node_a_idx].edge_indices.push(ei);
        if let Some(ib) = e.node_b_idx {
            nodes[ib].edge_indices.push(ei);
        }
    }

    let has_contact_impulse = inputs
        .iter()
        .any(|input| input.source == DamageSource::ContactImpulse);
    let inertial_gamma = if has_contact_impulse
        && settings.impact_inertial_stiffness.is_finite()
        && settings.impact_inertial_stiffness > 0.0
    {
        settings.impact_inertial_stiffness as f64
    } else {
        0.0
    };
    let incremental_dynamic_impact = inertial_gamma > 0.0 && context.load_baseline.is_some();

    let gravity_active = !incremental_dynamic_impact
        && settings.enable_gravity
        && valid_vec2(context.gravity)
        && (context.gravity.x != 0.0 || context.gravity.y != 0.0);
    if gravity_active {
        for node in &mut nodes {
            if node.mass.is_finite() && node.mass > 0.0 {
                node.force += context.gravity * node.mass;
            }
        }
    }

    let max_force = nodes
        .iter()
        .map(|n| n.force.length())
        .fold(0.0f32, f32::max);
    let eps = settings.convergence_epsilon.max(0.0);
    if max_force <= eps || settings.max_iterations == 0 {
        return SolvedSystem {
            edges,
            topology_signature,
        };
    }

    let (components, edge_to_component) = partition_solver_components(&nodes, &edges);

    for (comp_idx, comp_nodes) in components.iter().enumerate() {
        let comp_edges: Vec<usize> = edge_to_component
            .iter()
            .enumerate()
            .filter_map(|(ei, &ci)| (ci == comp_idx).then_some(ei))
            .collect();
        if comp_edges.is_empty() {
            continue;
        }

        let is_grounded = comp_nodes.iter().any(|&ni| nodes[ni].pinned)
            || comp_edges
                .iter()
                .any(|&ei| edges[ei].key.kind == StressEdgeKind::External);

        // Apply d'Alembert CoM rigid-body acceleration subtraction on free ungrounded bodies.
        if !is_grounded {
            let mut total_mass = 0.0f32;
            let mut weighted_pos = Vec2::ZERO;
            let mut total_force = Vec2::ZERO;
            for &ni in comp_nodes {
                let n = &nodes[ni];
                total_mass += n.mass;
                weighted_pos += n.position * n.mass;
                total_force += n.force;
            }
            if total_mass <= 1e-6 {
                continue;
            }
            let com = weighted_pos * (1.0 / total_mass);
            let a_cm = total_force * (1.0 / total_mass);
            let mut total_inertia = 0.0f32;
            let mut total_torque = 0.0f32;
            for &ni in comp_nodes {
                let n = &nodes[ni];
                let r = n.position - com;
                total_inertia += n.inertia + n.mass * r.dot(r);
                total_torque += r.x * n.force.y - r.y * n.force.x;
            }
            let alpha_cm = if total_inertia > 1e-6 {
                total_torque / total_inertia
            } else {
                0.0
            };
            let mut max_rel_force = 0.0f32;
            for &ni in comp_nodes {
                let n = &mut nodes[ni];
                let r = n.position - com;
                let a_rot = Vec2::new(-alpha_cm * r.y, alpha_cm * r.x);
                n.force = n.force - (a_cm + a_rot) * n.mass;
                n.torque = -n.inertia * alpha_cm;
                max_rel_force = max_rel_force.max(n.force.length());
            }
            if max_rel_force <= eps {
                continue;
            }
        }

        // Precompute analytical 3x3 diagonal stiffness block inverse per node.
        let reg = if is_grounded { 1e-9 } else { 1e-6 };
        for &ni in comp_nodes {
            if nodes[ni].pinned {
                continue;
            }
            let mut d = [[0.0f64; 3]; 3];
            d[0][0] = reg;
            d[1][1] = reg;
            d[2][2] = reg;
            for &ei in &nodes[ni].edge_indices {
                let e = &edges[ei];
                let is_a = e.node_a_idx == ni;
                let (nx, ny) = (e.normal.x as f64, e.normal.y as f64);
                let (tx, ty) = (e.tangent.x as f64, e.tangent.y as f64);
                for fib in &e.fibers {
                    let r = if is_a { fib.r_a } else { fib.r_b };
                    let (rx, ry) = (r.x as f64, r.y as f64);
                    // u_point = [ux - ry * th, uy + rx * th]
                    let j_n = [nx, ny, -ry * nx + rx * ny];
                    let j_t = [tx, ty, -ry * tx + rx * ty];
                    for a in 0..3 {
                        for b in 0..3 {
                            d[a][b] += fib.k_n * j_n[a] * j_n[b] + fib.k_t * j_t[a] * j_t[b];
                        }
                    }
                }
            }
            if inertial_gamma > 0.0 && !is_impact_node[ni] {
                // Screened inertial localization on surrounding nodes while keeping struck node force full.
                d[0][0] *= 1.0 + inertial_gamma;
                d[1][1] *= 1.0 + inertial_gamma;
                d[2][2] *= 1.0 + inertial_gamma;
            }
            nodes[ni].d_inv = invert_3x3(d);
        }

        if settings.max_iterations == 1 {
            // Single hop horizon pass when max_iterations == 1.
            rbsm_gauss_seidel_sweep(comp_nodes, &mut nodes, &edges, 1.0, false);
        } else if inertial_gamma == 0.0
            && comp_nodes.len() <= 40
            && solve_component_cholesky(comp_nodes, &comp_edges, &mut nodes, &edges, is_grounded)
        {
            // Exact dense SPD Cholesky solve eliminates Gauss-Seidel stalling on deep beams/trusses.
        } else {
            // Coarse L2 displacement warmstart on large components (skip for localized transient impacts).
            if inertial_gamma == 0.0 && comp_nodes.len() > 16 {
                coarse_rbsm_warmstart(comp_nodes, &comp_edges, &mut nodes, &edges);
            }
            let mult = if comp_nodes.len() <= 32 { 32 } else { 12 };
            let max_cap = if comp_nodes.len() <= 32 { 1024 } else { 240 };
            let sweeps = (settings.max_iterations as usize * mult).clamp(16, max_cap);
            let mut omega = 1.0f64;
            for sweep in 0..sweeps {
                let max_du = rbsm_gauss_seidel_sweep(
                    comp_nodes,
                    &mut nodes,
                    &edges,
                    omega,
                    sweep % 2 == 1,
                );
                omega = 1.45;
                if sweep >= 4 && max_du <= (eps as f64) * 1e-5 {
                    break;
                }
            }
        }

        // Evaluate converged spring forces in every bond's 2 Gauss fibers.
        for &ei in &comp_edges {
            let e = &mut edges[ei];
            let (nx, ny) = (e.normal.x as f64, e.normal.y as f64);
            let (tx, ty) = (e.tangent.x as f64, e.tangent.y as f64);
            let ua = nodes[e.node_a_idx].u;
            let ub = e.node_b_idx.map(|ib| nodes[ib].u);
            for fib in &mut e.fibers {
                let va_x = ua[0] - (fib.r_a.y as f64) * ua[2];
                let va_y = ua[1] + (fib.r_a.x as f64) * ua[2];
                let (dx, dy) = match ub {
                    Some(ub) => {
                        let vb_x = ub[0] - (fib.r_b.y as f64) * ub[2];
                        let vb_y = ub[1] + (fib.r_b.x as f64) * ub[2];
                        (vb_x - va_x, vb_y - va_y)
                    }
                    None => (va_x, va_y),
                };
                fib.lam_n = (fib.k_n * (dx * nx + dy * ny)) as f32;
                fib.lam_t = (fib.k_t * (dx * tx + dy * ty)) as f32;
            }
        }
    }

    SolvedSystem {
        edges,
        topology_signature,
    }
}

fn rbsm_gauss_seidel_sweep(
    comp_nodes: &[usize],
    nodes: &mut [SolverNode],
    edges: &[SolverEdge],
    omega: f64,
    reverse: bool,
) -> f64 {
    let mut max_du = 0.0f64;
    let n = comp_nodes.len();
    for pos in 0..n {
        let ni = if reverse {
            comp_nodes[n - 1 - pos]
        } else {
            comp_nodes[pos]
        };
        if nodes[ni].pinned {
            continue;
        }
        let ui = nodes[ni].u;
        let mut rhs = [
            nodes[ni].force.x as f64,
            nodes[ni].force.y as f64,
            nodes[ni].torque as f64,
        ];

        // Accumulate restoring forces from all connected neighbor displacements u_other:
        // equilibrium: D_i u_i + sum_other K_i_other u_other = F_i  => target = D_i^{-1}(F_i - K_i_other u_other)
        for &ei in &nodes[ni].edge_indices {
            let e = &edges[ei];
            let Some(ib) = e.node_b_idx else {
                // External anchor: neighbor is ground (u_ground = 0), so no K_io * u_o term!
                continue;
            };
            let is_a = e.node_a_idx == ni;
            let other_idx = if is_a { ib } else { e.node_a_idx };
            let uo = nodes[other_idx].u;
            let (nx, ny) = (e.normal.x as f64, e.normal.y as f64);
            let (tx, ty) = (e.tangent.x as f64, e.tangent.y as f64);

            for fib in &e.fibers {
                let (r_i, r_o) = if is_a {
                    (fib.r_a, fib.r_b)
                } else {
                    (fib.r_b, fib.r_a)
                };
                let vo_x = uo[0] - (r_o.y as f64) * uo[2];
                let vo_y = uo[1] + (r_o.x as f64) * uo[2];
                let fn_o = fib.k_n * (vo_x * nx + vo_y * ny);
                let ft_o = fib.k_t * (vo_x * tx + vo_y * ty);
                let fx = fn_o * nx + ft_o * tx;
                let fy = fn_o * ny + ft_o * ty;
                rhs[0] += fx;
                rhs[1] += fy;
                rhs[2] += (r_i.x as f64) * fy - (r_i.y as f64) * fx;
            }
        }

        let d_inv = nodes[ni].d_inv;
        let target = [
            d_inv[0][0] * rhs[0] + d_inv[0][1] * rhs[1] + d_inv[0][2] * rhs[2],
            d_inv[1][0] * rhs[0] + d_inv[1][1] * rhs[1] + d_inv[1][2] * rhs[2],
            d_inv[2][0] * rhs[0] + d_inv[2][1] * rhs[1] + d_inv[2][2] * rhs[2],
        ];
        for c in 0..3 {
            let du = omega * (target[c] - ui[c]);
            nodes[ni].u[c] = ui[c] + du;
            max_du = max_du.max(du.abs());
        }
    }
    max_du
}

fn coarse_rbsm_warmstart(
    comp_nodes: &[usize],
    comp_edges: &[usize],
    nodes: &mut [SolverNode],
    edges: &[SolverEdge],
) {
    let mut cluster_map = BTreeMap::<u32, usize>::new();
    let mut coarse = Vec::<CoarseNode>::new();

    for &ni in comp_nodes {
        let cid = nodes[ni].cluster;
        let cidx = *cluster_map.entry(cid).or_insert_with(|| {
            let idx = coarse.len();
            coarse.push(CoarseNode {
                position: Vec2::ZERO,
                mass: 0.0,
                pinned: false,
                force: Vec2::ZERO,
                torque: 0.0,
                u: [0.0; 3],
                edge_indices: Vec::new(),
                d_inv: [[0.0; 3]; 3],
            });
            idx
        });
        let n = &nodes[ni];
        let cn = &mut coarse[cidx];
        cn.mass += n.mass;
        cn.position += n.position * n.mass;
        cn.force += n.force;
        cn.pinned |= n.pinned;
    }
    if coarse.len() <= 1 {
        return;
    }
    for cn in &mut coarse {
        if cn.mass > 1e-6 {
            cn.position = cn.position * (1.0 / cn.mass);
        }
    }
    for &ni in comp_nodes {
        let cidx = cluster_map[&nodes[ni].cluster];
        let cn = &mut coarse[cidx];
        let n = &nodes[ni];
        let r = n.position - cn.position;
        cn.torque += n.torque + r.x * n.force.y - r.y * n.force.x;
    }

    let mut c_edges = Vec::<CoarseEdge>::new();
    for &ei in comp_edges {
        let e = &edges[ei];
        let ca = cluster_map[&nodes[e.node_a_idx].cluster];
        let cb = e.node_b_idx.map(|b| cluster_map[&nodes[b].cluster]);
        if cb == Some(ca) {
            continue;
        }
        let ce_idx = c_edges.len();
        coarse[ca].edge_indices.push(ce_idx);
        if let Some(cb) = cb {
            coarse[cb].edge_indices.push(ce_idx);
        }
        let mut fibers = [e.fibers[0], e.fibers[1]];
        let half_gauss = e.effective_length.max(1e-4) * INV_TWO_SQRT3;
        for (k, fib) in fibers.iter_mut().enumerate() {
            let p = e.center + e.tangent * ((k as f32 * 2.0 - 1.0) * half_gauss);
            fib.r_a = p - coarse[ca].position;
            fib.r_b = cb.map(|idx| p - coarse[idx].position).unwrap_or(Vec2::ZERO);
        }
        c_edges.push(CoarseEdge {
            cluster_a: ca,
            cluster_b: cb,
            normal: e.normal,
            tangent: e.tangent,
            fibers,
        });
    }

    let is_grounded = coarse.iter().any(|c| c.pinned)
        || c_edges.iter().any(|ce| ce.cluster_b.is_none());
    let reg = if is_grounded { 1e-9 } else { 1e-5 };
    for ci in 0..coarse.len() {
        if coarse[ci].pinned {
            continue;
        }
        let mut d = [[0.0f64; 3]; 3];
        d[0][0] = reg;
        d[1][1] = reg;
        d[2][2] = reg;
        for &ce_idx in &coarse[ci].edge_indices {
            let ce = &c_edges[ce_idx];
            let is_a = ce.cluster_a == ci;
            let (nx, ny) = (ce.normal.x as f64, ce.normal.y as f64);
            let (tx, ty) = (ce.tangent.x as f64, ce.tangent.y as f64);
            for fib in &ce.fibers {
                let r = if is_a { fib.r_a } else { fib.r_b };
                let (rx, ry) = (r.x as f64, r.y as f64);
                let j_n = [nx, ny, -ry * nx + rx * ny];
                let j_t = [tx, ty, -ry * tx + rx * ty];
                for a in 0..3 {
                    for b in 0..3 {
                        d[a][b] += fib.k_n * j_n[a] * j_n[b] + fib.k_t * j_t[a] * j_t[b];
                    }
                }
            }
        }
        coarse[ci].d_inv = invert_3x3(d);
    }

    for sweep in 0..12 {
        let rev = sweep % 2 == 1;
        let omega = if sweep == 0 { 1.0 } else { 1.25 };
        for pos in 0..coarse.len() {
            let ci = if rev { coarse.len() - 1 - pos } else { pos };
            if coarse[ci].pinned {
                continue;
            }
            let ui = coarse[ci].u;
            let mut rhs = [
                coarse[ci].force.x as f64,
                coarse[ci].force.y as f64,
                coarse[ci].torque as f64,
            ];
            for &ce_idx in &coarse[ci].edge_indices {
                let ce = &c_edges[ce_idx];
                let Some(cb) = ce.cluster_b else {
                    continue;
                };
                let is_a = ce.cluster_a == ci;
                let other = if is_a { cb } else { ce.cluster_a };
                let uo = coarse[other].u;
                let (nx, ny) = (ce.normal.x as f64, ce.normal.y as f64);
                let (tx, ty) = (ce.tangent.x as f64, ce.tangent.y as f64);
                for fib in &ce.fibers {
                    let (r_i, r_o) = if is_a {
                        (fib.r_a, fib.r_b)
                    } else {
                        (fib.r_b, fib.r_a)
                    };
                    let vo_x = uo[0] - (r_o.y as f64) * uo[2];
                    let vo_y = uo[1] + (r_o.x as f64) * uo[2];
                    let fn_o = fib.k_n * (vo_x * nx + vo_y * ny);
                    let ft_o = fib.k_t * (vo_x * tx + vo_y * ty);
                    let fx = fn_o * nx + ft_o * tx;
                    let fy = fn_o * ny + ft_o * ty;
                    rhs[0] += fx;
                    rhs[1] += fy;
                    rhs[2] += (r_i.x as f64) * fy - (r_i.y as f64) * fx;
                }
            }
            let d_inv = coarse[ci].d_inv;
            let target = [
                d_inv[0][0] * rhs[0] + d_inv[0][1] * rhs[1] + d_inv[0][2] * rhs[2],
                d_inv[1][0] * rhs[0] + d_inv[1][1] * rhs[1] + d_inv[1][2] * rhs[2],
                d_inv[2][0] * rhs[0] + d_inv[2][1] * rhs[1] + d_inv[2][2] * rhs[2],
            ];
            for c in 0..3 {
                coarse[ci].u[c] = ui[c] + omega * (target[c] - ui[c]);
            }
        }
    }

    for &ni in comp_nodes {
        if nodes[ni].pinned {
            continue;
        }
        let cidx = cluster_map[&nodes[ni].cluster];
        let cn = &coarse[cidx];
        let r = nodes[ni].position - cn.position;
        let uc = cn.u;
        nodes[ni].u[0] = uc[0] - (r.y as f64) * uc[2];
        nodes[ni].u[1] = uc[1] + (r.x as f64) * uc[2];
        nodes[ni].u[2] = uc[2];
    }
}

fn solve_component_cholesky(
    comp_nodes: &[usize],
    comp_edges: &[usize],
    nodes: &mut [SolverNode],
    edges: &[SolverEdge],
    is_grounded: bool,
) -> bool {
    let mut node_to_local = vec![usize::MAX; nodes.len()];
    let mut active_nodes = Vec::new();
    for &ni in comp_nodes {
        if !nodes[ni].pinned {
            node_to_local[ni] = active_nodes.len();
            active_nodes.push(ni);
        }
    }
    let m = active_nodes.len();
    if m == 0 || m > 40 {
        return false;
    }
    let dim = m * 3;
    let reg = if is_grounded { 1e-9 } else { 1e-6 };
    let mut a = vec![0.0f64; dim * dim];
    let mut b = vec![0.0f64; dim];

    for (li, &ni) in active_nodes.iter().enumerate() {
        let base = li * 3;
        a[base * dim + base] = reg;
        a[(base + 1) * dim + (base + 1)] = reg;
        a[(base + 2) * dim + (base + 2)] = reg;
        b[base] = nodes[ni].force.x as f64;
        b[base + 1] = nodes[ni].force.y as f64;
        b[base + 2] = nodes[ni].torque as f64;
    }

    for &ei in comp_edges {
        let e = &edges[ei];
        let la = node_to_local[e.node_a_idx];
        let lb = e.node_b_idx.map(|ib| node_to_local[ib]).unwrap_or(usize::MAX);
        if la == usize::MAX && lb == usize::MAX {
            continue;
        }
        let (nx, ny) = (e.normal.x as f64, e.normal.y as f64);
        let (tx, ty) = (e.tangent.x as f64, e.tangent.y as f64);
        for fib in &e.fibers {
            let ja = [
                [nx, ny, -(fib.r_a.y as f64) * nx + (fib.r_a.x as f64) * ny],
                [tx, ty, -(fib.r_a.y as f64) * tx + (fib.r_a.x as f64) * ty],
            ];
            let jb = [
                [nx, ny, -(fib.r_b.y as f64) * nx + (fib.r_b.x as f64) * ny],
                [tx, ty, -(fib.r_b.y as f64) * tx + (fib.r_b.x as f64) * ty],
            ];
            if la != usize::MAX {
                let ra = la * 3;
                for r in 0..3 {
                    for c in 0..3 {
                        a[(ra + r) * dim + (ra + c)] +=
                            fib.k_n * ja[0][r] * ja[0][c] + fib.k_t * ja[1][r] * ja[1][c];
                    }
                }
            }
            if lb != usize::MAX {
                let rb = lb * 3;
                for r in 0..3 {
                    for c in 0..3 {
                        a[(rb + r) * dim + (rb + c)] +=
                            fib.k_n * jb[0][r] * jb[0][c] + fib.k_t * jb[1][r] * jb[1][c];
                    }
                }
            }
            if la != usize::MAX && lb != usize::MAX {
                let ra = la * 3;
                let rb = lb * 3;
                for r in 0..3 {
                    for c in 0..3 {
                        let cross = -(fib.k_n * ja[0][r] * jb[0][c] + fib.k_t * ja[1][r] * jb[1][c]);
                        a[(ra + r) * dim + (rb + c)] += cross;
                        a[(rb + c) * dim + (ra + r)] += cross;
                    }
                }
            }
        }
    }

    // In-place Cholesky decomposition L L^T = A (stored in lower triangle of `a`).
    for i in 0..dim {
        for j in 0..=i {
            let mut sum = a[i * dim + j];
            for k in 0..j {
                sum -= a[i * dim + k] * a[j * dim + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1e-18 {
                    return false;
                }
                a[i * dim + j] = sum.sqrt();
            } else {
                a[i * dim + j] = sum / a[j * dim + j];
            }
        }
    }

    let mut y = vec![0.0f64; dim];
    for i in 0..dim {
        let mut sum = b[i];
        for k in 0..i {
            sum -= a[i * dim + k] * y[k];
        }
        y[i] = sum / a[i * dim + i];
    }

    let mut x = vec![0.0f64; dim];
    for i in (0..dim).rev() {
        let mut sum = y[i];
        for k in (i + 1)..dim {
            sum -= a[k * dim + i] * x[k];
        }
        x[i] = sum / a[i * dim + i];
        if !x[i].is_finite() {
            return false;
        }
    }

    for (li, &ni) in active_nodes.iter().enumerate() {
        let base = li * 3;
        nodes[ni].u = [x[base], x[base + 1], x[base + 2]];
    }
    true
}

fn invert_3x3(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]);
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];

    let c10 = -(m[0][1] * m[2][2] - m[0][2] * m[2][1]);
    let c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    let c12 = -(m[0][0] * m[2][1] - m[0][1] * m[2][0]);

    let c20 = m[0][1] * m[1][2] - m[0][2] * m[1][1];
    let c21 = -(m[0][0] * m[1][2] - m[0][2] * m[1][0]);
    let c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];

    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    if det.abs() <= 1e-18 {
        return [[0.0; 3]; 3];
    }
    let inv = 1.0 / det;
    [
        [c00 * inv, c10 * inv, c20 * inv],
        [c01 * inv, c11 * inv, c21 * inv],
        [c02 * inv, c12 * inv, c22 * inv],
    ]
}

fn make_bond_fibers(
    pos_a: Vec2,
    pos_b: Option<Vec2>,
    center: Vec2,
    tangent: Vec2,
    effective_length: f32,
    spacing: f32,
) -> [SolverFiber; 2] {
    let eff = effective_length.max(1e-4) as f64;
    let h = spacing.max(1e-4) as f64;
    let k_n = 0.5 * eff / h;
    let k_t = 0.25 * eff / h;
    let half_gauss = (eff as f32) * INV_TWO_SQRT3;
    let offsets = [-half_gauss, half_gauss];
    let mut out = [SolverFiber {
        r_a: Vec2::ZERO,
        r_b: Vec2::ZERO,
        k_n,
        k_t,
        lam_n: 0.0,
        lam_t: 0.0,
    }; 2];

    for (k, &off) in offsets.iter().enumerate() {
        let p = center + tangent * off;
        out[k].r_a = p - pos_a;
        out[k].r_b = pos_b.map(|pb| p - pb).unwrap_or(Vec2::ZERO);
    }
    out
}

fn asset_support_node_center(asset: &FxAsset, node_id: SupportNodeId) -> Option<Vec2> {
    let index = asset.node_index(node_id)?;
    (!asset.support_nodes()[index].voxels.is_empty()).then(|| asset.node_rest_centers[index])
}

fn rotate_authored_axes(
    rest_a: Vec2,
    rest_b: Vec2,
    cur_a: Vec2,
    cur_b: Vec2,
    authored_normal: Vec2,
    authored_tangent: Vec2,
) -> (Vec2, Vec2) {
    if let (Some(rest_dir), Some(cur_dir)) =
        (normalized_valid(rest_b - rest_a), normalized_valid(cur_b - cur_a))
    {
        let cos = rest_dir.dot(cur_dir);
        let sin = rest_dir.perp().dot(cur_dir);
        let n = rotate_vec2(authored_normal, cos, sin);
        let t = rotate_vec2(authored_tangent, cos, sin);
        if let (Some(nn), Some(tt)) = (normalized_valid(n), normalized_valid(t)) {
            return (nn, tt);
        }
    }
    (authored_normal, authored_tangent)
}

fn build_solver_edges(
    family: &FxFamily,
    asset: &FxAsset,
    nodes: &[SolverNode],
    profile: &mut StressProfile,
) -> Vec<SolverEdge> {
    let mut edges = Vec::new();
    let voxel_size = asset.voxel_size();

    for bond in asset.internal_bonds() {
        profile.internal_bond_candidates += 1;
        let Some(state) = family.bond_state(bond.id) else {
            continue;
        };
        if state.is_broken() {
            continue;
        }
        let Ok(ia) = nodes.binary_search_by_key(&bond.node_a, |n| n.id) else {
            continue;
        };
        let Ok(ib) = nodes.binary_search_by_key(&bond.node_b, |n| n.id) else {
            continue;
        };
        profile.internal_bonds_tested += 1;

        let pos_a = nodes[ia].position;
        let pos_b = nodes[ib].position;
        let (normal, tangent) = match (
            asset_support_node_center(asset, bond.node_a),
            asset_support_node_center(asset, bond.node_b),
        ) {
            (Some(ra), Some(rb)) => {
                rotate_authored_axes(ra, rb, pos_a, pos_b, bond.normal, bond.tangent)
            }
            _ => (bond.normal, bond.tangent),
        };
        let center = (pos_a + pos_b) * 0.5;
        let spacing = (pos_b - pos_a).length().max(voxel_size);
        let fibers = make_bond_fibers(
            pos_a,
            Some(pos_b),
            center,
            tangent,
            state.effective_length,
            spacing,
        );
        edges.push(SolverEdge {
            key: StressEdgeKey {
                kind: StressEdgeKind::Internal,
                id: bond.id.0,
            },
            target: StressEdgeTarget::Bond(bond.id),
            node_a_idx: ia,
            node_b_idx: Some(ib),
            normal,
            tangent,
            center,
            base_health: bond.base_health,
            tension_limit: bond.tension_limit,
            compression_limit: bond.compression_limit,
            shear_limit: bond.shear_limit,
            effective_length: state.effective_length,
            health: state.health,
            fibers,
        });
    }

    for bond in family.external_bonds.values() {
        profile.external_bond_candidates += 1;
        if bond.runtime.is_broken() {
            continue;
        }
        let Ok(ia) = nodes.binary_search_by_key(&bond.node, |n| n.id) else {
            continue;
        };
        profile.external_bonds_tested += 1;
        let pos_a = nodes[ia].position;
        // Center the external anchor on the line passing through node's CoM along bond normal
        // so pure axial compression/tension on an anchor carries zero parasitic lever torque.
        let center = pos_a;
        let fibers = make_bond_fibers(
            pos_a,
            None,
            center,
            bond.tangent,
            bond.runtime.effective_length,
            voxel_size,
        );
        edges.push(SolverEdge {
            key: StressEdgeKey {
                kind: StressEdgeKind::External,
                id: bond.id.0,
            },
            target: StressEdgeTarget::ExternalBond(bond.id),
            node_a_idx: ia,
            node_b_idx: None,
            normal: bond.normal,
            tangent: bond.tangent,
            center,
            base_health: bond.base_health,
            tension_limit: bond.tension_limit,
            compression_limit: bond.compression_limit,
            shear_limit: bond.shear_limit,
            effective_length: bond.runtime.effective_length,
            health: bond.runtime.health,
            fibers,
        });
    }

    for bond in family.dynamic_structural_bonds.values() {
        if bond.policy != DynamicConnectionPolicy::GraphOnly || bond.runtime.is_broken() {
            continue;
        }
        let Ok(ia) = nodes.binary_search_by_key(&bond.node_a, |n| n.id) else {
            continue;
        };
        let Ok(ib) = nodes.binary_search_by_key(&bond.node_b, |n| n.id) else {
            continue;
        };
        profile.dynamic_structural_bonds_tested += 1;
        let pos_a = nodes[ia].position;
        let pos_b = nodes[ib].position;
        let normal = normalized_valid(pos_b - pos_a).unwrap_or(bond.normal);
        let tangent = normal.perp();
        let center = (pos_a + pos_b) * 0.5;
        let spacing = (pos_b - pos_a).length().max(voxel_size);
        let fibers = make_bond_fibers(
            pos_a,
            Some(pos_b),
            center,
            tangent,
            bond.runtime.effective_length,
            spacing,
        );
        edges.push(SolverEdge {
            key: StressEdgeKey {
                kind: StressEdgeKind::DynamicStructural,
                id: bond.id.0,
            },
            target: StressEdgeTarget::Connection(bond.id),
            node_a_idx: ia,
            node_b_idx: Some(ib),
            normal,
            tangent,
            center,
            base_health: bond.base_health,
            tension_limit: bond.tension_limit,
            compression_limit: bond.compression_limit,
            shear_limit: bond.shear_limit,
            effective_length: bond.runtime.effective_length,
            health: bond.runtime.health,
            fibers,
        });
    }

    edges.sort_by_key(|edge| edge.key);
    edges
}

fn partition_solver_components(
    nodes: &[SolverNode],
    edges: &[SolverEdge],
) -> (Vec<Vec<usize>>, Vec<usize>) {
    let mut comp_of_node = vec![usize::MAX; nodes.len()];
    let mut components = Vec::new();
    let mut stack = Vec::new();

    for start in 0..nodes.len() {
        if comp_of_node[start] != usize::MAX {
            continue;
        }
        let cid = components.len();
        comp_of_node[start] = cid;
        stack.push(start);
        let mut comp = Vec::new();
        while let Some(u) = stack.pop() {
            comp.push(u);
            for &index in &nodes[u].edge_indices {
                let edge = &edges[index];
                let Some(b) = edge.node_b_idx else { continue };
                let v = if u == edge.node_a_idx { b } else { edge.node_a_idx };
                if comp_of_node[v] == usize::MAX {
                    comp_of_node[v] = cid;
                    stack.push(v);
                }
            }
        }
        comp.sort_unstable();
        components.push(comp);
    }

    let edge_to_component = edges
        .iter()
        .map(|e| comp_of_node[e.node_a_idx])
        .collect();
    (components, edge_to_component)
}

fn stress_baseline_target(edge_target: StressEdgeTarget) -> StressBaselineTarget2D {
    match edge_target {
        StressEdgeTarget::Bond(id) => StressBaselineTarget2D::Bond(id),
        StressEdgeTarget::ExternalBond(id) => StressBaselineTarget2D::ExternalBond(id),
        StressEdgeTarget::Connection(id) => StressBaselineTarget2D::Connection(id),
    }
}

fn compute_topology_signature(
    edges: &[SolverEdge],
    context_by_node: &[Option<&StressNodeContext2D>],
) -> u64 {
    let mut hasher = super::Fnva64::default();
    hasher.write_u32(edges.len() as u32);
    for edge in edges {
        hasher.write_u32(match edge.key.kind {
            StressEdgeKind::Internal => 0,
            StressEdgeKind::External => 1,
            StressEdgeKind::DynamicStructural => 2,
        });
        hasher.write_u32(edge.key.id);
        match stress_baseline_target(edge.target) {
            StressBaselineTarget2D::Bond(id) => {
                hasher.write_u32(0);
                hasher.write_u32(id.0);
            }
            StressBaselineTarget2D::ExternalBond(id) => {
                hasher.write_u32(1);
                hasher.write_u32(id.0);
            }
            StressBaselineTarget2D::Connection(id) => {
                hasher.write_u32(2);
                hasher.write_u32(id.0);
            }
        }
    }
    hasher.write_u32(context_by_node.iter().flatten().count() as u32);
    for node in context_by_node.iter().flatten() {
        hasher.write_u32(node.node.0);
        hasher.write_f32(node.mass);
        hasher.write_u32(u32::from(node.fixed));
    }
    hasher.finish()
}

fn apply_baseline_to_edges(
    edges: &mut [SolverEdge],
    topology_signature: u64,
    baseline: &StressLoadBaseline2D,
) {
    if baseline.topology_signature != topology_signature || edges.len() != baseline.loads.len() {
        return;
    }
    let current_targets = edges
        .iter()
        .map(|edge| stress_baseline_target(edge.target))
        .collect::<BTreeSet<_>>();
    let mut loads_by_target = BTreeMap::new();
    for load in &baseline.loads {
        if !valid_vec2(load.node_a_force) || !valid_vec2(load.node_b_force) {
            return;
        }
        if !current_targets.contains(&load.target) {
            return;
        }
        if loads_by_target
            .insert(load.target, (load.node_a_force, load.node_b_force))
            .is_some()
        {
            return;
        }
    }
    if loads_by_target.len() != current_targets.len() {
        return;
    }
    for edge in edges.iter_mut() {
        let Some(&(world_force, diff)) =
            loads_by_target.get(&stress_baseline_target(edge.target))
        else {
            return;
        };
        let n_sum = world_force.dot(edge.normal);
        let t_sum = world_force.dot(edge.tangent);
        edge.fibers[0].lam_n -= 0.5 * (n_sum - diff.x);
        edge.fibers[1].lam_n -= 0.5 * (n_sum + diff.x);
        edge.fibers[0].lam_t -= 0.5 * (t_sum - diff.y);
        edge.fibers[1].lam_t -= 0.5 * (t_sum + diff.y);
    }
}

fn command_actor_and_order(
    family: &FxFamily,
    edge: &SolverEdge,
    first_key_by_actor: &BTreeMap<FxActorId, DeterministicOrderKey>,
    dynamic_connection_actor: &BTreeMap<ConnectionId, (FxActorId, DeterministicOrderKey)>,
) -> Option<(FxActorId, DeterministicOrderKey)> {
    match edge.target {
        StressEdgeTarget::Bond(_) | StressEdgeTarget::ExternalBond(_) => {
            let actor = family.node_owner(match edge.target {
                StressEdgeTarget::Bond(id) => family.asset().bond(id)?.node_a,
                StressEdgeTarget::ExternalBond(id) => family.external_bond(id)?.node,
                StressEdgeTarget::Connection(_) => unreachable!(),
            })?;
            first_key_by_actor
                .get(&actor)
                .copied()
                .map(|order_key| (actor, order_key))
        }
        StressEdgeTarget::Connection(id) => dynamic_connection_actor.get(&id).copied(),
    }
}

fn compute_section_key(edge: &SolverEdge, settings: StressSettings) -> Option<StressSectionKey> {
    if edge.key.kind != StressEdgeKind::Internal || settings.section_aggregation_max_bonds <= 1 {
        return None;
    }
    let axis = canonical_stress_axis(edge.normal)?;
    let dot_min = settings.section_axis_dot_min.clamp(0.0, 0.999);
    let axis_scale = (1.0 / (1.0 - dot_min).max(0.001)).max(1.0);
    let section_scale = 1024.0;
    Some(StressSectionKey {
        axis_x: quantize_stress_value(axis.x, axis_scale)?,
        axis_y: quantize_stress_value(axis.y, axis_scale)?,
        section_coord: quantize_stress_value(edge.center.dot(axis), section_scale)?,
    })
}

pub(crate) fn select_stress_fracture_candidates(
    candidates: Vec<StressFractureCandidate>,
    settings: StressSettings,
    profile: &mut StressProfile,
) -> Vec<StressFractureCandidate> {
    let cap = settings.max_fractures_per_frame as usize;
    let budget = settings.fracture_energy_budget.max(0.0);
    let budget_enabled = budget < f32::MAX;
    let mut remaining = budget;
    let mut selected_command_count = 0usize;
    let mut selected = Vec::new();

    for candidate in candidates {
        let command_count = candidate.command_count();
        if command_count == 0 {
            continue;
        }
        if selected_command_count + command_count > cap {
            continue;
        }
        if budget_enabled {
            let cost = candidate.fracture_cost.max(f32::EPSILON);
            if cost > remaining && !(selected.is_empty() && budget > 0.0) {
                profile.commands_culled_by_budget += command_count;
                continue;
            }
            remaining = (remaining - cost).max(0.0);
            profile.fracture_energy_spent += cost.min(budget);
        }
        selected_command_count += command_count;
        selected.push(candidate);
    }

    selected
}
