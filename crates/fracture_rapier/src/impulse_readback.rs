use std::collections::{hash_map::Entry, HashMap, VecDeque};

use fracture_core::{
    CommandId, DamageSource, DeterministicOrderKey, FxFamily, FxFamilyId, StressInput, Vec2,
};
use rapier2d::prelude::*;

use crate::contact_map::{
    ContactPairKey, ContactPairMapping, ContactPairSide, PreSolverContactMapping,
    QuickImpactEstimate, collider_key, map_collider_destructibles, stable_pair_key,
};
use crate::hooks::ContactMaterialRegistry;

#[derive(Clone, Debug, PartialEq)]
pub struct TrackedContactImpulse {
    pub pre_solver_pair_key: ((u32, u32), (u32, u32)),
    pub pre_solver_sequence: u64,
    pub mapping: ContactPairMapping,
    pub voxel: Option<crate::collider_sync::VoxelContact>,
    pub material: u16,
    pub used_fallback: bool,
    pub manifold_index: usize,
    pub contact_index: usize,
    pub normal_impulse: f32,
    pub tangent_impulse: f32,
    pub source_pre_solver_cache: bool,
    pub source_tracked_geometric_contact: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ContactImpulseInput {
    pub impulse: TrackedContactImpulse,
    pub stress: StressInput,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TrackedQuickImpact {
    pub pre_solver_pair_key: ((u32, u32), (u32, u32)),
    pub pre_solver_sequence: u64,
    pub mapping: ContactPairMapping,
    pub voxel: Option<crate::collider_sync::VoxelContact>,
    pub material: u16,
    pub estimate: QuickImpactEstimate,
}

#[derive(Clone, Debug, PartialEq)]
pub struct QuickImpactInput {
    pub impact: TrackedQuickImpact,
    pub stress: StressInput,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ContactImpulseReadbackMiss {
    pub pair_key: ContactPairKey,
    pub mapping: ContactPairMapping,
    pub destructible_subshape: u32,
    pub other_subshape: u32,
    pub manifold_index: usize,
    pub contact_index: usize,
    pub normal_impulse: f32,
    pub tangent_impulse: f32,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ContactImpulseReadback {
    pub inputs: Vec<ContactImpulseInput>,
    pub cache_misses: Vec<ContactImpulseReadbackMiss>,
}

pub(crate) fn collect_contact_impulse_inputs(
    tick: u64,
    dt: f32,
    narrow_phase: &NarrowPhase,
    families: &[(FxFamilyId, &FxFamily)],
    registry: &ContactMaterialRegistry,
    pre_solver_cache: &[PreSolverContactMapping],
) -> ContactImpulseReadback {
    let mut cache = index_contacts_by_pair(pre_solver_cache);
    let mut out = Vec::new();
    let mut misses = Vec::new();
    let mut command_id = 0u32;
    for &key in registry.collider_actors.keys() {
        let collider = ColliderHandle::from_raw_parts(key.0, key.1);
        for pair in narrow_phase.contact_pairs_with(collider) {
            let sides = map_collider_destructibles(pair.collider1, pair.collider2, registry);
            // Both destructible colliders see this pair. The registry visits the lower key first.
            if sides[0].is_some() && sides[1].is_some()
                && key != collider_key(pair.collider1).min(collider_key(pair.collider2))
            {
                continue;
            }
            let mappings = sides.map(|side| {
                let mapping = side?;
                let family_index = families.binary_search_by_key(&mapping.destructible.family, |&(id, _)| id).ok()?;
                let actor = families[family_index].1.actor(mapping.destructible.actor)?;
                Some((mapping, actor.owned_nodes.first().copied()))
            });
            let mut pair_contacts = cache.get_mut(&stable_pair_key(pair));
            for (manifold_index, manifold) in pair.manifolds().iter().enumerate() {
                for &(mapping, fallback_node) in mappings.iter().flatten() {
                    let (destructible_subshape, other_subshape) =
                        manifold_subshapes(mapping.side, manifold);
                    let match_key = CacheMatchKey {
                        side: mapping.side,
                        destructible_collider: collider_key(mapping.destructible_collider),
                        other_collider: collider_key(mapping.other_collider),
                        destructible_subshape,
                        other_subshape,
                    };
                    let Some(cached) = pair_contacts.as_deref_mut().and_then(|contacts| contacts.take(match_key)) else {
                        collect_cache_misses(pair, manifold, mapping, manifold_index, &mut misses);
                        continue;
                    };
                    if cached.quick_impact.is_some() {
                        continue;
                    }
                    let Some(node) = cached.node.or(fallback_node) else {
                        continue;
                    };
                    if cached.solver_contact_mask == 0 {
                        continue;
                    }
                    let normal = manifold.data.normal;
                    let normal_sign = match mapping.side {
                        ContactPairSide::Collider1 => -1.0,
                        ContactPairSide::Collider2 => 1.0,
                    };
                    let tangent = Vector::new(-normal.y, normal.x);
                    let contact_force_scale = registry
                        .quick_impact_settings
                        .contact_force_scale
                        .max(1e-6);
                    let yield_boost = registry.quick_impact_settings.stress_force_scale.max(1.0);
                    for (contact_index, contact) in manifold.points.iter().enumerate() {
                        if cached.solver_contact_mask & (1 << contact_index) == 0 {
                            continue;
                        }
                        let normal_impulse = contact.data.impulse;
                        let tangent_impulse = contact.data.tangent_impulse[0];
                        if normal_impulse <= 0.0 && tangent_impulse == 0.0 {
                            continue;
                        }
                        let yield_saturated = cached
                            .yield_cap_per_contact
                            .is_some_and(|cap| normal_impulse >= cap * 0.95);
                        let eff_scale = if yield_saturated {
                            contact_force_scale * yield_boost
                        } else {
                            contact_force_scale
                        };
                        let force = (normal * (normal_impulse * normal_sign)
                            + tangent * (tangent_impulse * normal_sign))
                            * (eff_scale / dt.max(f32::EPSILON));
                        let stress = StressInput {
                            order_key: DeterministicOrderKey::new(
                                tick,
                                10,
                                mapping.destructible.family,
                                mapping.destructible.actor,
                                CommandId(command_id),
                            ),
                            actor: mapping.destructible.actor,
                            node,
                            force: Vec2::new(force.x, force.y),
                            source: DamageSource::ContactImpulse,
                        };
                        command_id += 1;
                        out.push(ContactImpulseInput {
                            impulse: TrackedContactImpulse {
                                pre_solver_pair_key: cached.stable_key.pair,
                                pre_solver_sequence: cached.stable_key.sequence,
                                mapping,
                                voxel: cached.voxel,
                                material: cached.material,
                                used_fallback: cached.used_fallback,
                                manifold_index,
                                contact_index,
                                normal_impulse,
                                tangent_impulse,
                                source_pre_solver_cache: true,
                                source_tracked_geometric_contact: true,
                            },
                            stress,
                        });
                    }
                }
            }
        }
    }
    out.sort_by_key(|input| {
        (
            input.stress.order_key,
            collider_key(input.impulse.mapping.destructible_collider),
            input.impulse.manifold_index,
            input.impulse.contact_index,
        )
    });
    ContactImpulseReadback {
        inputs: out,
        cache_misses: misses,
    }
}

pub(crate) fn collect_quick_impact_inputs(
    tick: u64,
    dt: f32,
    families: &[(FxFamilyId, &FxFamily)],
    pre_solver_cache: &[PreSolverContactMapping],
    stress_force_scale: f32,
) -> Vec<QuickImpactInput> {
    let mut out = Vec::new();
    let mut command_id = 0u32;
    let mut sorted = pre_solver_cache
        .iter()
        .filter_map(|mapping| mapping.quick_impact.map(|estimate| (mapping, estimate)))
        .collect::<Vec<_>>();
    sorted.sort_by_key(|(mapping, _)| mapping.stable_key);
    for (cached, estimate) in sorted {
        let Some((_, family)) = families
            .iter()
            .find(|(id, _)| *id == cached.pair.destructible.family)
        else {
            continue;
        };
        let Some(actor) = family.actor(cached.pair.destructible.actor) else {
            continue;
        };
        let fallback_node = actor.owned_nodes.first().copied();
        let Some(node) = cached.node.or(fallback_node) else {
            continue;
        };
        let force = estimate.impulse * (stress_force_scale / dt.max(f32::EPSILON));
        let stress = StressInput {
            order_key: DeterministicOrderKey::new(
                tick,
                5,
                cached.pair.destructible.family,
                cached.pair.destructible.actor,
                CommandId(command_id),
            ),
            actor: cached.pair.destructible.actor,
            node,
            force: Vec2::new(force.x, force.y),
            source: DamageSource::ContactImpulse,
        };
        command_id += 1;
        out.push(QuickImpactInput {
            impact: TrackedQuickImpact {
                pre_solver_pair_key: cached.stable_key.pair,
                pre_solver_sequence: cached.stable_key.sequence,
                mapping: cached.pair,
                voxel: cached.voxel,
                material: cached.material,
                estimate,
            },
            stress,
        });
    }
    out.sort_by_key(|input| {
        (
            input.stress.order_key,
            collider_key(input.impact.mapping.destructible_collider),
        )
    });
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct CacheMatchKey {
    side: ContactPairSide,
    destructible_collider: (u32, u32),
    other_collider: (u32, u32),
    destructible_subshape: u32,
    other_subshape: u32,
}

impl CacheMatchKey {
    fn from_contact(contact: &PreSolverContactMapping) -> Self {
        Self {
            side: contact.pair.side,
            destructible_collider: collider_key(contact.pair.destructible_collider),
            other_collider: collider_key(contact.pair.other_collider),
            destructible_subshape: contact.destructible_subshape,
            other_subshape: contact.other_subshape,
        }
    }
}

// Hooks normally emit an entire collider pair in manifold order. Borrow that
// run directly. CCD revisits or a changed manifold order use per-key FIFOs.
enum PairContacts<'a> {
    Ordered(&'a [PreSolverContactMapping]),
    Indexed(HashMap<CacheMatchKey, VecDeque<&'a PreSolverContactMapping>>),
}

impl<'a> PairContacts<'a> {
    fn index(&mut self) -> &mut HashMap<CacheMatchKey, VecDeque<&'a PreSolverContactMapping>> {
        if let Self::Ordered(remaining) = self {
            let mut map = HashMap::with_capacity(remaining.len());
            for contact in remaining.iter() {
                map.entry(CacheMatchKey::from_contact(contact)).or_insert_with(VecDeque::new).push_back(contact);
            }
            *self = Self::Indexed(map);
        }
        match self {
            Self::Indexed(map) => map,
            Self::Ordered(_) => unreachable!(),
        }
    }

    fn take(&mut self, key: CacheMatchKey) -> Option<&'a PreSolverContactMapping> {
        if let Self::Ordered(run) = self {
            let (first, rest) = run.split_first()?;
            if CacheMatchKey::from_contact(first) == key {
                *run = rest;
                return Some(first);
            }
        }
        self.index().get_mut(&key)?.pop_front()
    }
}

fn index_contacts_by_pair(contacts: &[PreSolverContactMapping]) -> HashMap<ContactPairKey, PairContacts<'_>> {
    let mut pairs = HashMap::new();
    for run in contacts.chunk_by(|a, b| a.stable_key.pair == b.stable_key.pair) {
        match pairs.entry(run[0].stable_key.pair) {
            Entry::Vacant(entry) => { entry.insert(PairContacts::Ordered(run)); }
            Entry::Occupied(mut entry) => {
                let map = entry.get_mut().index();
                for contact in run {
                    map.entry(CacheMatchKey::from_contact(contact)).or_default().push_back(contact);
                }
            }
        }
    }
    pairs
}

fn manifold_subshapes(side: ContactPairSide, manifold: &ContactManifold) -> (u32, u32) {
    match side {
        ContactPairSide::Collider1 => (manifold.subshape1, manifold.subshape2),
        ContactPairSide::Collider2 => (manifold.subshape2, manifold.subshape1),
    }
}

fn collect_cache_misses(
    pair: &ContactPair,
    manifold: &ContactManifold,
    mapping: ContactPairMapping,
    manifold_index: usize,
    misses: &mut Vec<ContactImpulseReadbackMiss>,
) {
    let (destructible_subshape, other_subshape) = manifold_subshapes(mapping.side, manifold);
    for (contact_index, contact) in manifold.points.iter().enumerate() {
        let normal_impulse = contact.data.impulse;
        let tangent_impulse = contact.data.tangent_impulse[0];
        if normal_impulse <= 0.0 && tangent_impulse == 0.0 {
            continue;
        }
        misses.push(ContactImpulseReadbackMiss {
            pair_key: stable_pair_key(pair),
            mapping,
            destructible_subshape,
            other_subshape,
            manifold_index,
            contact_index,
            normal_impulse,
            tangent_impulse,
        });
    }
}
