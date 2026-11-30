use rapier2d::prelude::*;

use crate::collider_sync::{DestructibleActorRef, VoxelContact};
use crate::hooks::ContactMaterialRegistry;

pub type ContactPairKey = ((u32, u32), (u32, u32));

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ContactPairSide {
    Collider1,
    Collider2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContactPairMapping {
    pub destructible: DestructibleActorRef,
    pub destructible_collider: ColliderHandle,
    pub other_collider: ColliderHandle,
    pub side: ContactPairSide,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DestructibleActorContactMetadata {
    pub occupied_voxels: usize,
    pub support_nodes: usize,
    pub small_debris: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum QuickImpactAction {
    Soften,
    Suppress,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuickImpactEstimate {
    pub action: QuickImpactAction,
    pub point: rapier2d::prelude::Vector,
    pub normal: rapier2d::prelude::Vector,
    pub impulse: rapier2d::prelude::Vector,
    pub relative_normal_speed: f32,
    pub effective_mass: f32,
    pub scaled_impulse: f32,
    pub threshold: f32,
    pub hardness: f32,
    pub contact_id: u32,
    pub dynamic_opponent: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct PreSolverContactKey {
    pub pair: ContactPairKey,
    pub sequence: u64,
    pub side: ContactPairSide,
    pub destructible_subshape: u32,
    pub other_subshape: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PreSolverContactMapping {
    pub stable_key: PreSolverContactKey,
    pub pair: ContactPairMapping,
    pub destructible_subshape: u32,
    pub other_subshape: u32,
    pub material: u16,
    pub voxel: Option<VoxelContact>,
    pub node: Option<fracture_core::SupportNodeId>,
    pub quick_impact: Option<QuickImpactEstimate>,
    pub used_fallback: bool,
    pub solver_contact_mask: u32,
    pub yield_cap_per_contact: Option<f32>,
}

pub fn collider_key(handle: ColliderHandle) -> (u32, u32) {
    handle.into_raw_parts()
}

pub fn rigid_body_key(handle: RigidBodyHandle) -> (u32, u32) {
    handle.into_raw_parts()
}

pub(crate) fn contact_pair_key(
    collider1: ColliderHandle,
    collider2: ColliderHandle,
) -> ContactPairKey {
    let a = collider_key(collider1);
    let b = collider_key(collider2);
    if a <= b { (a, b) } else { (b, a) }
}

#[cfg(test)]
pub(crate) fn map_contact_pair(
    pair: &ContactPair,
    registry: &ContactMaterialRegistry,
) -> Option<ContactPairMapping> {
    map_collider_destructibles(pair.collider1, pair.collider2, registry)
        .into_iter().flatten()
        .next()
}

pub(crate) fn map_collider_destructibles(
    collider1: ColliderHandle,
    collider2: ColliderHandle,
    registry: &ContactMaterialRegistry,
) -> [Option<ContactPairMapping>; 2] {
    let mapping = |collider, other, side| {
        registry.collider_actors.get(&collider_key(collider)).map(|&destructible| ContactPairMapping {
            destructible,
            destructible_collider: collider,
            other_collider: other,
            side,
        })
    };
    [
        mapping(collider1, collider2, ContactPairSide::Collider1),
        mapping(collider2, collider1, ContactPairSide::Collider2),
    ]
}

pub(crate) fn stable_pair_key(pair: &ContactPair) -> ContactPairKey {
    contact_pair_key(pair.collider1, pair.collider2)
}
