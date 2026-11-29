use std::collections::BTreeMap;

use fracture_core::{
    CommandId, DamageSource, DeterministicOrderKey, FxFamily, FxFamilyId, StressInput,
    SupportNodeId, Vec2,
};
use rapier2d::prelude::*;

use crate::collider_sync::DestructibleActorRef;
use crate::contact_map::rigid_body_key;

#[derive(Clone, Debug, PartialEq)]
pub struct JointFeedbackStress {
    pub joint: ImpulseJointHandle,
    pub destructible: DestructibleActorRef,
    pub impulse_magnitude: f32,
    pub stress: StressInput,
}

pub(crate) fn collect_joint_feedback_stress(
    tick: u64,
    dt: f32,
    impulse_joints: &ImpulseJointSet,
    bodies: &RigidBodySet,
    body_actors: &BTreeMap<(u32, u32), DestructibleActorRef>,
    families: &[(FxFamilyId, &FxFamily)],
) -> Vec<JointFeedbackStress> {
    let mut joints = impulse_joints.iter().collect::<Vec<_>>();
    joints.sort_by_key(|(handle, joint)| {
        (
            handle.into_raw_parts(),
            rigid_body_key(joint.body1()),
            rigid_body_key(joint.body2()),
        )
    });

    let inv_dt = 1.0 / dt.max(f32::EPSILON);
    let mut out = Vec::new();
    let mut command_id = 0u32;
    for (handle, joint) in joints {
        let impulse_lin = Vector::new(joint.impulses[0], joint.impulses[1]);
        let impulse_magnitude = impulse_lin.length();
        if impulse_magnitude <= 0.0 || !impulse_magnitude.is_finite() {
            continue;
        }
        let rot1 = bodies
            .get(joint.body1())
            .map(|b| b.position().rotation * joint.data.local_frame1.rotation)
            .unwrap_or(Rotation::IDENTITY);
        let world_lin = rot1 * impulse_lin;

        let endpoints = [
            (joint.body1(), joint.data.local_anchor1(), -1.0f32),
            (joint.body2(), joint.data.local_anchor2(), 1.0f32),
        ];
        for (body_handle, local_anchor, dir_sign) in endpoints {
            let Some(destructible) = body_actors.get(&rigid_body_key(body_handle)).copied() else {
                continue;
            };
            let Some((_, family)) = families.iter().find(|(id, _)| *id == destructible.family)
            else {
                continue;
            };
            let Some(actor) = family.actor(destructible.actor) else {
                continue;
            };
            let asset = family.asset();
            let asset_anchor = Vec2::new(
                actor.local_com.x + local_anchor.x,
                actor.local_com.y + local_anchor.y,
            );
            let node = nearest_owned_live_node(family, actor, asset_anchor, asset.voxel_size())
                .or_else(|| actor.owned_nodes.first().copied());
            let Some(node) = node else {
                continue;
            };
            let force = Vec2::new(world_lin.x * dir_sign * inv_dt, world_lin.y * dir_sign * inv_dt);
            let stress = StressInput {
                order_key: DeterministicOrderKey::new(
                    tick,
                    20,
                    destructible.family,
                    destructible.actor,
                    CommandId(command_id),
                ),
                actor: destructible.actor,
                node,
                force,
                source: DamageSource::JointFeedback,
            };
            command_id += 1;
            out.push(JointFeedbackStress {
                joint: handle,
                destructible,
                impulse_magnitude,
                stress,
            });
        }
    }
    out.sort_by_key(|feedback| feedback.stress.order_key);
    out
}

fn nearest_owned_live_node(
    family: &FxFamily,
    actor: &fracture_core::FxActor,
    target: Vec2,
    voxel_size: f32,
) -> Option<SupportNodeId> {
    let mut best: Option<(f32, SupportNodeId)> = None;
    for &node_id in &actor.owned_nodes {
        let mut sum = Vec2::ZERO;
        let mut count = 0usize;
        for coord in family.alive_voxels_of_node(node_id) {
            sum += coord.center(voxel_size);
            count += 1;
        }
        if count == 0 {
            continue;
        }
        let center = sum * (1.0 / count as f32);
        let diff = center - target;
        let d2 = diff.dot(diff);
        if best.is_none_or(|(bd2, bn)| d2 < bd2 || (d2 == bd2 && node_id < bn)) {
            best = Some((d2, node_id));
        }
    }
    best.map(|(_, node)| node)
}
