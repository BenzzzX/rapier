use std::collections::{BTreeMap, BTreeSet};

use fracture_core::{
    CommandId, ConnectionError, ConnectionId, DamageSource, DeterministicOrderKey,
    DynamicConnectionPolicy, ExternalBondId, FractureCommand, FractureTarget, FxActorId, FxFamily,
    FxFamilyId, GridCoord, MergeActorsResult, SplitEvent, StressBaselineEdge2D,
    StressBaselineTarget2D, StressContext2D, StressFractureCommandGroup, StressInput,
    StressLoadBaseline2D, StressProfile, StressSettings, StressSolver2D, SupportNodeId, Vec2,
    apply_fracture_commands,
    snapshot::{SnapshotMode, encode_family_snapshot, restore_family_snapshot},
    sort_fracture_commands, sort_stress_fracture_command_groups, split_dirty_actors,
};
use fracture_voxel::{AuthoredVoxelAsset, VoxelRuntime};
use rapier2d::prelude::*;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use thiserror::Error;

use crate::collider_sync::{
    ActorColliderBuildKind, ActorPhysicsHandles, ColliderLodSettings, DestructibleActorRef,
    FxPhysicsSyncReport, ImpulseJointHandleReplacement, VoxelContact, actor_body_builder_at,
    actor_collider_build, actor_default_contact_material,
};
use crate::connect_api::{
    DynamicStructuralConnectionDesc, StaticAnchorBodyPolicy, StaticAnchorConnectionDesc,
};
use crate::contact_map::{DestructibleActorContactMetadata, collider_key, rigid_body_key};
use crate::hooks::{
    ContactMaterialProperties, FxContactHooks, HookObservation, QuickImpactSettings,
};
use crate::impulse_readback::{collect_contact_impulse_inputs, collect_quick_impact_inputs};
use crate::joint_feedback::collect_joint_feedback_stress;
use crate::pipeline::{
    ACTIVE_BODY_BUDGET, FxFamilyBodyMode, FxFamilyDelta, FxFamilyDeltaKind,
    FxPerformanceBudgetReport, FxStepDiagnostics, FxStepReport, FxStepWithDiagnostics,
    OCCUPIED_VOXEL_BUDGET, SUPPORT_NODE_BUDGET,
};
use crate::replay::{FxRapierReplayCommand, FxRapierReplayTickReport, sort_replay_commands};
use crate::snapshot::{
    ActorPhysicsSnapshot, AppliedStaticAnchorPolicySnapshot, BodyActorSnapshot,
    BodyBaselineSnapshot, BodyTypeSnapshot, ColliderActorSnapshot, ColliderVoxelSnapshot,
    FxRapierFamilySnapshot, FxRapierSnapshotError, FxRapierWorldSnapshot,
    PrestressBaselineEdgeSnapshot, PrestressBaselineSnapshot, PrestressBaselineTargetSnapshot,
    StaticAnchorPolicySnapshot, StressSettingsSnapshot, VoxelContactSnapshot,
    decode_rapier_owned_state, decode_world_snapshot, encode_rapier_owned_state,
    encode_world_snapshot,
};

#[derive(Debug, Error, PartialEq)]
pub enum FxRapierError {
    #[error("family {0:?} already exists")]
    DuplicateFamily(FxFamilyId),
    #[error("unknown family {0:?}")]
    UnknownFamily(FxFamilyId),
    #[error("unknown actor {actor:?} in family {family:?}")]
    UnknownActor {
        family: FxFamilyId,
        actor: FxActorId,
    },
    #[error(
        "missing split parent snapshot for child {child:?} from parent {parent:?} in family {family:?}"
    )]
    MissingSplitParentSnapshot {
        family: FxFamilyId,
        parent: FxActorId,
        child: FxActorId,
    },
    #[error(transparent)]
    Connection(#[from] ConnectionError),
    #[error("connection policy {0:?} is reserved for a future Rapier adapter implementation")]
    UnsupportedConnectionPolicy(DynamicConnectionPolicy),
    #[error("deterministic replay API requires deterministic snapshot mode")]
    ReplayRequiresDeterministicMode,
    #[error("replay command references unknown family {0:?}")]
    UnknownReplayFamily(FxFamilyId),
    #[error("duplicate ambiguous replay key at tick {tick} stable_order {stable_order}")]
    DuplicateReplayKey { tick: u64, stable_order: u64 },
    #[error("invalid voxel destructible update")]
    InvalidVoxelUpdate,
    #[error("split family promotion is unsupported: {0}")]
    UnsupportedSplitFamilyPromotion(&'static str),
    #[error(transparent)]
    Voxel(#[from] fracture_voxel::VoxelError),
    #[error(transparent)]
    Snapshot(#[from] FxRapierSnapshotError),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FractureFieldMode {
    Stress,
    DirectDamage,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FractureField2D {
    pub family: Option<FxFamilyId>,
    pub center: Vec2,
    pub radius: f32,
    pub force: Vec2,
    pub health_loss: f32,
    pub effective_length_loss: f32,
    pub mode: FractureFieldMode,
    pub source: DamageSource,
}

impl FractureField2D {
    pub fn stress(center: Vec2, radius: f32, force: Vec2) -> Self {
        Self {
            family: None,
            center,
            radius,
            force,
            health_loss: 0.0,
            effective_length_loss: 0.0,
            mode: FractureFieldMode::Stress,
            source: DamageSource::Stress,
        }
    }

    pub fn direct_damage(center: Vec2, radius: f32, health_loss: f32) -> Self {
        Self {
            family: None,
            center,
            radius,
            force: Vec2::ZERO,
            health_loss,
            effective_length_loss: health_loss,
            mode: FractureFieldMode::DirectDamage,
            source: DamageSource::Script,
        }
    }

    pub fn with_family(mut self, family: FxFamilyId) -> Self {
        self.family = Some(family);
        self
    }

    pub fn with_effective_length_loss(mut self, loss: f32) -> Self {
        self.effective_length_loss = loss;
        self
    }

    pub fn with_source(mut self, source: DamageSource) -> Self {
        self.source = source;
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FractureFieldEffect {
    pub family: FxFamilyId,
    pub actor: FxActorId,
    pub node: SupportNodeId,
    pub mode: FractureFieldMode,
    pub weight: f32,
}

#[derive(Clone, Debug)]
pub(crate) struct DestructibleFamily {
    pub(crate) runtime: VoxelRuntime,
    pub(crate) physics: BTreeMap<FxActorId, ActorPhysicsState>,
}

impl DestructibleFamily {
    fn new(family_id: FxFamilyId, asset: AuthoredVoxelAsset) -> Self {
        Self {
            runtime: VoxelRuntime::instantiate(family_id, asset),
            physics: BTreeMap::new(),
        }
    }

    pub(crate) fn asset(&self) -> &AuthoredVoxelAsset {
        self.runtime.asset()
    }

    pub(crate) fn family(&self) -> &FxFamily {
        self.runtime.family()
    }

    pub(crate) fn family_mut(&mut self) -> &mut FxFamily {
        self.runtime.family_mut()
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ActorPhysicsState {
    pub(crate) handles: ActorPhysicsHandles,
    pub(crate) body_local_origin_in_asset: Vec2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FxActorBodyType {
    Dynamic,
    KinematicVelocityBased,
    Fixed,
    KinematicPositionBased,
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FxActorAppliedStaticAnchorPolicy {
    None,
    Preserve,
    Fixed,
    KinematicVelocityBased,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FxRapierHandleReadback {
    pub index: u32,
    pub generation: u32,
    pub packed_id: u64,
}

#[cfg(test)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FxActorStateReadback {
    pub family_id: FxFamilyId,
    pub actor_id: FxActorId,
    pub body_type: FxActorBodyType,
    pub has_body: bool,
    pub body_handle: Option<FxRapierHandleReadback>,
    pub has_collider: bool,
    pub collider_handle: Option<FxRapierHandleReadback>,
    pub applied_static_anchor_policy: FxActorAppliedStaticAnchorPolicy,
    pub live_external_anchor_count: usize,
    pub live_non_preserve_static_anchor_count: usize,
    pub occupied_node_count: usize,
    pub occupied_voxel_count: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FxFamilyStateReadback {
    pub family_id: FxFamilyId,
    pub actor_count: usize,
    pub body_count: usize,
    pub collider_count: usize,
    pub single_body_type: Option<FxActorBodyType>,
    pub single_body_handle: Option<FxRapierHandleReadback>,
    pub single_collider_handle: Option<FxRapierHandleReadback>,
    pub occupied_node_count: usize,
    pub occupied_voxel_count: usize,
}

#[derive(Clone, Debug)]
struct FamilyStressSolveJob<'a> {
    family_id: FxFamilyId,
    family: &'a FxFamily,
    context: StressContext2D,
    inputs: Vec<StressInput>,
}

#[derive(Clone, Debug)]
struct FamilyStressSolveResult {
    family_id: FxFamilyId,
    profile: StressProfile,
    commands: Vec<FractureCommand>,
    command_groups: Vec<StressFractureCommandGroup>,
}

#[derive(Clone, Debug)]
struct StressInputBuckets {
    inputs_by_family: BTreeMap<FxFamilyId, Vec<StressInput>>,
    known_non_empty_family_count: usize,
}

impl FamilyStressSolveJob<'_> {
    fn solve(self, solver: &StressSolver2D, frame_cap: u16) -> FamilyStressSolveResult {
        let stress_report =
            solver.generate_with_context_and_profile(self.family, &self.context, &self.inputs);
        let mut profile = stress_report.profile;
        profile.frame_cap = frame_cap;
        profile.generated_commands_after_cap = 0;
        FamilyStressSolveResult {
            family_id: self.family_id,
            profile,
            commands: stress_report.commands,
            command_groups: stress_report.command_groups,
        }
    }
}

fn stress_command_group_cap_enabled(settings: StressSettings) -> bool {
    settings.fracture_energy_budget < f32::MAX
        || settings.beam_bending_moment_scale > 0.0
        || settings.section_aggregation_max_bonds > 1
}

#[derive(Clone, Copy, Debug)]
enum VoxelMetadataValidation {
    Exact,
    Captured,
}

impl VoxelMetadataValidation {
    fn accepts(self, actual: &[VoxelContact], expected: &[VoxelContact]) -> bool {
        match self {
            Self::Exact => actual == expected,
            Self::Captured => {
                let mut expected_contacts = BTreeSet::new();
                for contact in expected {
                    expected_contacts.insert(voxel_contact_key(contact));
                }
                let mut actual_contacts = BTreeSet::new();
                !actual.is_empty()
                    && actual.iter().all(|contact| {
                        let key = voxel_contact_key(contact);
                        expected_contacts.contains(&key) && actual_contacts.insert(key)
                    })
            }
        }
    }
}

fn voxel_contact_key(contact: &VoxelContact) -> (u32, u32, u32, u16, u32) {
    (
        contact.coord.x,
        contact.coord.y,
        contact.node.0,
        contact.contact_material,
        contact.subshape,
    )
}

fn field_weight(distance: f32, radius: f32) -> f32 {
    if radius <= f32::EPSILON {
        1.0
    } else {
        (1.0 - distance / radius).clamp(0.05, 1.0)
    }
}

fn actor_contact_metadata(
    actor: &fracture_core::FxActor,
    family: &FxFamily,
    asset: &AuthoredVoxelAsset,
    lod: ColliderLodSettings,
) -> DestructibleActorContactMetadata {
    let occupied_voxels = actor
        .owned_nodes
        .iter()
        .filter_map(|node| asset.core().node(*node))
        .map(|node| {
            node.voxels
                .iter()
                .filter(|c| family.is_voxel_alive(**c))
                .count()
        })
        .sum::<usize>();
    let support_nodes = actor.owned_nodes.len();
    DestructibleActorContactMetadata {
        occupied_voxels,
        support_nodes,
        small_debris: lod.enabled
            && lod.small_debris_max_nodes == 1
            && support_nodes == 1
            && occupied_voxels <= lod.small_debris_max_voxels,
    }
}

pub struct FxRapierWorld2D {
    pub(crate) gravity: Vector,
    pub(crate) integration_parameters: IntegrationParameters,
    pipeline: PhysicsPipeline,
    islands: IslandManager,
    broad_phase: BroadPhaseBvh,
    narrow_phase: NarrowPhase,
    pub(crate) bodies: RigidBodySet,
    pub(crate) colliders: ColliderSet,
    impulse_joints: ImpulseJointSet,
    multibody_joints: MultibodyJointSet,
    soft_bodies: SoftBodySet,
    ccd_solver: CCDSolver,
    hooks: FxContactHooks,
    stress_solver: StressSolver2D,
    lod_settings: ColliderLodSettings,
    pub(crate) families: BTreeMap<FxFamilyId, DestructibleFamily>,
    prestress_baselines: BTreeMap<FxFamilyId, StressLoadBaseline2D>,
    body_actors: BTreeMap<(u32, u32), DestructibleActorRef>,
    static_anchor_policies: BTreeMap<(FxFamilyId, ExternalBondId), StaticAnchorBodyPolicy>,
    applied_static_anchor_policies: BTreeMap<(FxFamilyId, FxActorId), StaticAnchorBodyPolicy>,
    static_anchor_body_baselines: BTreeMap<(FxFamilyId, FxActorId), RigidBodyType>,
    fracture_fields: Vec<FractureField2D>,
    pending_field_fracture_commands: Vec<FractureCommand>,
    next_generated_family_id: u32,
    next_family_delta_id: u64,
    pub(crate) snapshot_mode: SnapshotMode,
    pub(crate) tick: u64,
}

#[derive(Clone, Copy, Debug)]
struct BodySnapshot {
    position: Pose,
    world_center_of_mass: Vector,
    linvel: Vector,
    angvel: f32,
    ccd_enabled: bool,
    soft_ccd_prediction: f32,
    was_sleeping: bool,
    body_local_origin_in_asset: Vec2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum JointEndpoint {
    Body1,
    Body2,
}

#[derive(Clone, Debug)]
struct SplitJointEndpointRemap {
    joint: ImpulseJointHandle,
    endpoint: JointEndpoint,
    old_body: RigidBodyHandle,
    new_actor: FxActorId,
    asset_anchor: Vec2,
}

impl Default for FxRapierWorld2D {
    fn default() -> Self {
        Self::new()
    }
}

impl FxRapierWorld2D {
    pub fn new() -> Self {
        Self {
            gravity: Vector::new(0.0, -9.81),
            integration_parameters: IntegrationParameters::default(),
            pipeline: PhysicsPipeline::new(),
            islands: IslandManager::new(),
            broad_phase: BroadPhaseBvh::new(),
            narrow_phase: NarrowPhase::new(),
            bodies: RigidBodySet::new(),
            colliders: ColliderSet::new(),
            impulse_joints: ImpulseJointSet::new(),
            multibody_joints: MultibodyJointSet::new(),
            soft_bodies: SoftBodySet::new(),
            ccd_solver: CCDSolver::new(),
            hooks: FxContactHooks::new(),
            stress_solver: StressSolver2D::new(StressSettings::default()),
            lod_settings: ColliderLodSettings::default(),
            families: BTreeMap::new(),
            prestress_baselines: BTreeMap::new(),
            body_actors: BTreeMap::new(),
            static_anchor_policies: BTreeMap::new(),
            applied_static_anchor_policies: BTreeMap::new(),
            static_anchor_body_baselines: BTreeMap::new(),
            fracture_fields: Vec::new(),
            pending_field_fracture_commands: Vec::new(),
            next_generated_family_id: 1,
            next_family_delta_id: 1,
            snapshot_mode: SnapshotMode::Normal,
            tick: 0,
        }
    }

    pub fn set_stress_settings(&mut self, settings: StressSettings) {
        self.stress_solver = StressSolver2D::new(settings);
        self.prestress_baselines.clear();
    }

    pub fn stress_settings(&self) -> StressSettings {
        self.stress_solver.settings
    }

    pub fn lod_settings(&self) -> ColliderLodSettings {
        self.lod_settings
    }

    #[cfg(test)]
    pub(crate) fn set_lod_settings(&mut self, settings: ColliderLodSettings) {
        self.lod_settings = settings;
    }

    pub fn performance_budget_report(&self) -> FxPerformanceBudgetReport {
        let (occupied_voxels, support_nodes) =
            self.families
                .values()
                .fold((0usize, 0usize), |(occupied, support), entry| {
                    let metrics = entry.asset().metrics();
                    (
                        occupied + metrics.occupied_voxels,
                        support + metrics.support_nodes,
                    )
                });
        FxPerformanceBudgetReport {
            occupied_voxels,
            occupied_voxel_budget: OCCUPIED_VOXEL_BUDGET,
            support_nodes,
            support_node_budget: SUPPORT_NODE_BUDGET,
            active_bodies: self
                .families
                .values()
                .map(|entry| entry.physics.len())
                .sum(),
            active_body_budget: ACTIVE_BODY_BUDGET,
        }
    }

    pub fn validate_performance_budget(
        &self,
    ) -> Result<FxPerformanceBudgetReport, FxPerformanceBudgetReport> {
        let report = self.performance_budget_report();
        if report.within_budget() {
            Ok(report)
        } else {
            Err(report)
        }
    }

    pub fn gravity(&self) -> Vector {
        self.gravity
    }

    pub fn set_gravity(&mut self, gravity: Vector) {
        self.gravity = gravity;
    }

    pub fn integration_parameters(&self) -> &IntegrationParameters {
        &self.integration_parameters
    }

    pub fn integration_parameters_mut(&mut self) -> &mut IntegrationParameters {
        &mut self.integration_parameters
    }

    pub fn snapshot_mode(&self) -> SnapshotMode {
        self.snapshot_mode
    }

    pub fn set_snapshot_mode(&mut self, mode: SnapshotMode) {
        self.snapshot_mode = mode;
        if mode == SnapshotMode::Deterministic {
            self.lod_settings = ColliderLodSettings::disabled();
        }
    }

    pub fn tick(&self) -> u64 {
        self.tick
    }

    pub fn allocate_family_id(&mut self) -> FxFamilyId {
        self.allocate_generated_family_id()
    }

    pub fn encode_families_deterministic_bytes(&self) -> Result<Vec<u8>, FxRapierError> {
        let mut out = Vec::new();
        let write_u8 = |buf: &mut Vec<u8>, v: u8| buf.push(v);
        let write_u32 = |buf: &mut Vec<u8>, v: u32| buf.extend_from_slice(&v.to_le_bytes());
        let write_u64 = |buf: &mut Vec<u8>, v: u64| buf.extend_from_slice(&v.to_le_bytes());
        let canon_f32_bits = |v: f32| -> u32 {
            if v == 0.0 {
                0.0f32.to_bits()
            } else if v.is_nan() {
                0x7fc0_0000
            } else {
                v.to_bits()
            }
        };

        out.extend_from_slice(b"AFXDET01");
        write_u64(&mut out, self.tick);
        write_u32(&mut out, self.next_generated_family_id);
        write_u32(&mut out, self.families.len() as u32);
        for (family_id, entry) in &self.families {
            write_u32(&mut out, family_id.0);
            let asset_bytes = entry
                .asset()
                .to_snapshot_bytes()
                .map_err(FxRapierSnapshotError::Voxel)?;
            write_u32(&mut out, asset_bytes.len() as u32);
            out.extend_from_slice(&asset_bytes);
            let core_bytes = fracture_core::snapshot::encode_family_snapshot(
                entry.family(),
                SnapshotMode::Deterministic,
            )
            .map_err(FxRapierSnapshotError::Core)?;
            write_u32(&mut out, core_bytes.len() as u32);
            out.extend_from_slice(&core_bytes);
            write_u32(&mut out, entry.physics.len() as u32);
            for (actor_id, state) in &entry.physics {
                write_u32(&mut out, actor_id.0);
                write_u32(&mut out, canon_f32_bits(state.body_local_origin_in_asset.x));
                write_u32(&mut out, canon_f32_bits(state.body_local_origin_in_asset.y));
                let pos = self.bodies.get(state.handles.body).map(|b| *b.position());
                write_u8(&mut out, u8::from(pos.is_some()));
                if let Some(p) = pos {
                    write_u32(&mut out, canon_f32_bits(p.translation.x));
                    write_u32(&mut out, canon_f32_bits(p.translation.y));
                    write_u32(&mut out, canon_f32_bits(p.rotation.angle()));
                }
            }
        }
        write_u32(&mut out, self.static_anchor_policies.len() as u32);
        for ((family_id, bond_id), policy) in &self.static_anchor_policies {
            write_u32(&mut out, family_id.0);
            write_u32(&mut out, bond_id.0);
            let tag = match policy {
                StaticAnchorBodyPolicy::Preserve => 0u8,
                StaticAnchorBodyPolicy::Fixed => 1u8,
                StaticAnchorBodyPolicy::KinematicVelocityBased => 2u8,
            };
            write_u8(&mut out, tag);
        }
        write_u32(&mut out, self.prestress_baselines.len() as u32);
        for (family_id, baseline) in &self.prestress_baselines {
            let snap = prestress_baseline_to_snapshot(*family_id, baseline);
            write_u32(&mut out, snap.family.0);
            write_u64(&mut out, snap.topology_signature);
            write_u32(&mut out, canon_f32_bits(snap.gravity[0]));
            write_u32(&mut out, canon_f32_bits(snap.gravity[1]));
            write_u32(&mut out, snap.loads.len() as u32);
            for load in &snap.loads {
                match load.target {
                    crate::snapshot::PrestressBaselineTargetSnapshot::Bond(id) => {
                        write_u8(&mut out, 0);
                        write_u32(&mut out, id.0);
                    }
                    crate::snapshot::PrestressBaselineTargetSnapshot::ExternalBond(id) => {
                        write_u8(&mut out, 1);
                        write_u32(&mut out, id.0);
                    }
                    crate::snapshot::PrestressBaselineTargetSnapshot::Connection(id) => {
                        write_u8(&mut out, 2);
                        write_u32(&mut out, id.0);
                    }
                }
                write_u32(&mut out, canon_f32_bits(load.node_a_force[0]));
                write_u32(&mut out, canon_f32_bits(load.node_a_force[1]));
                write_u32(&mut out, canon_f32_bits(load.node_b_force[0]));
                write_u32(&mut out, canon_f32_bits(load.node_b_force[1]));
            }
        }
        Ok(out)
    }

    pub fn snapshot(&self) -> Result<Vec<u8>, FxRapierError> {
        ensure_snapshot_mode_available(self.snapshot_mode)?;
        ensure_deterministic_lod_disabled(self.snapshot_mode, self.lod_settings)?;
        Ok(encode_world_snapshot(&self.capture_snapshot()?))
    }

    pub fn restore_snapshot(bytes: &[u8]) -> Result<Self, FxRapierError> {
        let (_, snapshot) = decode_world_snapshot(bytes)?;
        ensure_snapshot_mode_available(snapshot.mode)?;
        Self::from_snapshot(snapshot)
    }

    pub fn rigid_bodies(&self) -> &RigidBodySet {
        &self.bodies
    }

    pub fn rigid_bodies_mut(&mut self) -> &mut RigidBodySet {
        &mut self.bodies
    }

    pub fn colliders(&self) -> &ColliderSet {
        &self.colliders
    }

    pub fn colliders_mut(&mut self) -> &mut ColliderSet {
        &mut self.colliders
    }

    pub fn insert_rigid_body(&mut self, body: impl Into<RigidBody>) -> RigidBodyHandle {
        self.bodies.insert(body)
    }

    pub fn insert_collider_with_parent(
        &mut self,
        collider: impl Into<Collider>,
        parent: RigidBodyHandle,
    ) -> ColliderHandle {
        self.colliders
            .insert_with_parent(collider.into(), parent, &mut self.bodies)
    }

    pub fn insert_impulse_joint(
        &mut self,
        body1: RigidBodyHandle,
        body2: RigidBodyHandle,
        data: impl Into<GenericJoint>,
        wake_up: bool,
    ) -> ImpulseJointHandle {
        self.impulse_joints.insert(body1, body2, data, wake_up)
    }

    pub fn impulse_joints(&self) -> &ImpulseJointSet {
        &self.impulse_joints
    }

    pub fn impulse_joints_mut(&mut self) -> &mut ImpulseJointSet {
        &mut self.impulse_joints
    }

    pub fn multibody_joints(&self) -> &MultibodyJointSet {
        &self.multibody_joints
    }

    pub fn islands(&self) -> &IslandManager {
        &self.islands
    }

    pub fn broad_phase(&self) -> &BroadPhaseBvh {
        &self.broad_phase
    }

    pub fn narrow_phase(&self) -> &NarrowPhase {
        &self.narrow_phase
    }

    pub fn ccd_solver(&self) -> &CCDSolver {
        &self.ccd_solver
    }

    pub fn drain_contact_hook_observations(&self) -> Vec<HookObservation> {
        self.hooks.drain_observations()
    }

    pub fn set_observation_recording_enabled(&self, enabled: bool) {
        self.hooks.set_observation_recording_enabled(enabled);
    }

    #[cfg(test)]
    pub(crate) fn contact_registry_snapshot(&self) -> crate::hooks::ContactMaterialRegistry {
        self.hooks
            .registry()
            .read()
            .expect("contact material registry poisoned")
            .clone()
    }

    pub fn set_contact_material_properties(
        &self,
        material: u16,
        properties: ContactMaterialProperties,
    ) {
        self.hooks.set_material_properties(material, properties);
    }

    pub fn set_quick_impact_settings(&self, settings: QuickImpactSettings) {
        self.hooks.set_quick_impact_settings(settings);
    }

    pub fn quick_impact_settings(&self) -> QuickImpactSettings {
        self.hooks.quick_impact_settings()
    }

    pub fn contact_hooks(&self) -> &FxContactHooks {
        &self.hooks
    }

    pub fn has_active_work(&self) -> bool {
        !self.families.is_empty()
            || !self.fracture_fields.is_empty()
            || !self.pending_field_fracture_commands.is_empty()
    }

    pub fn collider_owner(&self, collider: ColliderHandle) -> Option<(FxFamilyId, FxActorId)> {
        self.hooks.collider_actor(collider)
    }

    pub fn collect_live_handles(
        &self,
        out_bodies: &mut Vec<RigidBodyHandle>,
        out_colliders: &mut Vec<ColliderHandle>,
    ) {
        out_bodies.clear();
        out_colliders.clear();
        for entry in self.families.values() {
            for actor_state in entry.physics.values() {
                out_bodies.push(actor_state.handles.body);
                out_colliders.push(actor_state.handles.collider);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn swap_external_physics_sets(
        &mut self,
        gravity: &mut Vector,
        integration_parameters: &mut IntegrationParameters,
        islands: &mut IslandManager,
        broad_phase: &mut BroadPhaseBvh,
        narrow_phase: &mut NarrowPhase,
        bodies: &mut RigidBodySet,
        colliders: &mut ColliderSet,
        impulse_joints: &mut ImpulseJointSet,
        multibody_joints: &mut MultibodyJointSet,
        soft_bodies: &mut SoftBodySet,
    ) {
        std::mem::swap(&mut self.gravity, gravity);
        std::mem::swap(&mut self.integration_parameters, integration_parameters);
        std::mem::swap(&mut self.islands, islands);
        std::mem::swap(&mut self.broad_phase, broad_phase);
        std::mem::swap(&mut self.narrow_phase, narrow_phase);
        std::mem::swap(&mut self.bodies, bodies);
        std::mem::swap(&mut self.colliders, colliders);
        std::mem::swap(&mut self.impulse_joints, impulse_joints);
        std::mem::swap(&mut self.multibody_joints, multibody_joints);
        std::mem::swap(&mut self.soft_bodies, soft_bodies);
    }

    #[cfg(test)]
    pub(crate) fn suppress_tunnel_window_active_for_test(
        &self,
        projectile_collider: ColliderHandle,
        family: FxFamilyId,
    ) -> bool {
        self.hooks
            .suppress_tunnel_window_active(projectile_collider, family)
    }

    #[cfg(test)]
    pub(crate) fn contact_pair_solver_flags_for_test(
        &self,
        collider1: ColliderHandle,
        collider2: ColliderHandle,
    ) -> Option<SolverFlags> {
        self.hooks.filter_contact_pair(&PairFilterContext {
            bodies: &self.bodies,
            colliders: &self.colliders,
            collider1,
            collider2,
            rigid_body1: self.colliders[collider1].parent(),
            rigid_body2: self.colliders[collider2].parent(),
        })
    }

    pub fn set_material_impact_hardness(&self, material: u16, hardness: f32) {
        self.hooks.set_material_impact_hardness(material, hardness);
    }

    pub fn material_impact_hardness(&self, material: u16) -> f32 {
        self.hooks.material_impact_hardness(material)
    }

    pub fn queue_fracture_field(&mut self, field: FractureField2D) {
        if field.radius.is_finite() && field.radius >= 0.0 {
            self.fracture_fields.push(field);
        }
    }

    pub fn apply_direct_damage_field_promoting_children(
        &mut self,
        field: FractureField2D,
    ) -> Result<Vec<FxFamilyDelta>, FxRapierError> {
        if !field.radius.is_finite()
            || field.radius < 0.0
            || !matches!(field.mode, FractureFieldMode::DirectDamage)
        {
            return Ok(Vec::new());
        }
        let family_ids = match field.family {
            Some(family_id) => vec![family_id],
            None => self.family_ids(),
        };
        let mut damage_command_id = 0u32;
        let mut all_deltas = Vec::new();
        for family_id in family_ids {
            let mut commands = Vec::new();
            {
                let Some(entry) = self.families.get(&family_id) else {
                    continue;
                };
                self.collect_direct_damage_commands_for_family(
                    &field,
                    family_id,
                    entry,
                    &mut damage_command_id,
                    None,
                    &mut commands,
                );
            }
            if !commands.is_empty() {
                let (_step, deltas) =
                    self.apply_fracture_commands_promoting_children(family_id, &commands)?;
                all_deltas.extend(deltas);
            }
        }
        Ok(all_deltas)
    }

    pub fn clear_fracture_fields(&mut self) {
        self.fracture_fields.clear();
        self.pending_field_fracture_commands.clear();
    }

    pub fn add_destructible(
        &mut self,
        family_id: FxFamilyId,
        asset: AuthoredVoxelAsset,
    ) -> Result<(), FxRapierError> {
        if self.families.contains_key(&family_id) {
            return Err(FxRapierError::DuplicateFamily(family_id));
        }
        self.families
            .insert(family_id, DestructibleFamily::new(family_id, asset));
        self.next_generated_family_id = self.next_generated_family_id.max(family_id.0 + 1);
        self.sync_family_actors(family_id)
    }

    pub fn remove_destructible(&mut self, family_id: FxFamilyId) -> Result<(), FxRapierError> {
        if !self.families.contains_key(&family_id) {
            return Err(FxRapierError::UnknownFamily(family_id));
        }
        let actor_ids = self
            .families
            .get(&family_id)
            .map(|entry| entry.physics.keys().copied().collect::<Vec<_>>())
            .unwrap_or_default();
        for actor_id in actor_ids {
            self.remove_actor_handles(family_id, actor_id);
        }
        self.families.remove(&family_id);
        self.prestress_baselines.remove(&family_id);
        self.static_anchor_policies
            .retain(|(family, _), _| *family != family_id);
        self.applied_static_anchor_policies
            .retain(|(family, _), _| *family != family_id);
        self.static_anchor_body_baselines
            .retain(|(family, _), _| *family != family_id);
        self.pending_field_fracture_commands
            .retain(|command| command.order_key.family_id != family_id);
        Ok(())
    }

    pub fn remove_destructible_voxels(
        &mut self,
        family_id: FxFamilyId,
        coords: &[GridCoord],
    ) -> Result<(usize, Vec<FxFamilyDelta>), FxRapierError> {
        if coords.is_empty() {
            return Ok((0, Vec::new()));
        }
        let parent_snapshots = self.snapshot_family_bodies(family_id);
        let (removed, split_events) = {
            let entry = self
                .families
                .get_mut(&family_id)
                .ok_or(FxRapierError::UnknownFamily(family_id))?;
            let removed = entry.family_mut().remove_voxels(coords);
            if removed == 0 {
                return Ok((0, Vec::new()));
            }
            let split_events = split_dirty_actors(entry.family_mut());
            (removed, split_events)
        };
        self.invalidate_prestress_baseline(family_id);
        let deltas = if !split_events.is_empty() {
            let (_report, deltas) = self.sync_split_family_actors_promoting_children(
                family_id,
                &parent_snapshots,
                &split_events,
            )?;
            deltas
        } else {
            let actor_ids = self
                .families
                .get(&family_id)
                .map(|entry| entry.physics.keys().copied().collect::<Vec<_>>())
                .unwrap_or_default();
            for actor_id in actor_ids {
                let has_live = self
                    .families
                    .get(&family_id)
                    .and_then(|entry| {
                        let fam = entry.family();
                        let act = fam.actor(actor_id)?;
                        Some(
                            act.owned_nodes
                                .iter()
                                .any(|n| fam.alive_voxels_of_node(*n).next().is_some()),
                        )
                    })
                    .unwrap_or(false);
                if !has_live {
                    self.remove_actor_handles(family_id, actor_id);
                } else {
                    let _ = self.rebuild_actor_collider_preserving_body(
                        family_id,
                        actor_id,
                        parent_snapshots.get(&actor_id).copied(),
                        false,
                    )?;
                }
            }
            self.reconcile_static_anchor_body_policies(family_id)?;
            Vec::new()
        };
        Ok((removed, deltas))
    }

    pub fn update_destructible_from_voxels(
        &mut self,
        family_id: FxFamilyId,
        asset: AuthoredVoxelAsset,
    ) -> Result<(FxPhysicsSyncReport, Vec<FxFamilyDelta>), FxRapierError> {
        if !self.families.contains_key(&family_id) {
            self.add_destructible(family_id, asset)?;
            let delta =
                self.family_delta_for_state(FxFamilyDeltaKind::Created, FxFamilyId(0), family_id)?;
            return Ok((FxPhysicsSyncReport::default(), vec![delta]));
        }

        let parent_snapshots = self.snapshot_family_bodies(family_id);
        let split_events = {
            let entry = self
                .families
                .get_mut(&family_id)
                .ok_or(FxRapierError::UnknownFamily(family_id))?;
            entry
                .runtime
                .apply_asset_update(asset)
                .map_err(|_| FxRapierError::InvalidVoxelUpdate)?;
            split_dirty_actors(entry.family_mut())
        };
        self.invalidate_prestress_baseline(family_id);
        if !split_events.is_empty() {
            self.sync_split_family_actors_promoting_children(
                family_id,
                &parent_snapshots,
                &split_events,
            )
        } else {
            self.sync_family_actors(family_id)?;
            let delta =
                self.family_delta_for_state(FxFamilyDeltaKind::Updated, FxFamilyId(0), family_id)?;
            Ok((FxPhysicsSyncReport::default(), vec![delta]))
        }
    }

    pub fn family(&self, family_id: FxFamilyId) -> Option<&FxFamily> {
        self.families.get(&family_id).map(|entry| entry.family())
    }

    fn allocate_generated_family_id(&mut self) -> FxFamilyId {
        loop {
            let family_id = FxFamilyId(self.next_generated_family_id.max(1));
            self.next_generated_family_id = family_id.0.saturating_add(1);
            if !self.families.contains_key(&family_id) {
                return family_id;
            }
        }
    }

    fn next_family_delta_id(&mut self) -> u64 {
        let id = self.next_family_delta_id;
        self.next_family_delta_id = self.next_family_delta_id.saturating_add(1);
        id
    }

    pub fn actor_handles(
        &self,
        family: FxFamilyId,
        actor: FxActorId,
    ) -> Option<ActorPhysicsHandles> {
        self.families
            .get(&family)
            .and_then(|entry| entry.physics.get(&actor).map(|state| state.handles))
    }

    pub fn actor_body_local_origin(&self, family_id: FxFamilyId, actor_id: FxActorId) -> Option<Vec2> {
        self.families
            .get(&family_id)
            .and_then(|entry| entry.physics.get(&actor_id))
            .map(|state| state.body_local_origin_in_asset)
    }

    pub fn actor_handles_result(
        &self,
        family: FxFamilyId,
        actor: FxActorId,
    ) -> Result<ActorPhysicsHandles, FxRapierError> {
        self.actor_handles(family, actor)
            .ok_or(FxRapierError::UnknownActor { family, actor })
    }

    #[cfg(test)]
    pub(crate) fn read_actor_state(
        &self,
        family_id: FxFamilyId,
        actor_id: FxActorId,
    ) -> Result<FxActorStateReadback, FxRapierError> {
        let entry = self
            .families
            .get(&family_id)
            .ok_or(FxRapierError::UnknownFamily(family_id))?;
        let actor = entry
            .family()
            .actor(actor_id)
            .ok_or(FxRapierError::UnknownActor {
                family: family_id,
                actor: actor_id,
            })?;

        let mut live_external_anchor_count = 0usize;
        let mut live_non_preserve_static_anchor_count = 0usize;
        for (bond_id, bond) in entry.family().external_bonds() {
            if bond.runtime.is_broken() || entry.family().node_owner(bond.node) != Some(actor_id) {
                continue;
            }
            live_external_anchor_count += 1;
            let policy = self
                .static_anchor_policies
                .get(&(family_id, *bond_id))
                .copied()
                .unwrap_or(StaticAnchorBodyPolicy::Preserve);
            if policy != StaticAnchorBodyPolicy::Preserve {
                live_non_preserve_static_anchor_count += 1;
            }
        }

        let state = entry.physics.get(&actor_id);
        let body = state.and_then(|state| {
            self.bodies
                .get(state.handles.body)
                .map(|body| (state.handles.body, body))
        });
        let collider = state.and_then(|state| {
            self.colliders
                .get(state.handles.collider)
                .map(|_| state.handles.collider)
        });
        let occupied_voxel_count = actor
            .owned_nodes
            .iter()
            .filter_map(|node| entry.asset().core().node(*node))
            .map(|node| node.voxels.len())
            .sum();

        Ok(FxActorStateReadback {
            family_id,
            actor_id,
            body_type: body
                .map(|(_, body)| fx_actor_body_type_from_rapier(body.body_type()))
                .unwrap_or(FxActorBodyType::Dynamic),
            has_body: body.is_some(),
            body_handle: body.map(|(handle, _)| rapier_handle_readback(handle.into_raw_parts())),
            has_collider: collider.is_some(),
            collider_handle: collider.map(|handle| rapier_handle_readback(handle.into_raw_parts())),
            applied_static_anchor_policy: self
                .applied_static_anchor_policies
                .get(&(family_id, actor_id))
                .copied()
                .map(fx_actor_anchor_policy_from_static_anchor_policy)
                .unwrap_or(FxActorAppliedStaticAnchorPolicy::None),
            live_external_anchor_count,
            live_non_preserve_static_anchor_count,
            occupied_node_count: actor.owned_nodes.len(),
            occupied_voxel_count,
        })
    }

    pub fn read_family_state(
        &self,
        family_id: FxFamilyId,
    ) -> Result<FxFamilyStateReadback, FxRapierError> {
        let entry = self
            .families
            .get(&family_id)
            .ok_or(FxRapierError::UnknownFamily(family_id))?;

        let mut occupied_node_count = 0usize;
        let mut occupied_voxel_count = 0usize;
        for (_, actor) in entry.family().actors() {
            occupied_node_count += actor.owned_nodes.len();
            occupied_voxel_count += actor
                .owned_nodes
                .iter()
                .filter_map(|node_id| entry.asset().core().node(*node_id))
                .map(|node| node.voxels.len())
                .sum::<usize>();
        }

        let live_body_handles = entry
            .physics
            .values()
            .filter_map(|state| {
                self.bodies
                    .get(state.handles.body)
                    .map(|body| (state.handles.body, body.body_type()))
            })
            .collect::<Vec<_>>();
        let live_collider_handles = entry
            .physics
            .values()
            .filter_map(|state| {
                self.colliders
                    .get(state.handles.collider)
                    .map(|_| state.handles.collider)
            })
            .collect::<Vec<_>>();
        let single_body = if live_body_handles.len() == 1 {
            live_body_handles.first().copied()
        } else {
            None
        };
        let single_collider = if live_collider_handles.len() == 1 {
            live_collider_handles.first().copied()
        } else {
            None
        };

        Ok(FxFamilyStateReadback {
            family_id,
            actor_count: entry.family().actor_count(),
            body_count: live_body_handles.len(),
            collider_count: live_collider_handles.len(),
            single_body_type: single_body
                .map(|(_, body_type)| fx_actor_body_type_from_rapier(body_type)),
            single_body_handle: single_body
                .map(|(handle, _)| rapier_handle_readback(handle.into_raw_parts())),
            single_collider_handle: single_collider
                .map(|handle| rapier_handle_readback(handle.into_raw_parts())),
            occupied_node_count,
            occupied_voxel_count,
        })
    }

    pub fn connect_static_anchor(
        &mut self,
        family_id: FxFamilyId,
        desc: StaticAnchorConnectionDesc,
    ) -> Result<ExternalBondId, FxRapierError> {
        self.sync_family_actors(family_id)?;
        let actor = self
            .families
            .get(&family_id)
            .ok_or(FxRapierError::UnknownFamily(family_id))?
            .family()
            .node_owner(desc.core.node)
            .ok_or(ConnectionError::UnknownNode(desc.core.node))?;
        if desc.body_policy != StaticAnchorBodyPolicy::Preserve {
            self.actor_handles_result(family_id, actor)?;
        }
        let id = self
            .families
            .get_mut(&family_id)
            .ok_or(FxRapierError::UnknownFamily(family_id))?
            .family_mut()
            .connect_static_anchor(desc.core)?;
        self.invalidate_prestress_baseline(family_id);
        if desc.body_policy != StaticAnchorBodyPolicy::Preserve {
            self.static_anchor_policies
                .insert((family_id, id), desc.body_policy);
        }
        self.reconcile_static_anchor_body_policies(family_id)?;
        Ok(id)
    }

    pub fn connect_dynamic_structural_bond(
        &mut self,
        family_id: FxFamilyId,
        desc: DynamicStructuralConnectionDesc,
    ) -> Result<ConnectionId, FxRapierError> {
        if desc.policy == DynamicConnectionPolicy::CustomHardConstraint {
            return Err(FxRapierError::UnsupportedConnectionPolicy(desc.policy));
        }
        self.sync_family_actors(family_id)?;
        let before_joints = self.impulse_joints.len();
        let id = self
            .families
            .get_mut(&family_id)
            .ok_or(FxRapierError::UnknownFamily(family_id))?
            .family_mut()
            .connect_dynamic_structural_bond_graph_only(desc.core)?;
        self.invalidate_prestress_baseline(family_id);
        debug_assert_eq!(self.impulse_joints.len(), before_joints);
        Ok(id)
    }

    pub fn merge_actors(
        &mut self,
        family_id: FxFamilyId,
        actor_a: FxActorId,
        actor_b: FxActorId,
    ) -> Result<MergeActorsResult, FxRapierError> {
        self.sync_family_actors(family_id)?;
        let snapshots = self.snapshot_family_bodies(family_id);
        let snapshot_a = snapshots
            .get(&actor_a)
            .copied()
            .ok_or(FxRapierError::UnknownActor {
                family: family_id,
                actor: actor_a,
            })?;
        let snapshot_b = snapshots
            .get(&actor_b)
            .copied()
            .ok_or(FxRapierError::UnknownActor {
                family: family_id,
                actor: actor_b,
            })?;
        let handles_a = self.actor_handles_result(family_id, actor_a)?;
        let handles_b = self.actor_handles_result(family_id, actor_b)?;
        let mass_a = self
            .bodies
            .get(handles_a.body)
            .ok_or(FxRapierError::UnknownActor {
                family: family_id,
                actor: actor_a,
            })?
            .mass();
        let mass_b = self
            .bodies
            .get(handles_b.body)
            .ok_or(FxRapierError::UnknownActor {
                family: family_id,
                actor: actor_b,
            })?
            .mass();
        let result = self
            .families
            .get_mut(&family_id)
            .ok_or(FxRapierError::UnknownFamily(family_id))?
            .family_mut()
            .merge_actors(actor_a, actor_b)?;
        self.invalidate_prestress_baseline(family_id);
        let merged_local_origin = self
            .families
            .get(&family_id)
            .and_then(|entry| entry.family().actor(result.kept_actor))
            .ok_or(FxRapierError::UnknownActor {
                family: family_id,
                actor: result.kept_actor,
            })?
            .local_com;
        let kept_snapshot = if result.kept_actor == actor_a {
            snapshot_a
        } else {
            snapshot_b
        };
        let merged_snapshot = merged_body_snapshot(
            kept_snapshot,
            snapshot_a,
            mass_a,
            snapshot_b,
            mass_b,
            merged_local_origin,
        );
        self.rebuild_actor_collider_preserving_body(
            family_id,
            result.kept_actor,
            Some(merged_snapshot),
            false,
        )?;
        self.set_actor_total_mass(family_id, result.kept_actor, mass_a + mass_b)?;
        self.set_actor_world_center_of_mass(
            family_id,
            result.kept_actor,
            merged_snapshot.world_center_of_mass,
        )?;
        self.remove_actor_handles(family_id, result.removed_actor);
        self.reconcile_static_anchor_body_policies(family_id)?;
        Ok(result)
    }

    pub fn step(&mut self) -> Result<FxStepReport, FxRapierError> {
        Ok(self.step_with_diagnostics()?.into_report())
    }

    pub fn pre_step_prepare(&mut self, dt: f32) -> Result<(), FxRapierError> {
        let family_ids = self.families.keys().copied().collect::<Vec<_>>();
        for family_id in family_ids {
            self.sync_family_actors(family_id)?;
        }

        self.hooks
            .registry()
            .write()
            .expect("contact material registry poisoned")
            .dt = dt;
        self.hooks.begin_step(self.tick);
        self.hooks.clear_pre_solver_contact_cache();
        Ok(())
    }

    pub fn post_step_fracture(&mut self) -> Result<FxStepWithDiagnostics, FxRapierError> {
        let families = self
            .families
            .iter()
            .map(|(id, entry)| (*id, entry.family()))
            .collect::<Vec<_>>();
        let registry_lock = self.hooks.registry();
        let registry = registry_lock
            .read()
            .expect("contact material registry poisoned");
        let pre_solver_contact_cache = self.hooks.pre_solver_contact_cache_snapshot();
        let quick_impact_settings = registry.quick_impact_settings;
        let quick_impacts = collect_quick_impact_inputs(
            self.tick,
            self.integration_parameters.dt,
            &families,
            &pre_solver_contact_cache,
            quick_impact_settings.stress_force_scale,
        );
        let contact_readback = collect_contact_impulse_inputs(
            self.tick,
            self.integration_parameters.dt,
            &self.narrow_phase,
            &families,
            &registry,
            &pre_solver_contact_cache,
        );
        drop(registry);
        drop(registry_lock);
        let joint_feedback = collect_joint_feedback_stress(
            self.tick,
            self.integration_parameters.dt,
            &self.impulse_joints,
            &self.bodies,
            &self.body_actors,
            &families,
        );
        let contact_impulses = contact_readback.inputs;
        let contact_impulse_readback_miss_count = contact_readback.cache_misses.len();

        let mut report = FxStepReport {
            stress_inputs: contact_impulses
                .iter()
                .map(|input| input.stress.clone())
                .chain(quick_impacts.iter().map(|input| input.stress.clone()))
                .chain(
                    joint_feedback
                        .iter()
                        .map(|feedback| feedback.stress.clone()),
                )
                .collect(),
            quick_impacts,
            contact_impulses,
            joint_feedback,
            ..FxStepReport::default()
        };
        let mut diagnostics = FxStepDiagnostics::default();
        diagnostics.contact_impulse_readback_miss_count = contact_impulse_readback_miss_count;

        self.consume_fracture_fields(&mut report)?;
        self.apply_step_stress_inputs(&mut report, &mut diagnostics)?;

        diagnostics.budget = Some(self.performance_budget_report());
        self.tick += 1;
        Ok(FxStepWithDiagnostics {
            report,
            diagnostics,
        })
    }

    pub fn step_with_diagnostics(&mut self) -> Result<FxStepWithDiagnostics, FxRapierError> {
        self.pre_step_prepare(self.integration_parameters.dt)?;
        self.pipeline.step(
            self.gravity,
            &self.integration_parameters,
            &mut self.islands,
            &mut self.broad_phase,
            &mut self.narrow_phase,
            &mut self.bodies,
            &mut self.colliders,
            &mut self.impulse_joints,
            &mut self.multibody_joints,
            &mut self.soft_bodies,
            &mut self.ccd_solver,
            &self.hooks,
            &(),
        );
        self.post_step_fracture()
    }

    fn apply_step_stress_inputs(
        &mut self,
        report: &mut FxStepReport,
        diagnostics: &mut FxStepDiagnostics,
    ) -> Result<(), FxRapierError> {
        let family_ids = self.families.keys().copied().collect::<Vec<_>>();
        let global_cap = self.stress_solver.settings.max_fractures_per_frame;
        let mut uncapped_settings = self.stress_solver.settings;
        uncapped_settings.max_fractures_per_frame = u16::MAX;
        let uncapped_solver = StressSolver2D::new(uncapped_settings);
        let mut input_buckets = Self::bucket_step_stress_inputs(&family_ids, &report.stress_inputs);
        let input_family_count = input_buckets.known_non_empty_family_count;

        let mut stress_results = {
            let mut stress_jobs = Vec::new();
            let mut skipped_results = Vec::new();
            let gravity_vec = Vec2::new(self.gravity.x, self.gravity.y);
            for family_id in &family_ids {
                let stress_inputs = input_buckets
                    .inputs_by_family
                    .remove(family_id)
                    .unwrap_or_default();
                let Some(entry) = self.families.get(family_id) else {
                    return Err(FxRapierError::UnknownFamily(*family_id));
                };
                if !self.should_solve_family_stress(*family_id, entry.family(), &stress_inputs) {
                    continue;
                }
                if stress_inputs.is_empty() {
                    if let Some(baseline) = self.prestress_baselines.get(family_id) {
                        let has_external = entry
                            .family()
                            .external_bonds()
                            .any(|(_, b)| !b.runtime.is_broken());
                        let all_fixed = entry.physics.values().all(|p| {
                            self.bodies.get(p.handles.body).is_some_and(|b| b.is_fixed())
                        });
                        let none_fixed = entry.physics.values().all(|p| {
                            self.bodies.get(p.handles.body).is_some_and(|b| !b.is_fixed())
                        });
                        let steady_state_zero =
                            (!has_external && none_fixed) || (has_external && all_fixed);
                        if steady_state_zero && baseline.gravity == gravity_vec {
                            let mut profile = StressProfile::default();
                            profile.actor_count_visited = entry.family().actor_count();
                            profile.frame_cap = global_cap;
                            profile.fracture_energy_budget =
                                self.stress_solver.settings.fracture_energy_budget;
                            profile.section_aggregation_max_bonds =
                                self.stress_solver.settings.section_aggregation_max_bonds;
                            skipped_results.push(FamilyStressSolveResult {
                                family_id: *family_id,
                                profile,
                                commands: Vec::new(),
                                command_groups: Vec::new(),
                            });
                            continue;
                        }
                    }
                }
                let mut stress_context = self.stress_context_for_family(*family_id, entry);
                let baseline = match self.prestress_baselines.get(family_id) {
                    Some(baseline) => baseline.clone(),
                    None => {
                        let baseline =
                            uncapped_solver.capture_load_baseline(entry.family(), &stress_context);
                        self.prestress_baselines
                            .insert(*family_id, baseline.clone());
                        baseline
                    }
                };
                stress_context.load_baseline = Some(baseline);
                stress_jobs.push(FamilyStressSolveJob {
                    family_id: *family_id,
                    family: entry.family(),
                    context: stress_context,
                    inputs: stress_inputs,
                });
            }

            #[cfg(feature = "parallel")]
            let mut stress_results = stress_jobs
                .into_par_iter()
                .map(|job| job.solve(&uncapped_solver, global_cap))
                .collect::<Vec<_>>();
            #[cfg(not(feature = "parallel"))]
            let mut stress_results = stress_jobs
                .into_iter()
                .map(|job| job.solve(&uncapped_solver, global_cap))
                .collect::<Vec<_>>();
            stress_results.extend(skipped_results);
            stress_results
        };
        stress_results.sort_by_key(|result| result.family_id);

        let mut family_profiles = BTreeMap::new();
        let mut selected_by_family: BTreeMap<FxFamilyId, Vec<FractureCommand>> = BTreeMap::new();
        let generated_commands_before_cap;
        let generated_commands_after_cap;
        if stress_command_group_cap_enabled(self.stress_solver.settings) {
            let mut candidate_groups = Vec::new();
            for result in stress_results {
                family_profiles.insert(result.family_id, result.profile);
                candidate_groups.extend(result.command_groups);
            }
            sort_stress_fracture_command_groups(&mut candidate_groups);
            generated_commands_before_cap = candidate_groups
                .iter()
                .map(StressFractureCommandGroup::command_count)
                .sum();
            let mut selected_command_count = 0usize;
            for group in candidate_groups {
                let group_command_count = group.command_count();
                if group_command_count == 0 {
                    continue;
                }
                if selected_command_count + group_command_count > global_cap as usize {
                    continue;
                }
                selected_command_count += group_command_count;
                for command in group.commands {
                    selected_by_family
                        .entry(command.order_key.family_id)
                        .or_default()
                        .push(command);
                }
            }
            generated_commands_after_cap = selected_command_count;
        } else {
            let mut candidate_commands = Vec::new();
            for result in stress_results {
                family_profiles.insert(result.family_id, result.profile);
                candidate_commands.extend(result.commands);
            }
            sort_fracture_commands(&mut candidate_commands);
            generated_commands_before_cap = candidate_commands.len();
            candidate_commands.truncate(global_cap as usize);
            generated_commands_after_cap = candidate_commands.len();
            for command in candidate_commands {
                selected_by_family
                    .entry(command.order_key.family_id)
                    .or_default()
                    .push(command);
            }
        }
        let capped_stress_counts = selected_by_family
            .iter()
            .map(|(family_id, commands)| (*family_id, commands.len()))
            .collect::<BTreeMap<_, _>>();
        for command in std::mem::take(&mut self.pending_field_fracture_commands) {
            selected_by_family
                .entry(command.order_key.family_id)
                .or_default()
                .push(command);
        }
        for (family_id, count) in capped_stress_counts {
            if let Some(profile) = family_profiles.get_mut(&family_id) {
                profile.generated_commands_after_cap = count;
            }
        }

        diagnostics.global_stress_cap.input_count = report.stress_inputs.len();
        diagnostics.global_stress_cap.family_count = input_family_count;
        diagnostics.global_stress_cap.generated_commands_before_cap = generated_commands_before_cap;
        diagnostics.global_stress_cap.generated_commands_after_cap = generated_commands_after_cap;
        diagnostics.global_stress_cap.frame_cap = global_cap;
        diagnostics.stress_profiles.extend(
            family_ids
                .iter()
                .filter_map(|id| family_profiles.remove(id)),
        );

        for family_id in family_ids {
            let parent_snapshots = self.snapshot_family_bodies(family_id);
            let (split_events, baseline_dirty) = {
                let Some(entry) = self.families.get_mut(&family_id) else {
                    return Err(FxRapierError::UnknownFamily(family_id));
                };
                let mut baseline_dirty = false;
                if let Some(commands) = selected_by_family.get(&family_id) {
                    let fracture_events = apply_fracture_commands(entry.family_mut(), commands);
                    baseline_dirty |= !fracture_events.is_empty();
                    report.fracture_events.extend(fracture_events);
                }
                let split_events = split_dirty_actors(entry.family_mut());
                baseline_dirty |= !split_events.is_empty();
                (split_events, baseline_dirty)
            };
            if baseline_dirty {
                self.invalidate_prestress_baseline(family_id);
            }
            if !split_events.is_empty() {
                let (sync_report, family_deltas) = self
                    .sync_split_family_actors_promoting_children(
                        family_id,
                        &parent_snapshots,
                        &split_events,
                    )?;
                report.impulse_joint_handle_replacements.extend(
                    sync_report
                        .impulse_joint_handle_replacements
                        .iter()
                        .copied(),
                );
                report.family_deltas.extend(family_deltas);
                diagnostics.physics_sync.absorb(sync_report);
            } else {
                self.reconcile_static_anchor_body_policies(family_id)?;
            }
            report.split_events.extend(split_events);
        }

        Ok(())
    }

    fn bucket_step_stress_inputs(
        family_ids: &[FxFamilyId],
        stress_inputs: &[StressInput],
    ) -> StressInputBuckets {
        let mut inputs_by_family = family_ids
            .iter()
            .map(|family_id| (*family_id, Vec::new()))
            .collect::<BTreeMap<_, _>>();

        for input in stress_inputs {
            if let Some(bucket) = inputs_by_family.get_mut(&input.order_key.family_id) {
                bucket.push(input.clone());
            }
        }

        for inputs in inputs_by_family.values_mut() {
            inputs.sort_by_key(|input| input.order_key);
        }

        let known_non_empty_family_count = inputs_by_family
            .values()
            .filter(|inputs| !inputs.is_empty())
            .count();

        StressInputBuckets {
            inputs_by_family,
            known_non_empty_family_count,
        }
    }

    fn should_solve_family_stress(
        &self,
        family_id: FxFamilyId,
        family: &FxFamily,
        stress_inputs: &[StressInput],
    ) -> bool {
        if !stress_inputs.is_empty() || self.prestress_baselines.contains_key(&family_id) {
            return true;
        }
        if family.external_bonds().next().is_some() {
            return true;
        }
        self.stress_solver.settings.enable_gravity
            && self.gravity.x.is_finite()
            && self.gravity.y.is_finite()
            && (self.gravity.x != 0.0 || self.gravity.y != 0.0)
    }

    fn collect_direct_damage_commands_for_family(
        &self,
        field: &FractureField2D,
        family_id: FxFamilyId,
        entry: &DestructibleFamily,
        damage_command_id: &mut u32,
        mut report: Option<&mut FxStepReport>,
        out_commands: &mut Vec<FractureCommand>,
    ) {
        let context = self.stress_context_for_family(family_id, entry);
        let mut node_world_pos = BTreeMap::new();
        for node_context in &context.nodes {
            node_world_pos.insert(node_context.node, node_context.position);
            let Some(actor) = entry.family().node_owner(node_context.node) else {
                continue;
            };
            let delta = node_context.position - field.center;
            let distance = delta.length();
            if distance > field.radius {
                continue;
            }
            if let Some(ref mut rep) = report {
                let weight = field_weight(distance, field.radius);
                rep.fracture_field_effects.push(FractureFieldEffect {
                    family: family_id,
                    actor,
                    node: node_context.node,
                    mode: field.mode,
                    weight,
                });
            }
        }
        let family = entry.family();
        let min_internal_tension = family
            .asset()
            .internal_bonds()
            .iter()
            .filter(|b| family.bond_state(b.id).is_some_and(|s| !s.is_broken()))
            .map(|b| b.tension_limit)
            .filter(|v| v.is_finite() && *v > 0.0)
            .fold(f32::INFINITY, f32::min);
        for bond in family.asset().internal_bonds() {
            let Some(state) = family.bond_state(bond.id) else {
                continue;
            };
            if state.is_broken() {
                continue;
            }
            let Some(actor) = family.node_owner(bond.node_a) else {
                continue;
            };
            let (Some(&pa), Some(&pb)) = (
                node_world_pos.get(&bond.node_a),
                node_world_pos.get(&bond.node_b),
            ) else {
                continue;
            };
            let centroid = (pa + pb) * 0.5;
            let dist = (centroid - field.center)
                .length()
                .min((pa - field.center).length())
                .min((pb - field.center).length());
            if dist > field.radius {
                continue;
            }
            let w = field_weight(dist, field.radius);
            let tier_scale = if min_internal_tension.is_finite() && bond.tension_limit > 0.0 {
                (min_internal_tension / bond.tension_limit).clamp(0.22, 1.0)
            } else {
                1.0
            };
            out_commands.push(FractureCommand {
                order_key: DeterministicOrderKey::new(
                    self.tick,
                    2,
                    family_id,
                    actor,
                    CommandId(*damage_command_id),
                ),
                actor,
                target: FractureTarget::Bond(bond.id),
                health_loss: (field.health_loss * w * tier_scale).max(0.0),
                effective_length_loss: (field.effective_length_loss * w * tier_scale).max(0.0),
                source: field.source,
            });
            *damage_command_id += 1;
        }
        for (_, bond) in family.external_bonds() {
            if bond.runtime.is_broken() {
                continue;
            }
            let Some(actor) = family.node_owner(bond.node) else {
                continue;
            };
            let Some(&p) = node_world_pos.get(&bond.node) else {
                continue;
            };
            let dist = (p - field.center).length();
            if dist > field.radius {
                continue;
            }
            let w = field_weight(dist, field.radius);
            out_commands.push(FractureCommand {
                order_key: DeterministicOrderKey::new(
                    self.tick,
                    2,
                    family_id,
                    actor,
                    CommandId(*damage_command_id),
                ),
                actor,
                target: FractureTarget::ExternalBond(bond.id),
                health_loss: (field.health_loss * w).max(0.0),
                effective_length_loss: (field.effective_length_loss * w).max(0.0),
                source: field.source,
            });
            *damage_command_id += 1;
        }
    }

    fn consume_fracture_fields(&mut self, report: &mut FxStepReport) -> Result<(), FxRapierError> {
        let fields = std::mem::take(&mut self.fracture_fields);
        if fields.is_empty() {
            return Ok(());
        }

        let mut stress_command_id = 0u32;
        let mut damage_command_id = 0u32;
        let mut pending_field_fracture_commands = Vec::new();
        for field in fields {
            let family_ids = match field.family {
                Some(family_id) => vec![family_id],
                None => self.family_ids(),
            };
            for family_id in family_ids {
                let Some(entry) = self.families.get(&family_id) else {
                    return Err(FxRapierError::UnknownFamily(family_id));
                };
                if matches!(field.mode, FractureFieldMode::DirectDamage) {
                    self.collect_direct_damage_commands_for_family(
                        &field,
                        family_id,
                        entry,
                        &mut damage_command_id,
                        Some(report),
                        &mut pending_field_fracture_commands,
                    );
                } else {
                    let context = self.stress_context_for_family(family_id, entry);
                    for node_context in &context.nodes {
                        let Some(actor) = entry.family().node_owner(node_context.node) else {
                            continue;
                        };
                        let delta = node_context.position - field.center;
                        let distance = delta.length();
                        if distance > field.radius {
                            continue;
                        }
                        let weight = field_weight(distance, field.radius);
                        report.fracture_field_effects.push(FractureFieldEffect {
                            family: family_id,
                            actor,
                            node: node_context.node,
                            mode: field.mode,
                            weight,
                        });
                        report.stress_inputs.push(StressInput {
                            order_key: DeterministicOrderKey::new(
                                self.tick,
                                30,
                                family_id,
                                actor,
                                CommandId(stress_command_id),
                            ),
                            actor,
                            node: node_context.node,
                            force: field.force * weight,
                            source: field.source,
                        });
                        stress_command_id += 1;
                    }
                }
            }
        }
        self.pending_field_fracture_commands
            .extend(pending_field_fracture_commands);
        Ok(())
    }

    fn stress_context_for_family(
        &self,
        family_id: FxFamilyId,
        entry: &DestructibleFamily,
    ) -> StressContext2D {
        let mut context = StressContext2D::from_family(entry.family());
        context.gravity = Vec2::new(self.gravity.x, self.gravity.y);
        context.fallback_order_keys = entry
            .family()
            .actors()
            .map(|(actor, _)| {
                (
                    *actor,
                    DeterministicOrderKey::new(self.tick, 30, family_id, *actor, CommandId(0)),
                )
            })
            .collect();

        for node_context in &mut context.nodes {
            let Some(actor) = entry.family().node_owner(node_context.node) else {
                continue;
            };
            let Some(actor_core) = entry.family().actor(actor) else {
                continue;
            };
            let Some(physics) = entry.physics.get(&actor) else {
                continue;
            };
            let Some(body) = self.bodies.get(physics.handles.body) else {
                continue;
            };
            if actor_core.mass > 0.0 && body.mass().is_finite() {
                node_context.mass *= body.mass() / actor_core.mass;
            }
            let local_delta = Vector::new(
                node_context.position.x - physics.body_local_origin_in_asset.x,
                node_context.position.y - physics.body_local_origin_in_asset.y,
            );
            let world_position =
                body.position().translation + body.position().rotation * local_delta;
            node_context.position = Vec2::new(world_position.x, world_position.y);
        }
        context.nodes.sort_by_key(|node| node.node);
        context
    }

    #[cfg(test)]
    pub(crate) fn step_with_stress_inputs_for_test(
        &mut self,
        stress_inputs: Vec<fracture_core::StressInput>,
    ) -> Result<FxStepWithDiagnostics, FxRapierError> {
        let mut report = FxStepReport {
            stress_inputs,
            ..FxStepReport::default()
        };
        let mut diagnostics = FxStepDiagnostics::default();
        self.consume_fracture_fields(&mut report)?;
        self.apply_step_stress_inputs(&mut report, &mut diagnostics)?;
        diagnostics.budget = Some(self.performance_budget_report());
        self.tick += 1;
        Ok(FxStepWithDiagnostics {
            report,
            diagnostics,
        })
    }

    pub fn apply_fracture_commands_promoting_children(
        &mut self,
        family_id: FxFamilyId,
        commands: &[FractureCommand],
    ) -> Result<(FxStepWithDiagnostics, Vec<FxFamilyDelta>), FxRapierError> {
        self.sync_family_actors(family_id)?;
        let parent_snapshots = self.snapshot_family_bodies(family_id);
        let (fracture_events, split_events) = {
            let Some(entry) = self.families.get_mut(&family_id) else {
                return Err(FxRapierError::UnknownFamily(family_id));
            };
            let fracture_events = apply_fracture_commands(entry.family_mut(), commands);
            let split_events = split_dirty_actors(entry.family_mut());
            (fracture_events, split_events)
        };
        if !fracture_events.is_empty() || !split_events.is_empty() {
            self.invalidate_prestress_baseline(family_id);
        }
        let mut report = FxStepReport {
            fracture_events: fracture_events.clone(),
            split_events: split_events.clone(),
            ..FxStepReport::default()
        };
        let mut diagnostics = FxStepDiagnostics::default();
        let deltas = if !split_events.is_empty() {
            let (sync_report, deltas) = self.sync_split_family_actors_promoting_children(
                family_id,
                &parent_snapshots,
                &split_events,
            )?;
            report.impulse_joint_handle_replacements.extend(
                sync_report
                    .impulse_joint_handle_replacements
                    .iter()
                    .copied(),
            );
            diagnostics.physics_sync.absorb(sync_report);
            deltas
        } else {
            self.reconcile_static_anchor_body_policies(family_id)?;
            if !fracture_events.is_empty() {
                vec![self.family_delta_for_state(
                    FxFamilyDeltaKind::Updated,
                    FxFamilyId(0),
                    family_id,
                )?]
            } else {
                Vec::new()
            }
        };
        diagnostics.budget = Some(self.performance_budget_report());
        Ok((
            FxStepWithDiagnostics {
                report,
                diagnostics,
            },
            deltas,
        ))
    }

    pub fn recenter_single_actor_local_origin(
        &mut self,
        family_id: FxFamilyId,
        new_local_origin_in_asset: Vec2,
    ) -> Result<Pose, FxRapierError> {
        if !new_local_origin_in_asset.x.is_finite() || !new_local_origin_in_asset.y.is_finite() {
            return Err(FxRapierError::InvalidVoxelUpdate);
        }
        self.sync_family_actors(family_id)?;
        let actor_id = {
            let entry = self
                .families
                .get(&family_id)
                .ok_or(FxRapierError::UnknownFamily(family_id))?;
            let mut ids = entry.physics.keys().copied();
            let first = ids.next().ok_or(FxRapierError::UnknownActor {
                family: family_id,
                actor: FxActorId(0),
            })?;
            if ids.next().is_some() {
                return Err(FxRapierError::InvalidVoxelUpdate);
            }
            first
        };
        let snapshots = self.snapshot_family_bodies(family_id);
        let mut updated = snapshots
            .get(&actor_id)
            .copied()
            .ok_or(FxRapierError::UnknownActor {
                family: family_id,
                actor: actor_id,
            })?;
        let delta_asset = new_local_origin_in_asset - updated.body_local_origin_in_asset;
        let delta_world = updated.position.rotation * Vector::new(delta_asset.x, delta_asset.y);
        updated.position = Pose::from_parts(
            updated.position.translation + delta_world,
            updated.position.rotation,
        );
        updated.body_local_origin_in_asset = new_local_origin_in_asset;
        let _ = self.rebuild_actor_collider_preserving_body(
            family_id,
            actor_id,
            Some(updated),
            false,
        )?;
        Ok(updated.position)
    }

    pub fn apply_fracture_commands_to_family(
        &mut self,
        family_id: FxFamilyId,
        commands: &[fracture_core::FractureCommand],
    ) -> Result<FxStepWithDiagnostics, FxRapierError> {
        self.sync_family_actors(family_id)?;
        let parent_snapshots = self.snapshot_family_bodies(family_id);
        let split_events = {
            let Some(entry) = self.families.get_mut(&family_id) else {
                return Err(FxRapierError::UnknownFamily(family_id));
            };
            let fracture_events = apply_fracture_commands(entry.family_mut(), commands);
            let split_events = split_dirty_actors(entry.family_mut());
            (fracture_events, split_events)
        };
        let (fracture_events, split_events) = split_events;
        if !fracture_events.is_empty() || !split_events.is_empty() {
            self.invalidate_prestress_baseline(family_id);
        }
        let mut report = FxStepReport {
            fracture_events,
            split_events: split_events.clone(),
            ..FxStepReport::default()
        };
        let mut diagnostics = FxStepDiagnostics::default();
        if !split_events.is_empty() {
            let sync_report =
                self.sync_split_family_actors(family_id, &parent_snapshots, &split_events)?;
            report.impulse_joint_handle_replacements.extend(
                sync_report
                    .impulse_joint_handle_replacements
                    .iter()
                    .copied(),
            );
            diagnostics.physics_sync.absorb(sync_report);
        } else {
            self.reconcile_static_anchor_body_policies(family_id)?;
        }
        diagnostics.budget = Some(self.performance_budget_report());
        Ok(FxStepWithDiagnostics {
            report,
            diagnostics,
        })
    }

    pub fn apply_replay_tick(
        &mut self,
        tick: u64,
        commands: &[FxRapierReplayCommand],
    ) -> Result<FxRapierReplayTickReport, FxRapierError> {
        if self.snapshot_mode != SnapshotMode::Deterministic {
            return Err(FxRapierError::ReplayRequiresDeterministicMode);
        }
        ensure_snapshot_mode_available(self.snapshot_mode)?;
        ensure_deterministic_lod_disabled(self.snapshot_mode, self.lod_settings)?;
        crate::replay::validate_replay_commands(commands)?;
        for family_id in self.family_ids() {
            self.sync_family_actors(family_id)?;
        }

        let mut selected = commands
            .iter()
            .filter(|entry| entry.tick == tick)
            .cloned()
            .collect::<Vec<_>>();
        sort_replay_commands(&mut selected);
        let mut commands_by_family =
            BTreeMap::<FxFamilyId, Vec<fracture_core::FractureCommand>>::new();
        for entry in selected {
            if !self.families.contains_key(&entry.family) {
                return Err(FxRapierError::UnknownReplayFamily(entry.family));
            }
            commands_by_family
                .entry(entry.family)
                .or_default()
                .push(entry.command);
        }

        let mut report = FxRapierReplayTickReport::default();
        for family_id in self.family_ids() {
            let Some(commands) = commands_by_family.get(&family_id) else {
                continue;
            };
            let parent_snapshots = self.snapshot_family_bodies(family_id);
            let (split_events, baseline_dirty) = {
                let Some(entry) = self.families.get_mut(&family_id) else {
                    return Err(FxRapierError::UnknownFamily(family_id));
                };
                let fracture_events = apply_fracture_commands(entry.family_mut(), commands);
                let mut baseline_dirty = !fracture_events.is_empty();
                report.fracture_events.extend(fracture_events);
                let split_events = split_dirty_actors(entry.family_mut());
                baseline_dirty |= !split_events.is_empty();
                (split_events, baseline_dirty)
            };
            if baseline_dirty {
                self.invalidate_prestress_baseline(family_id);
            }
            if !split_events.is_empty() {
                let sync_report =
                    self.sync_split_family_actors(family_id, &parent_snapshots, &split_events)?;
                report
                    .impulse_joint_handle_replacements
                    .extend(sync_report.impulse_joint_handle_replacements);
            } else {
                self.reconcile_static_anchor_body_policies(family_id)?;
            }
            report.split_events.extend(split_events);
        }
        Ok(report)
    }

    #[cfg(test)]
    pub(crate) fn fracture_and_sync_for_test(
        &mut self,
        family_id: FxFamilyId,
        commands: &[fracture_core::FractureCommand],
    ) -> Result<Vec<SplitEvent>, FxRapierError> {
        self.sync_family_actors(family_id)?;
        let parent_snapshots = self.snapshot_family_bodies(family_id);
        let (split_events, baseline_dirty) = {
            let Some(entry) = self.families.get_mut(&family_id) else {
                return Err(FxRapierError::UnknownFamily(family_id));
            };
            let fracture_events = apply_fracture_commands(entry.family_mut(), commands);
            let split_events = split_dirty_actors(entry.family_mut());
            let baseline_dirty = !fracture_events.is_empty() || !split_events.is_empty();
            (split_events, baseline_dirty)
        };
        if baseline_dirty {
            self.invalidate_prestress_baseline(family_id);
        }
        if !split_events.is_empty() {
            let _sync_report =
                self.sync_split_family_actors(family_id, &parent_snapshots, &split_events)?;
        } else {
            self.reconcile_static_anchor_body_policies(family_id)?;
        }
        Ok(split_events)
    }

    #[cfg(test)]
    pub(crate) fn fracture_and_sync_report_for_test(
        &mut self,
        family_id: FxFamilyId,
        commands: &[fracture_core::FractureCommand],
    ) -> Result<(Vec<SplitEvent>, FxPhysicsSyncReport), FxRapierError> {
        self.sync_family_actors(family_id)?;
        let parent_snapshots = self.snapshot_family_bodies(family_id);
        let (split_events, baseline_dirty) = {
            let Some(entry) = self.families.get_mut(&family_id) else {
                return Err(FxRapierError::UnknownFamily(family_id));
            };
            let fracture_events = apply_fracture_commands(entry.family_mut(), commands);
            let split_events = split_dirty_actors(entry.family_mut());
            let baseline_dirty = !fracture_events.is_empty() || !split_events.is_empty();
            (split_events, baseline_dirty)
        };
        if baseline_dirty {
            self.invalidate_prestress_baseline(family_id);
        }
        let sync_report = if !split_events.is_empty() {
            self.sync_split_family_actors(family_id, &parent_snapshots, &split_events)?
        } else {
            self.reconcile_static_anchor_body_policies(family_id)?;
            FxPhysicsSyncReport::default()
        };
        Ok((split_events, sync_report))
    }

    #[cfg(test)]
    pub(crate) fn fracture_and_sync_without_parent_snapshot_for_test(
        &mut self,
        family_id: FxFamilyId,
        commands: &[fracture_core::FractureCommand],
        missing_parent: FxActorId,
    ) -> Result<Vec<SplitEvent>, FxRapierError> {
        self.sync_family_actors(family_id)?;
        let mut parent_snapshots = self.snapshot_family_bodies(family_id);
        parent_snapshots.remove(&missing_parent);
        let (split_events, baseline_dirty) = {
            let Some(entry) = self.families.get_mut(&family_id) else {
                return Err(FxRapierError::UnknownFamily(family_id));
            };
            let fracture_events = apply_fracture_commands(entry.family_mut(), commands);
            let split_events = split_dirty_actors(entry.family_mut());
            let baseline_dirty = !fracture_events.is_empty() || !split_events.is_empty();
            (split_events, baseline_dirty)
        };
        if baseline_dirty {
            self.invalidate_prestress_baseline(family_id);
        }
        if !split_events.is_empty() {
            let _sync_report =
                self.sync_split_family_actors(family_id, &parent_snapshots, &split_events)?;
        } else {
            self.reconcile_static_anchor_body_policies(family_id)?;
        }
        Ok(split_events)
    }

    #[cfg(test)]
    pub(crate) fn family_ids_for_test(&self) -> Vec<FxFamilyId> {
        self.families.keys().copied().collect()
    }

    #[cfg(test)]
    pub(crate) fn fracture_all_and_sync_for_test(
        &mut self,
        commands_by_family: &[(FxFamilyId, Vec<fracture_core::FractureCommand>)],
    ) -> Result<Vec<SplitEvent>, FxRapierError> {
        for family_id in self.family_ids_for_test() {
            self.sync_family_actors(family_id)?;
        }

        let commands_by_family = commands_by_family
            .iter()
            .map(|(family, commands)| (*family, commands.as_slice()))
            .collect::<BTreeMap<_, _>>();
        let mut out = Vec::new();
        for family_id in self.family_ids_for_test() {
            let Some(commands) = commands_by_family.get(&family_id) else {
                continue;
            };
            let parent_snapshots = self.snapshot_family_bodies(family_id);
            let (split_events, baseline_dirty) = {
                let Some(entry) = self.families.get_mut(&family_id) else {
                    return Err(FxRapierError::UnknownFamily(family_id));
                };
                let fracture_events = apply_fracture_commands(entry.family_mut(), commands);
                let split_events = split_dirty_actors(entry.family_mut());
                let baseline_dirty = !fracture_events.is_empty() || !split_events.is_empty();
                (split_events, baseline_dirty)
            };
            if baseline_dirty {
                self.invalidate_prestress_baseline(family_id);
            }
            if !split_events.is_empty() {
                let _sync_report =
                    self.sync_split_family_actors(family_id, &parent_snapshots, &split_events)?;
            } else {
                self.reconcile_static_anchor_body_policies(family_id)?;
            }
            out.extend(split_events);
        }
        Ok(out)
    }

    fn family_ids(&self) -> Vec<FxFamilyId> {
        self.families.keys().copied().collect()
    }

    fn invalidate_prestress_baseline(&mut self, family_id: FxFamilyId) {
        self.prestress_baselines.remove(&family_id);
    }

    #[cfg(test)]
    pub(crate) fn prestress_baseline_count_for_test(&self) -> usize {
        self.prestress_baselines.len()
    }

    #[cfg(test)]
    pub(crate) fn prestress_baseline_signature_for_test(
        &self,
        family_id: FxFamilyId,
    ) -> Option<u64> {
        self.prestress_baselines
            .get(&family_id)
            .map(|baseline| baseline.topology_signature)
    }

    #[cfg(test)]
    pub(crate) fn prestress_baseline_load_count_for_test(
        &self,
        family_id: FxFamilyId,
    ) -> Option<usize> {
        self.prestress_baselines
            .get(&family_id)
            .map(|baseline| baseline.loads.len())
    }

    fn capture_snapshot(&self) -> Result<FxRapierWorldSnapshot, FxRapierError> {
        let registry = self
            .hooks
            .registry()
            .read()
            .expect("contact material registry poisoned")
            .clone();
        self.validate_checkpoint_state(&registry, VoxelMetadataValidation::Exact)?;
        let mut families = Vec::new();
        let mut actor_physics = Vec::new();
        for (family_id, entry) in &self.families {
            for (actor_id, state) in &entry.physics {
                if entry.family().actor(*actor_id).is_none() {
                    return Err(FxRapierSnapshotError::StateMismatch(
                        "actor physics unknown actor",
                    )
                    .into());
                }
                if self.bodies.get(state.handles.body).is_none() {
                    return Err(FxRapierSnapshotError::StateMismatch(
                        "actor references missing body",
                    )
                    .into());
                }
                if self.colliders.get(state.handles.collider).is_none() {
                    return Err(FxRapierSnapshotError::StateMismatch(
                        "actor references missing collider",
                    )
                    .into());
                }
                let body_key = rigid_body_key(state.handles.body);
                let collider_key = collider_key(state.handles.collider);
                let actor_ref = DestructibleActorRef {
                    family: *family_id,
                    actor: *actor_id,
                };
                if self.body_actors.get(&body_key) != Some(&actor_ref)
                    || registry.collider_actors.get(&collider_key) != Some(&actor_ref)
                    || !registry.collider_voxels.contains_key(&collider_key)
                {
                    return Err(
                        FxRapierSnapshotError::StateMismatch("actor registry mismatch").into(),
                    );
                }
                actor_physics.push(ActorPhysicsSnapshot {
                    family: *family_id,
                    actor: *actor_id,
                    body_handle: state.handles.body.into_raw_parts(),
                    collider_handle: state.handles.collider.into_raw_parts(),
                    body_local_origin_in_asset: [
                        state.body_local_origin_in_asset.x,
                        state.body_local_origin_in_asset.y,
                    ],
                });
            }
            families.push(FxRapierFamilySnapshot {
                family: *family_id,
                asset: fracture_voxel::AuthoredVoxelAssetSnapshot {
                    bytes: entry
                        .asset()
                        .to_snapshot_bytes()
                        .map_err(FxRapierSnapshotError::Voxel)?,
                },
                core_family: encode_family_snapshot(entry.family(), self.snapshot_mode)
                    .map_err(FxRapierSnapshotError::Core)?,
            });
        }
        families.sort_by_key(|entry| entry.family);
        actor_physics.sort_by_key(|item| (item.family, item.actor));
        let rapier_owned_state = encode_rapier_owned_state(
            &self.bodies,
            &self.colliders,
            &self.impulse_joints,
            &self.multibody_joints,
            &self.soft_bodies,
            &self.islands,
            &self.broad_phase,
            &self.narrow_phase,
            &self.ccd_solver,
        )
        .map_err(FxRapierSnapshotError::from)?;

        Ok(FxRapierWorldSnapshot {
            mode: self.snapshot_mode,
            tick: self.tick,
            gravity: [self.gravity.x, self.gravity.y],
            integration: integration_to_snapshot(&self.integration_parameters),
            stress: stress_to_snapshot(self.stress_solver.settings),
            quick_impact_settings: registry.quick_impact_settings,
            queued_fracture_fields: self.fracture_fields.clone(),
            rapier_owned_state,
            contact_materials: registry
                .material_properties
                .iter()
                .map(|(k, v)| (*k, *v))
                .collect(),
            material_impact_hardness: registry
                .material_hardness
                .iter()
                .map(|(k, v)| (*k, *v))
                .collect(),
            families,
            actor_physics,
            body_actors: self
                .body_actors
                .iter()
                .map(|(body_handle, actor)| BodyActorSnapshot {
                    body_handle: *body_handle,
                    actor: *actor,
                })
                .collect(),
            collider_actors: registry
                .collider_actors
                .iter()
                .map(|(collider_handle, actor)| ColliderActorSnapshot {
                    collider_handle: *collider_handle,
                    actor: *actor,
                })
                .collect(),
            collider_voxels: registry
                .collider_voxels
                .iter()
                .map(|(collider_handle, voxels)| ColliderVoxelSnapshot {
                    collider_handle: *collider_handle,
                    voxels: voxels
                        .iter()
                        .copied()
                        .map(VoxelContactSnapshot::from)
                        .collect(),
                })
                .collect(),
            static_anchor_policies: self
                .static_anchor_policies
                .iter()
                .map(|((family, bond), policy)| StaticAnchorPolicySnapshot {
                    family: *family,
                    bond: *bond,
                    policy: *policy,
                })
                .collect(),
            applied_static_anchor_policies: self
                .applied_static_anchor_policies
                .iter()
                .map(
                    |((family, actor), policy)| AppliedStaticAnchorPolicySnapshot {
                        family: *family,
                        actor: *actor,
                        policy: *policy,
                    },
                )
                .collect(),
            static_anchor_body_baselines: self
                .static_anchor_body_baselines
                .iter()
                .map(|((family, actor), body_type)| BodyBaselineSnapshot {
                    family: *family,
                    actor: *actor,
                    body_type: BodyTypeSnapshot::from_body_type(*body_type),
                })
                .collect(),
            prestress_baselines: self
                .prestress_baselines
                .iter()
                .map(|(family, baseline)| prestress_baseline_to_snapshot(*family, baseline))
                .collect(),
        })
    }

    fn from_snapshot(snapshot: FxRapierWorldSnapshot) -> Result<Self, FxRapierError> {
        validate_snapshot_metadata(&snapshot)?;
        let prestress_baselines = snapshot.prestress_baselines;
        let queued_fracture_fields = snapshot.queued_fracture_fields;
        let mut world = Self::new();
        world.snapshot_mode = snapshot.mode;
        world.tick = snapshot.tick;
        world.gravity = Vector::new(snapshot.gravity[0], snapshot.gravity[1]);
        apply_integration_snapshot(&mut world.integration_parameters, snapshot.integration);
        world.stress_solver = StressSolver2D::new(stress_from_snapshot(snapshot.stress));
        world.set_quick_impact_settings(snapshot.quick_impact_settings);
        world.lod_settings = if snapshot.mode == SnapshotMode::Deterministic {
            ColliderLodSettings::disabled()
        } else {
            ColliderLodSettings::default()
        };
        let rapier = decode_rapier_owned_state(&snapshot.rapier_owned_state)?;
        world.bodies = rapier.bodies;
        world.colliders = rapier.colliders;
        world.impulse_joints = rapier.impulse_joints;
        world.multibody_joints = rapier.multibody_joints;
        world.soft_bodies = rapier.soft_bodies;
        world.islands = rapier.islands;
        world.broad_phase = rapier.broad_phase;
        world.narrow_phase = rapier.narrow_phase;
        world.ccd_solver = rapier.ccd_solver;
        for (material, properties) in snapshot.contact_materials {
            world.set_contact_material_properties(material, properties);
        }
        for (material, hardness) in snapshot.material_impact_hardness {
            world.set_material_impact_hardness(material, hardness);
        }

        let mut families = snapshot.families;
        families.sort_by_key(|entry| entry.family);
        for family_snapshot in families {
            let asset = AuthoredVoxelAsset::from_snapshot_bytes(&family_snapshot.asset.bytes)
                .map_err(FxRapierSnapshotError::Voxel)?;
            let family = restore_family_snapshot(&family_snapshot.core_family)
                .map_err(FxRapierSnapshotError::Core)?;
            if family_snapshot.family != family.id {
                return Err(
                    FxRapierSnapshotError::StateMismatch("family snapshot id mismatch").into(),
                );
            }
            if family.asset() != asset.core() {
                return Err(
                    FxRapierSnapshotError::StateMismatch("family asset/core mismatch").into(),
                );
            }
            world.families.insert(
                family_snapshot.family,
                DestructibleFamily {
                    runtime: VoxelRuntime::from_family(asset, family),
                    physics: BTreeMap::new(),
                },
            );
        }

        let expected_actors = world
            .families
            .iter()
            .flat_map(|(family_id, entry)| {
                entry
                    .family()
                    .actors()
                    .map(move |(actor_id, _)| (*family_id, *actor_id))
            })
            .collect::<BTreeSet<_>>();
        let mut actor_physics = snapshot.actor_physics;
        actor_physics.sort_by_key(|item| (item.family, item.actor));
        let actual_actors = actor_physics
            .iter()
            .map(|item| {
                let Some(entry) = world.families.get(&item.family) else {
                    return Err(FxRapierSnapshotError::StateMismatch(
                        "actor physics unknown family",
                    ));
                };
                if entry.family().actor(item.actor).is_none() {
                    return Err(FxRapierSnapshotError::StateMismatch(
                        "actor physics unknown actor",
                    ));
                }
                if world
                    .bodies
                    .get(RigidBodyHandle::from_raw_parts(
                        item.body_handle.0,
                        item.body_handle.1,
                    ))
                    .is_none()
                {
                    return Err(FxRapierSnapshotError::StateMismatch(
                        "actor references missing body",
                    ));
                }
                if world
                    .colliders
                    .get(ColliderHandle::from_raw_parts(
                        item.collider_handle.0,
                        item.collider_handle.1,
                    ))
                    .is_none()
                {
                    return Err(FxRapierSnapshotError::StateMismatch(
                        "actor references missing collider",
                    ));
                }
                Ok((item.family, item.actor))
            })
            .collect::<Result<BTreeSet<_>, _>>()?;
        if actual_actors != expected_actors {
            return Err(FxRapierSnapshotError::StateMismatch(
                "actor physics does not match restored family actors",
            )
            .into());
        }
        for item in actor_physics {
            world
                .families
                .get_mut(&item.family)
                .ok_or(FxRapierError::UnknownFamily(item.family))?
                .physics
                .insert(
                    item.actor,
                    ActorPhysicsState {
                        handles: ActorPhysicsHandles {
                            body: RigidBodyHandle::from_raw_parts(
                                item.body_handle.0,
                                item.body_handle.1,
                            ),
                            collider: ColliderHandle::from_raw_parts(
                                item.collider_handle.0,
                                item.collider_handle.1,
                            ),
                        },
                        body_local_origin_in_asset: Vec2::new(
                            item.body_local_origin_in_asset[0],
                            item.body_local_origin_in_asset[1],
                        ),
                    },
                );
        }
        world.body_actors = snapshot
            .body_actors
            .into_iter()
            .map(|entry| (entry.body_handle, entry.actor))
            .collect();
        let lod_settings = world.lod_settings;
        let actor_metadata = world
            .families
            .iter()
            .flat_map(|(family_id, entry)| {
                entry.family().actors().map(move |(actor_id, actor)| {
                    (
                        DestructibleActorRef {
                            family: *family_id,
                            actor: *actor_id,
                        },
                        actor_contact_metadata(actor, entry.family(), entry.asset(), lod_settings),
                    )
                })
            })
            .collect();
        {
            let registry = world.hooks.registry();
            let mut registry = registry
                .write()
                .expect("contact material registry poisoned");
            registry.collider_actors = snapshot
                .collider_actors
                .into_iter()
                .map(|entry| (entry.collider_handle, entry.actor))
                .collect();
            registry.collider_voxels = snapshot
                .collider_voxels
                .into_iter()
                .map(|entry| {
                    (
                        entry.collider_handle,
                        entry.voxels.into_iter().map(Into::into).collect(),
                    )
                })
                .collect();
            registry.actor_metadata = actor_metadata;
        }

        world.static_anchor_policies = snapshot
            .static_anchor_policies
            .into_iter()
            .map(|entry| ((entry.family, entry.bond), entry.policy))
            .collect();
        world.applied_static_anchor_policies = snapshot
            .applied_static_anchor_policies
            .into_iter()
            .map(|entry| ((entry.family, entry.actor), entry.policy))
            .collect();
        world.static_anchor_body_baselines = snapshot
            .static_anchor_body_baselines
            .into_iter()
            .map(|entry| ((entry.family, entry.actor), entry.body_type.to_body_type()))
            .collect();

        {
            let registry = world.hooks.registry();
            let registry = registry.read().expect("contact material registry poisoned");
            world.validate_checkpoint_state(&registry, VoxelMetadataValidation::Captured)?;
        }
        world.restore_prestress_baselines(prestress_baselines)?;
        world.fracture_fields = queued_fracture_fields;
        Ok(world)
    }

    fn validate_checkpoint_state(
        &self,
        registry: &crate::hooks::ContactMaterialRegistry,
        voxel_metadata: VoxelMetadataValidation,
    ) -> Result<(), FxRapierError> {
        let mut managed_body_keys = BTreeSet::new();
        let mut managed_collider_keys = BTreeSet::new();

        for (family_id, entry) in &self.families {
            let actor_ids = entry
                .family()
                .actors()
                .map(|(actor, _)| *actor)
                .collect::<BTreeSet<_>>();
            if entry.physics.keys().copied().collect::<BTreeSet<_>>() != actor_ids {
                return Err(FxRapierSnapshotError::StateMismatch(
                    "actor physics map does not match live family actors",
                )
                .into());
            }
            for (actor_id, state) in &entry.physics {
                if self.bodies.get(state.handles.body).is_none() {
                    return Err(FxRapierSnapshotError::StateMismatch(
                        "actor references missing body",
                    )
                    .into());
                }
                if self.colliders.get(state.handles.collider).is_none() {
                    return Err(FxRapierSnapshotError::StateMismatch(
                        "actor references missing collider",
                    )
                    .into());
                }
                let collider = self.colliders.get(state.handles.collider).ok_or(
                    FxRapierSnapshotError::StateMismatch("actor references missing collider"),
                )?;
                if collider.parent() != Some(state.handles.body) {
                    return Err(FxRapierSnapshotError::StateMismatch(
                        "actor collider parent mismatch",
                    )
                    .into());
                }
                if !managed_body_keys.insert(rigid_body_key(state.handles.body)) {
                    return Err(FxRapierSnapshotError::StateMismatch(
                        "duplicate managed body handle",
                    )
                    .into());
                }
                if !managed_collider_keys.insert(collider_key(state.handles.collider)) {
                    return Err(FxRapierSnapshotError::StateMismatch(
                        "duplicate managed collider handle",
                    )
                    .into());
                }
                let actor_ref = DestructibleActorRef {
                    family: *family_id,
                    actor: *actor_id,
                };
                if self.body_actors.get(&rigid_body_key(state.handles.body)) != Some(&actor_ref) {
                    return Err(FxRapierSnapshotError::StateMismatch(
                        "body actor registry mismatch",
                    )
                    .into());
                }
                if registry
                    .collider_actors
                    .get(&collider_key(state.handles.collider))
                    != Some(&actor_ref)
                {
                    return Err(FxRapierSnapshotError::StateMismatch(
                        "collider actor registry mismatch",
                    )
                    .into());
                }
                let actor =
                    entry
                        .family()
                        .actor(*actor_id)
                        .ok_or(FxRapierSnapshotError::StateMismatch(
                            "actor physics unknown actor",
                        ))?;
                let material_id =
                    actor_default_contact_material(actor, entry.asset()).unwrap_or_default();
                let properties = registry
                    .material_properties
                    .get(&material_id)
                    .copied()
                    .unwrap_or_default();
                let expected_voxels = actor_collider_build(
                    actor,
                    entry.family(),
                    entry.asset(),
                    state.body_local_origin_in_asset,
                    properties,
                    self.lod_settings,
                )
                .ok_or(FxRapierSnapshotError::StateMismatch(
                    "actor collider metadata missing",
                ))?
                .voxels;
                let Some(actual_voxels) = registry
                    .collider_voxels
                    .get(&collider_key(state.handles.collider))
                else {
                    return Err(FxRapierSnapshotError::StateMismatch(
                        "collider voxel metadata mismatch",
                    )
                    .into());
                };
                if !voxel_metadata.accepts(actual_voxels, &expected_voxels) {
                    return Err(FxRapierSnapshotError::StateMismatch(
                        "collider voxel metadata mismatch",
                    )
                    .into());
                }
            }
        }
        if self.body_actors.keys().copied().collect::<BTreeSet<_>>() != managed_body_keys {
            return Err(FxRapierSnapshotError::StateMismatch(
                "body actor registry is not bijective",
            )
            .into());
        }
        if registry
            .collider_actors
            .keys()
            .copied()
            .collect::<BTreeSet<_>>()
            != managed_collider_keys
        {
            return Err(FxRapierSnapshotError::StateMismatch(
                "collider actor registry is not bijective",
            )
            .into());
        }
        if registry
            .collider_voxels
            .keys()
            .copied()
            .collect::<BTreeSet<_>>()
            != managed_collider_keys
        {
            return Err(FxRapierSnapshotError::StateMismatch(
                "collider voxel registry is not bijective",
            )
            .into());
        }
        for (body, actor) in &self.body_actors {
            let handle = RigidBodyHandle::from_raw_parts(body.0, body.1);
            if self.bodies.get(handle).is_none() {
                return Err(FxRapierSnapshotError::StateMismatch("stale body actor handle").into());
            }
            self.require_actor_ref(*actor)?;
        }
        for (collider, actor) in &registry.collider_actors {
            let handle = ColliderHandle::from_raw_parts(collider.0, collider.1);
            if self.colliders.get(handle).is_none() {
                return Err(
                    FxRapierSnapshotError::StateMismatch("stale collider actor handle").into(),
                );
            }
            self.require_actor_ref(*actor)?;
        }
        for collider in registry.collider_voxels.keys() {
            let handle = ColliderHandle::from_raw_parts(collider.0, collider.1);
            if self.colliders.get(handle).is_none() {
                return Err(
                    FxRapierSnapshotError::StateMismatch("stale collider voxel handle").into(),
                );
            }
        }
        for ((family, bond), _) in &self.static_anchor_policies {
            let Some(entry) = self.families.get(family) else {
                return Err(
                    FxRapierSnapshotError::StateMismatch("static policy unknown family").into(),
                );
            };
            if entry.family().external_bond(*bond).is_none() {
                return Err(
                    FxRapierSnapshotError::StateMismatch("static policy unknown bond").into(),
                );
            }
        }
        for ((family, actor), _) in &self.applied_static_anchor_policies {
            self.require_actor_ref(DestructibleActorRef {
                family: *family,
                actor: *actor,
            })?;
        }
        for ((family, actor), _) in &self.static_anchor_body_baselines {
            self.require_actor_ref(DestructibleActorRef {
                family: *family,
                actor: *actor,
            })?;
        }
        let applied_policy_keys = self
            .applied_static_anchor_policies
            .keys()
            .copied()
            .collect::<BTreeSet<_>>();
        let baseline_keys = self
            .static_anchor_body_baselines
            .keys()
            .copied()
            .collect::<BTreeSet<_>>();
        if applied_policy_keys != baseline_keys {
            return Err(FxRapierSnapshotError::StateMismatch(
                "static anchor applied policy/baseline key mismatch",
            )
            .into());
        }
        for ((family, actor), policy) in &self.applied_static_anchor_policies {
            let handles = self.actor_handles_result(*family, *actor)?;
            let Some(body) = self.bodies.get(handles.body) else {
                return Err(FxRapierSnapshotError::StateMismatch(
                    "static anchor applied policy missing body",
                )
                .into());
            };
            if body.body_type() != rigid_body_type_for_anchor_policy(*policy) {
                return Err(FxRapierSnapshotError::StateMismatch(
                    "static anchor applied body type mismatch",
                )
                .into());
            }
        }
        Ok(())
    }

    fn require_actor_ref(&self, actor: DestructibleActorRef) -> Result<(), FxRapierError> {
        if self
            .families
            .get(&actor.family)
            .is_some_and(|entry| entry.family().actor(actor.actor).is_some())
        {
            Ok(())
        } else {
            Err(FxRapierSnapshotError::StateMismatch("actor reference is stale").into())
        }
    }

    fn sync_family_actors(&mut self, family_id: FxFamilyId) -> Result<(), FxRapierError> {
        let actor_ids = self
            .families
            .get(&family_id)
            .ok_or(FxRapierError::UnknownFamily(family_id))?
            .family()
            .actors()
            .map(|(id, _)| *id)
            .collect::<Vec<_>>();
        for actor_id in actor_ids {
            if self.actor_handles(family_id, actor_id).is_none() {
                self.rebuild_actor_handles(family_id, actor_id, None)?;
            }
        }

        let live = self
            .families
            .get(&family_id)
            .ok_or(FxRapierError::UnknownFamily(family_id))?
            .family()
            .actors()
            .map(|(id, _)| *id)
            .collect::<BTreeSet<_>>();
        let stale = self
            .families
            .get(&family_id)
            .ok_or(FxRapierError::UnknownFamily(family_id))?
            .physics
            .keys()
            .filter(|actor| !live.contains(actor))
            .copied()
            .collect::<Vec<_>>();
        for actor in stale {
            self.remove_actor_handles(family_id, actor);
        }
        self.reconcile_static_anchor_body_policies(family_id)?;
        Ok(())
    }

    fn snapshot_family_bodies(&self, family_id: FxFamilyId) -> BTreeMap<FxActorId, BodySnapshot> {
        let mut out = BTreeMap::new();
        let Some(entry) = self.families.get(&family_id) else {
            return out;
        };
        for (actor_id, state) in &entry.physics {
            let Some(body) = self.bodies.get(state.handles.body) else {
                continue;
            };
            let Some(_actor) = entry.family().actor(*actor_id) else {
                continue;
            };
            out.insert(
                *actor_id,
                BodySnapshot {
                    position: *body.position(),
                    world_center_of_mass: body.center_of_mass(),
                    linvel: body.linvel(),
                    angvel: body.angvel(),
                    ccd_enabled: body.is_ccd_enabled(),
                    soft_ccd_prediction: body.soft_ccd_prediction(),
                    was_sleeping: body.is_sleeping(),
                    body_local_origin_in_asset: state.body_local_origin_in_asset,
                },
            );
        }
        out
    }

    fn sync_split_family_actors(
        &mut self,
        family_id: FxFamilyId,
        parent_snapshots: &BTreeMap<FxActorId, BodySnapshot>,
        split_events: &[SplitEvent],
    ) -> Result<FxPhysicsSyncReport, FxRapierError> {
        // Rapier handle allocation order is not part of the deterministic contract; adapter
        // family/actor traversal and report append order are kept deterministic with BTree maps.
        let mut report = FxPhysicsSyncReport::default();
        let mut child_snapshots = BTreeMap::new();
        let mut touched_existing = BTreeSet::new();
        let mut touched_created = BTreeSet::new();
        let joint_remaps = self.collect_split_joint_endpoint_remaps(family_id, split_events);
        for event in split_events {
            let Some(parent_snapshot) = parent_snapshots.get(&event.parent_actor).copied() else {
                if let Some(child) = event.created_children.first().copied() {
                    return Err(FxRapierError::MissingSplitParentSnapshot {
                        family: family_id,
                        parent: event.parent_actor,
                        child,
                    });
                }
                continue;
            };
            touched_existing.insert(event.parent_actor);
            touched_existing.insert(event.kept_actor);
            for child in &event.created_children {
                child_snapshots.insert(*child, parent_snapshot);
                touched_created.insert(*child);
            }
        }
        let existing = self
            .families
            .get(&family_id)
            .ok_or(FxRapierError::UnknownFamily(family_id))?
            .physics
            .keys()
            .copied()
            .collect::<Vec<_>>();
        let live = self
            .families
            .get(&family_id)
            .ok_or(FxRapierError::UnknownFamily(family_id))?
            .family()
            .actors()
            .map(|(id, _)| *id)
            .collect::<BTreeSet<_>>();
        for actor in existing {
            if !live.contains(&actor) {
                if self.remove_actor_handles(family_id, actor) {
                    report.removed_actor_bodies += 1;
                }
            } else if touched_existing.contains(&actor) {
                if let Some(kind) = self.rebuild_actor_collider_preserving_body(
                    family_id,
                    actor,
                    parent_snapshots.get(&actor).copied(),
                    true,
                )? {
                    report.rebuilt_colliders += 1;
                    report.record_kind(kind);
                }
            }
        }
        report.untouched_actor_count = live
            .iter()
            .filter(|actor| !touched_existing.contains(actor) && !touched_created.contains(actor))
            .count();
        let actor_ids = live.into_iter().collect::<Vec<_>>();
        for actor_id in actor_ids {
            if self.actor_handles(family_id, actor_id).is_none() {
                let parent_snapshot = child_snapshots.get(&actor_id).copied();
                let inherited = child_snapshots
                    .contains_key(&actor_id)
                    .then_some(parent_snapshot)
                    .flatten();
                if let Some(kind) = self.rebuild_actor_handles(family_id, actor_id, inherited)? {
                    report.created_actor_bodies += 1;
                    report.record_kind(kind);
                }
            }
        }
        self.reconcile_static_anchor_body_policies(family_id)?;
        report.impulse_joint_handle_replacements =
            self.apply_split_joint_endpoint_remaps(family_id, &joint_remaps)?;
        Ok(report)
    }

    fn sync_split_family_actors_promoting_children(
        &mut self,
        family_id: FxFamilyId,
        parent_snapshots: &BTreeMap<FxActorId, BodySnapshot>,
        split_events: &[SplitEvent],
    ) -> Result<(FxPhysicsSyncReport, Vec<FxFamilyDelta>), FxRapierError> {
        let mut report = FxPhysicsSyncReport::default();
        let mut deltas = Vec::new();
        let joint_remaps = self.collect_split_joint_endpoint_remaps(family_id, split_events);
        let mut promoted_actor_families = BTreeMap::new();
        for event in split_events {
            let Some(parent_snapshot) = parent_snapshots.get(&event.parent_actor).copied() else {
                if let Some(child) = event.created_children.first().copied() {
                    return Err(FxRapierError::MissingSplitParentSnapshot {
                        family: family_id,
                        parent: event.parent_actor,
                        child,
                    });
                }
                continue;
            };
            for child in &event.created_children {
                let new_family_id = self.allocate_generated_family_id();
                let extracted = {
                    let entry = self
                        .families
                        .get_mut(&family_id)
                        .ok_or(FxRapierError::UnknownFamily(family_id))?;
                    entry
                        .runtime
                        .extract_actor_as_runtime(*child, new_family_id)?
                };
                for bond in &extracted.moved_external_bonds {
                    if let Some(policy) = self.static_anchor_policies.remove(&(family_id, *bond)) {
                        self.static_anchor_policies
                            .insert((new_family_id, *bond), policy);
                    }
                }
                self.applied_static_anchor_policies
                    .remove(&(family_id, extracted.moved_actor));
                self.static_anchor_body_baselines
                    .remove(&(family_id, extracted.moved_actor));
                self.families.insert(
                    new_family_id,
                    DestructibleFamily {
                        runtime: extracted.runtime,
                        physics: BTreeMap::new(),
                    },
                );
                promoted_actor_families.insert(extracted.moved_actor, new_family_id);
                self.invalidate_prestress_baseline(new_family_id);
                if let Some(kind) = self.rebuild_actor_handles(
                    new_family_id,
                    extracted.moved_actor,
                    Some(parent_snapshot),
                )? {
                    report.created_actor_bodies += 1;
                    report.record_kind(kind);
                }
                self.reconcile_static_anchor_body_policies(new_family_id)?;
                deltas.push(self.family_delta_for_state(
                    FxFamilyDeltaKind::Created,
                    family_id,
                    new_family_id,
                )?);
            }
        }

        let parent_report =
            self.sync_split_family_actors(family_id, parent_snapshots, split_events)?;
        report.absorb(parent_report);
        report.impulse_joint_handle_replacements.extend(
            self.apply_split_joint_endpoint_remaps_with_family_map(
                family_id,
                &joint_remaps,
                &promoted_actor_families,
            )?,
        );
        deltas.push(self.family_delta_for_state(
            FxFamilyDeltaKind::Updated,
            FxFamilyId(0),
            family_id,
        )?);
        Ok((report, deltas))
    }

    fn family_delta_for_state(
        &mut self,
        kind: FxFamilyDeltaKind,
        parent_family_id: FxFamilyId,
        family_id: FxFamilyId,
    ) -> Result<FxFamilyDelta, FxRapierError> {
        let state = self.read_family_state(family_id)?;
        Ok(FxFamilyDelta {
            delta_id: self.next_family_delta_id(),
            kind,
            family_id,
            parent_family_id,
            body_mode: state
                .single_body_type
                .map(fx_family_body_mode_from_actor_body_type)
                .unwrap_or(FxFamilyBodyMode::Dynamic),
            occupied_voxel_count: state.occupied_voxel_count,
            actor_count: state.actor_count,
        })
    }

    fn collect_split_joint_endpoint_remaps(
        &self,
        family_id: FxFamilyId,
        split_events: &[SplitEvent],
    ) -> Vec<SplitJointEndpointRemap> {
        let Some(entry) = self.families.get(&family_id) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for event in split_events {
            let Some(parent_state) = entry.physics.get(&event.parent_actor) else {
                continue;
            };
            let candidate_nodes = event
                .fragments
                .iter()
                .flat_map(|fragment| fragment.iter().copied())
                .collect::<Vec<_>>();
            let parent_body = parent_state.handles.body;
            for (_, _, handle, joint) in self.impulse_joints.attached_joints(parent_body) {
                let Some((endpoint, local_anchor)) = joint_endpoint_for_body(joint, parent_body)
                else {
                    continue;
                };
                let asset_anchor = parent_state.body_local_origin_in_asset
                    + Vec2::new(local_anchor.x, local_anchor.y);
                let Some(node) =
                    support_node_for_asset_point(entry.asset(), &candidate_nodes, asset_anchor)
                else {
                    continue;
                };
                let Some(new_actor) = entry.family().node_owner(node) else {
                    continue;
                };
                if new_actor == event.parent_actor {
                    continue;
                }
                out.push(SplitJointEndpointRemap {
                    joint: handle,
                    endpoint,
                    old_body: parent_body,
                    new_actor,
                    asset_anchor,
                });
            }
        }
        out
    }

    fn apply_split_joint_endpoint_remaps(
        &mut self,
        family_id: FxFamilyId,
        remaps: &[SplitJointEndpointRemap],
    ) -> Result<Vec<ImpulseJointHandleReplacement>, FxRapierError> {
        self.apply_split_joint_endpoint_remaps_with_family_map(family_id, remaps, &BTreeMap::new())
    }

    fn apply_split_joint_endpoint_remaps_with_family_map(
        &mut self,
        family_id: FxFamilyId,
        remaps: &[SplitJointEndpointRemap],
        actor_family_overrides: &BTreeMap<FxActorId, FxFamilyId>,
    ) -> Result<Vec<ImpulseJointHandleReplacement>, FxRapierError> {
        let mut replacements = Vec::new();
        for remap in remaps {
            if !self.impulse_joints.contains(remap.joint) {
                continue;
            }
            let target_family = actor_family_overrides
                .get(&remap.new_actor)
                .copied()
                .unwrap_or(family_id);
            let Some(new_handles) = self.actor_handles(target_family, remap.new_actor) else {
                continue;
            };
            let Some(new_state) = self
                .families
                .get(&target_family)
                .and_then(|entry| entry.physics.get(&remap.new_actor))
                .copied()
            else {
                continue;
            };
            let Some(mut joint) = self.impulse_joints.remove(remap.joint, true) else {
                continue;
            };
            let mut body1 = joint.body1();
            let mut body2 = joint.body2();
            let new_local_anchor = Vector::new(
                remap.asset_anchor.x - new_state.body_local_origin_in_asset.x,
                remap.asset_anchor.y - new_state.body_local_origin_in_asset.y,
            );
            match remap.endpoint {
                JointEndpoint::Body1 => {
                    if body1 != remap.old_body {
                        let new =
                            self.impulse_joints
                                .insert(body1, body2, joint.data, true);
                        replacements.push(ImpulseJointHandleReplacement {
                            old: remap.joint,
                            new,
                        });
                        continue;
                    }
                    body1 = new_handles.body;
                    joint.data.set_local_anchor1(new_local_anchor);
                }
                JointEndpoint::Body2 => {
                    if body2 != remap.old_body {
                        let new =
                            self.impulse_joints
                                .insert(body1, body2, joint.data, true);
                        replacements.push(ImpulseJointHandleReplacement {
                            old: remap.joint,
                            new,
                        });
                        continue;
                    }
                    body2 = new_handles.body;
                    joint.data.set_local_anchor2(new_local_anchor);
                }
            }
            let new = self
                .impulse_joints
                .insert(body1, body2, joint.data, true);
            replacements.push(ImpulseJointHandleReplacement {
                old: remap.joint,
                new,
            });
        }
        Ok(replacements)
    }

    fn rebuild_actor_handles(
        &mut self,
        family_id: FxFamilyId,
        actor_id: FxActorId,
        inherited: Option<BodySnapshot>,
    ) -> Result<Option<ActorColliderBuildKind>, FxRapierError> {
        self.remove_actor_handles(family_id, actor_id);
        let entry = self
            .families
            .get(&family_id)
            .ok_or(FxRapierError::UnknownFamily(family_id))?;
        let actor = entry
            .family()
            .actor(actor_id)
            .ok_or(FxRapierError::UnknownActor {
                family: family_id,
                actor: actor_id,
            })?;
        let material_id = actor_default_contact_material(actor, entry.asset()).unwrap_or_default();
        let properties = self
            .hooks
            .registry()
            .read()
            .expect("contact material registry poisoned")
            .material_properties
            .get(&material_id)
            .copied()
            .unwrap_or_default();
        let body_translation = inherited
            .map(|snapshot| child_world_translation(snapshot, actor.local_com))
            .unwrap_or_else(|| Vector::new(actor.local_com.x, actor.local_com.y));
        let local_origin = actor.local_com;
        let Some(collider_build) = actor_collider_build(
            actor,
            entry.family(),
            entry.asset(),
            local_origin,
            properties,
            self.lod_settings,
        ) else {
            return Ok(None);
        };
        let kind = collider_build.kind;
        let yield_forces = collect_subshape_yield_forces(entry.family(), &collider_build.voxels);
        let mut body_builder = actor_body_builder_at(actor, body_translation);
        if let Some(snapshot) = inherited {
            body_builder = body_builder.rotation(snapshot.position.rotation.angle());
        }
        let body = self.bodies.insert(body_builder);
        let collider = self.colliders.insert_with_parent(
            collider_build.builder.build(),
            body,
            &mut self.bodies,
        );
        if let Some(snapshot) = inherited {
            let mut child_snapshot = snapshot;
            if let Some(body_ref) = self.bodies.get(body) {
                let r = body_ref.center_of_mass() - snapshot.world_center_of_mass;
                child_snapshot.linvel = snapshot.linvel
                    + Vector::new(-snapshot.angvel * r.y, snapshot.angvel * r.x);
            }
            apply_body_dynamic_state(
                self.bodies.get_mut(body).expect("inserted body"),
                child_snapshot,
            );
        }
        let handles = ActorPhysicsHandles { body, collider };
        let actor_ref = DestructibleActorRef {
            family: family_id,
            actor: actor_id,
        };
        let actor_metadata =
            actor_contact_metadata(actor, entry.family(), entry.asset(), self.lod_settings);
        {
            let registry = self.hooks.registry();
            let mut registry = registry
                .write()
                .expect("contact material registry poisoned");
            let ckey = collider_key(collider);
            registry.collider_actors.insert(ckey, actor_ref);
            registry.collider_voxels.insert(ckey, collider_build.voxels);
            for (subshape, f_yield) in yield_forces {
                registry
                    .collider_subshape_yield_force
                    .insert((ckey, subshape), f_yield);
            }
            registry.actor_metadata.insert(actor_ref, actor_metadata);
        }
        self.body_actors.insert(rigid_body_key(body), actor_ref);
        self.families
            .get_mut(&family_id)
            .ok_or(FxRapierError::UnknownFamily(family_id))?
            .physics
            .insert(
                actor_id,
                ActorPhysicsState {
                    handles,
                    body_local_origin_in_asset: local_origin,
                },
            );
        Ok(Some(kind))
    }

    fn rebuild_actor_collider_preserving_body(
        &mut self,
        family_id: FxFamilyId,
        actor_id: FxActorId,
        snapshot: Option<BodySnapshot>,
        adjust_split_tangential_velocity: bool,
    ) -> Result<Option<ActorColliderBuildKind>, FxRapierError> {
        let old_state = self
            .families
            .get(&family_id)
            .and_then(|entry| entry.physics.get(&actor_id).copied())
            .ok_or(FxRapierError::UnknownActor {
                family: family_id,
                actor: actor_id,
            })?;
        let old_handles = old_state.handles;
        {
            let registry = self.hooks.registry();
            let mut registry = registry
                .write()
                .expect("contact material registry poisoned");
            let old_key = collider_key(old_handles.collider);
            registry.collider_actors.remove(&old_key);
            registry.collider_voxels.remove(&old_key);
            registry
                .collider_subshape_yield_force
                .retain(|(ck, _), _| *ck != old_key);
            registry.actor_metadata.remove(&DestructibleActorRef {
                family: family_id,
                actor: actor_id,
            });
        }
        self.colliders.remove(
            old_handles.collider,
            &mut self.islands,
            &mut self.bodies,
            &mut self.soft_bodies,
            true,
        );

        let entry = self
            .families
            .get(&family_id)
            .ok_or(FxRapierError::UnknownFamily(family_id))?;
        let actor = entry
            .family()
            .actor(actor_id)
            .ok_or(FxRapierError::UnknownActor {
                family: family_id,
                actor: actor_id,
            })?;
        let material_id = actor_default_contact_material(actor, entry.asset()).unwrap_or_default();
        let properties = self
            .hooks
            .registry()
            .read()
            .expect("contact material registry poisoned")
            .material_properties
            .get(&material_id)
            .copied()
            .unwrap_or_default();
        let local_origin = snapshot
            .map(|snapshot| snapshot.body_local_origin_in_asset)
            .unwrap_or(old_state.body_local_origin_in_asset);
        let Some(collider_build) = actor_collider_build(
            actor,
            entry.family(),
            entry.asset(),
            local_origin,
            properties,
            self.lod_settings,
        ) else {
            return Ok(None);
        };
        let kind = collider_build.kind;
        let yield_forces = collect_subshape_yield_forces(entry.family(), &collider_build.voxels);
        let collider = self.colliders.insert_with_parent(
            collider_build.builder.build(),
            old_handles.body,
            &mut self.bodies,
        );
        // `colliders.remove` defers subtracting the removed collider's mass properties until
        // the next physics step, whereas `insert_with_parent` eagerly adds the new collider's
        // mass properties. Recompute immediately so kept-actor mass and COM stay exact before
        // computing split tangential velocity.
        if let Some(body) = self.bodies.get_mut(old_handles.body) {
            body.recompute_mass_properties_from_colliders(&self.colliders);
        }
        if let Some(snapshot) = snapshot {
            let mut kept_snapshot = snapshot;
            if adjust_split_tangential_velocity {
                if let Some(body) = self.bodies.get(old_handles.body) {
                    let r = body.center_of_mass() - snapshot.world_center_of_mass;
                    kept_snapshot.linvel = snapshot.linvel
                        + Vector::new(-snapshot.angvel * r.y, snapshot.angvel * r.x);
                }
            }
            if let Some(body) = self.bodies.get_mut(old_handles.body) {
                apply_body_snapshot(body, kept_snapshot);
            }
        }
        let handles = ActorPhysicsHandles {
            body: old_handles.body,
            collider,
        };
        let actor_ref = DestructibleActorRef {
            family: family_id,
            actor: actor_id,
        };
        let actor_metadata =
            actor_contact_metadata(actor, entry.family(), entry.asset(), self.lod_settings);
        {
            let registry = self.hooks.registry();
            let mut registry = registry
                .write()
                .expect("contact material registry poisoned");
            let ckey = collider_key(collider);
            registry.collider_actors.insert(ckey, actor_ref);
            registry.collider_voxels.insert(ckey, collider_build.voxels);
            for (subshape, f_yield) in yield_forces {
                registry
                    .collider_subshape_yield_force
                    .insert((ckey, subshape), f_yield);
            }
            registry.actor_metadata.insert(actor_ref, actor_metadata);
        }
        self.families
            .get_mut(&family_id)
            .ok_or(FxRapierError::UnknownFamily(family_id))?
            .physics
            .insert(
                actor_id,
                ActorPhysicsState {
                    handles,
                    body_local_origin_in_asset: local_origin,
                },
            );
        Ok(Some(kind))
    }

    fn remove_actor_handles(&mut self, family_id: FxFamilyId, actor_id: FxActorId) -> bool {
        let handles = self
            .families
            .get_mut(&family_id)
            .and_then(|entry| entry.physics.remove(&actor_id))
            .map(|state| state.handles);
        let Some(handles) = handles else {
            return false;
        };
        {
            let registry = self.hooks.registry();
            let mut registry = registry
                .write()
                .expect("contact material registry poisoned");
            let old_key = collider_key(handles.collider);
            registry.collider_actors.remove(&old_key);
            registry.collider_voxels.remove(&old_key);
            registry
                .collider_subshape_yield_force
                .retain(|(ck, _), _| *ck != old_key);
            registry.actor_metadata.remove(&DestructibleActorRef {
                family: family_id,
                actor: actor_id,
            });
        }
        self.body_actors.remove(&rigid_body_key(handles.body));
        self.bodies.remove(
            handles.body,
            &mut self.islands,
            &mut self.colliders,
            &mut self.impulse_joints,
            &mut self.multibody_joints,
            &mut self.soft_bodies,
            true,
        );
        true
    }

    fn set_actor_total_mass(
        &mut self,
        family_id: FxFamilyId,
        actor_id: FxActorId,
        target_mass: f32,
    ) -> Result<(), FxRapierError> {
        let handles = self.actor_handles_result(family_id, actor_id)?;
        let Some(body) = self.bodies.get_mut(handles.body) else {
            return Err(FxRapierError::UnknownActor {
                family: family_id,
                actor: actor_id,
            });
        };
        body.set_additional_mass(0.0, true);
        body.recompute_mass_properties_from_colliders(&self.colliders);
        let collider_mass = body.mass();
        let additional_mass = (target_mass - collider_mass).max(0.0);
        body.set_additional_mass(additional_mass, true);
        body.recompute_mass_properties_from_colliders(&self.colliders);
        Ok(())
    }

    fn set_actor_world_center_of_mass(
        &mut self,
        family_id: FxFamilyId,
        actor_id: FxActorId,
        target_com: Vector,
    ) -> Result<(), FxRapierError> {
        let handles = self.actor_handles_result(family_id, actor_id)?;
        let Some(body) = self.bodies.get_mut(handles.body) else {
            return Err(FxRapierError::UnknownActor {
                family: family_id,
                actor: actor_id,
            });
        };
        let mut position = *body.position();
        position.translation += target_com - body.center_of_mass();
        body.set_position(position, true);
        Ok(())
    }

    fn reconcile_static_anchor_body_policies(
        &mut self,
        family_id: FxFamilyId,
    ) -> Result<(), FxRapierError> {
        let (desired, live_actors) = {
            let entry = self
                .families
                .get(&family_id)
                .ok_or(FxRapierError::UnknownFamily(family_id))?;
            let mut desired = BTreeMap::new();
            for ((policy_family, bond_id), policy) in &self.static_anchor_policies {
                if *policy_family != family_id || *policy == StaticAnchorBodyPolicy::Preserve {
                    continue;
                }
                let Some(bond) = entry.family().external_bond(*bond_id) else {
                    continue;
                };
                if bond.runtime.is_broken() {
                    continue;
                }
                let Some(actor) = entry.family().node_owner(bond.node) else {
                    continue;
                };
                desired
                    .entry(actor)
                    .and_modify(|current| {
                        *current = combine_static_anchor_body_policy(*current, *policy)
                    })
                    .or_insert(*policy);
            }
            let live_actors = entry
                .family()
                .actors()
                .map(|(actor, _)| *actor)
                .collect::<BTreeSet<_>>();
            (desired, live_actors)
        };

        let mut touched = desired.keys().copied().collect::<BTreeSet<_>>();
        touched.extend(
            self.applied_static_anchor_policies
                .keys()
                .filter_map(|(family, actor)| (*family == family_id).then_some(*actor)),
        );

        for actor in touched {
            let key = (family_id, actor);
            if !live_actors.contains(&actor) {
                self.applied_static_anchor_policies.remove(&key);
                self.static_anchor_body_baselines.remove(&key);
                continue;
            }
            match desired.get(&actor).copied() {
                Some(policy) => {
                    let handles = self.actor_handles_result(family_id, actor)?;
                    let Some(body) = self.bodies.get_mut(handles.body) else {
                        return Err(FxRapierError::UnknownActor {
                            family: family_id,
                            actor,
                        });
                    };
                    self.static_anchor_body_baselines
                        .entry(key)
                        .or_insert_with(|| body.body_type());
                    body.set_body_type(rigid_body_type_for_anchor_policy(policy), true);
                    self.applied_static_anchor_policies.insert(key, policy);
                }
                None => {
                    if self.applied_static_anchor_policies.remove(&key).is_some() {
                        let baseline = self
                            .static_anchor_body_baselines
                            .remove(&key)
                            .unwrap_or(RigidBodyType::Dynamic);
                        let handles = self.actor_handles_result(family_id, actor)?;
                        let Some(body) = self.bodies.get_mut(handles.body) else {
                            return Err(FxRapierError::UnknownActor {
                                family: family_id,
                                actor,
                            });
                        };
                        body.set_body_type(baseline, true);
                    }
                }
            }
        }
        Ok(())
    }

    fn restore_prestress_baselines(
        &mut self,
        baselines: Vec<PrestressBaselineSnapshot>,
    ) -> Result<(), FxRapierError> {
        let mut restored = BTreeMap::new();
        for snapshot in baselines {
            let Some(entry) = self.families.get(&snapshot.family) else {
                return Err(FxRapierSnapshotError::StateMismatch(
                    "prestress baseline unknown family",
                )
                .into());
            };
            let context = self.stress_context_for_family(snapshot.family, entry);
            let current = self
                .stress_solver
                .capture_load_baseline(entry.family(), &context);
            if snapshot.topology_signature != current.topology_signature {
                return Err(FxRapierSnapshotError::StateMismatch(
                    "prestress baseline topology mismatch",
                )
                .into());
            }

            let current_targets = current
                .loads
                .iter()
                .map(|load| load.target)
                .collect::<BTreeSet<_>>();
            let mut snapshot_targets = BTreeSet::new();
            for load in &snapshot.loads {
                let target = StressBaselineTarget2D::from(load.target);
                if !snapshot_targets.insert(target) {
                    return Err(FxRapierSnapshotError::StateMismatch(
                        "duplicate prestress baseline target",
                    )
                    .into());
                }
                if !current_targets.contains(&target) {
                    return Err(FxRapierSnapshotError::StateMismatch(
                        "prestress baseline unknown target",
                    )
                    .into());
                }
            }
            if snapshot_targets != current_targets {
                return Err(FxRapierSnapshotError::StateMismatch(
                    "prestress baseline missing target",
                )
                .into());
            }

            let family = snapshot.family;
            let baseline = prestress_baseline_from_snapshot(snapshot);
            if restored.insert(family, baseline).is_some() {
                return Err(FxRapierSnapshotError::StateMismatch(
                    "duplicate prestress baseline family",
                )
                .into());
            }
        }
        self.prestress_baselines = restored;
        Ok(())
    }
}

fn apply_body_snapshot(body: &mut RigidBody, snapshot: BodySnapshot) {
    body.set_position(snapshot.position, true);
    apply_body_dynamic_state(body, snapshot);
}

fn apply_body_dynamic_state(body: &mut RigidBody, snapshot: BodySnapshot) {
    body.set_linvel(snapshot.linvel, true);
    body.set_angvel(snapshot.angvel, true);
    body.enable_ccd(snapshot.ccd_enabled);
    body.set_soft_ccd_prediction(snapshot.soft_ccd_prediction);
    if snapshot.was_sleeping {
        body.sleep();
    }
}

fn integration_to_snapshot(params: &IntegrationParameters) -> crate::snapshot::IntegrationSnapshot {
    crate::snapshot::IntegrationSnapshot { params: *params }
}

fn apply_integration_snapshot(params: &mut IntegrationParameters, snapshot: crate::snapshot::IntegrationSnapshot) {
    *params = snapshot.params;
}

fn stress_to_snapshot(settings: StressSettings) -> StressSettingsSnapshot {
    settings.into()
}

fn stress_from_snapshot(snapshot: StressSettingsSnapshot) -> StressSettings {
    snapshot.into()
}

fn prestress_baseline_to_snapshot(
    family: FxFamilyId,
    baseline: &StressLoadBaseline2D,
) -> PrestressBaselineSnapshot {
    let mut loads = baseline
        .loads
        .iter()
        .map(|load| PrestressBaselineEdgeSnapshot {
            target: PrestressBaselineTargetSnapshot::from(load.target),
            node_a_force: [load.node_a_force.x, load.node_a_force.y],
            node_b_force: [load.node_b_force.x, load.node_b_force.y],
        })
        .collect::<Vec<_>>();
    loads.sort_by_key(|load| load.target);
    PrestressBaselineSnapshot {
        family,
        topology_signature: baseline.topology_signature,
        gravity: [baseline.gravity.x, baseline.gravity.y],
        loads,
    }
}

fn prestress_baseline_from_snapshot(snapshot: PrestressBaselineSnapshot) -> StressLoadBaseline2D {
    StressLoadBaseline2D {
        topology_signature: snapshot.topology_signature,
        gravity: Vec2::new(snapshot.gravity[0], snapshot.gravity[1]),
        loads: snapshot
            .loads
            .into_iter()
            .map(|load| StressBaselineEdge2D {
                target: load.target.into(),
                node_a_force: Vec2::new(load.node_a_force[0], load.node_a_force[1]),
                node_b_force: Vec2::new(load.node_b_force[0], load.node_b_force[1]),
            })
            .collect(),
    }
}

pub(crate) fn ensure_snapshot_mode_available(mode: SnapshotMode) -> Result<(), FxRapierError> {
    if mode == SnapshotMode::Deterministic && !cfg!(feature = "deterministic-replay") {
        return Err(FxRapierSnapshotError::DeterministicReplayFeatureRequired.into());
    }
    Ok(())
}

fn ensure_deterministic_lod_disabled(
    mode: SnapshotMode,
    lod_settings: ColliderLodSettings,
) -> Result<(), FxRapierError> {
    if mode == SnapshotMode::Deterministic && lod_settings.enabled {
        return Err(FxRapierSnapshotError::InvalidValue("deterministic lod").into());
    }
    Ok(())
}

fn validate_snapshot_metadata(snapshot: &FxRapierWorldSnapshot) -> Result<(), FxRapierError> {
    if !snapshot.gravity[0].is_finite() || !snapshot.gravity[1].is_finite() {
        return Err(FxRapierSnapshotError::InvalidValue("gravity").into());
    }
    validate_integration_snapshot(snapshot.integration)?;
    validate_stress_snapshot(snapshot.stress)?;
    validate_quick_impact_settings_snapshot(snapshot.quick_impact_settings)?;

    let mut families = BTreeSet::new();
    for family in &snapshot.families {
        if !families.insert(family.family) {
            return Err(FxRapierSnapshotError::StateMismatch("duplicate family").into());
        }
    }
    for field in &snapshot.queued_fracture_fields {
        validate_queued_fracture_field_snapshot(field, &families)?;
    }

    let mut actor_physics = BTreeSet::new();
    let mut actor_bodies = BTreeSet::new();
    let mut actor_colliders = BTreeSet::new();
    for item in &snapshot.actor_physics {
        if !actor_physics.insert((item.family, item.actor)) {
            return Err(FxRapierSnapshotError::StateMismatch("duplicate actor physics").into());
        }
        if !actor_bodies.insert(item.body_handle) {
            return Err(FxRapierSnapshotError::StateMismatch("duplicate actor body handle").into());
        }
        if !actor_colliders.insert(item.collider_handle) {
            return Err(
                FxRapierSnapshotError::StateMismatch("duplicate actor collider handle").into(),
            );
        }
        if !item.body_local_origin_in_asset[0].is_finite()
            || !item.body_local_origin_in_asset[1].is_finite()
        {
            return Err(FxRapierSnapshotError::InvalidValue("actor local origin").into());
        }
    }
    let mut body_actors = BTreeSet::new();
    for item in &snapshot.body_actors {
        if !body_actors.insert(item.body_handle) {
            return Err(FxRapierSnapshotError::StateMismatch("duplicate body actor").into());
        }
    }
    let mut collider_actors = BTreeSet::new();
    for item in &snapshot.collider_actors {
        if !collider_actors.insert(item.collider_handle) {
            return Err(FxRapierSnapshotError::StateMismatch("duplicate collider actor").into());
        }
    }
    let mut collider_voxels = BTreeSet::new();
    for item in &snapshot.collider_voxels {
        if !collider_voxels.insert(item.collider_handle) {
            return Err(FxRapierSnapshotError::StateMismatch("duplicate collider voxels").into());
        }
    }

    let mut static_policies = BTreeSet::new();
    for item in &snapshot.static_anchor_policies {
        if !static_policies.insert((item.family, item.bond)) {
            return Err(FxRapierSnapshotError::StateMismatch("duplicate static policy").into());
        }
    }
    let mut applied_policies = BTreeSet::new();
    for item in &snapshot.applied_static_anchor_policies {
        if !applied_policies.insert((item.family, item.actor)) {
            return Err(FxRapierSnapshotError::StateMismatch("duplicate applied policy").into());
        }
    }
    let mut baselines = BTreeSet::new();
    for item in &snapshot.static_anchor_body_baselines {
        if !baselines.insert((item.family, item.actor)) {
            return Err(FxRapierSnapshotError::StateMismatch("duplicate body baseline").into());
        }
    }
    let mut prestress_baselines = BTreeSet::new();
    for item in &snapshot.prestress_baselines {
        if !prestress_baselines.insert(item.family) {
            return Err(FxRapierSnapshotError::StateMismatch(
                "duplicate prestress baseline family",
            )
            .into());
        }
        if !item.gravity[0].is_finite() || !item.gravity[1].is_finite() {
            return Err(FxRapierSnapshotError::InvalidValue("prestress baseline gravity").into());
        }
        let mut targets = BTreeSet::new();
        for load in &item.loads {
            if !targets.insert(load.target) {
                return Err(FxRapierSnapshotError::StateMismatch(
                    "duplicate prestress baseline target",
                )
                .into());
            }
            let force_values = [
                load.node_a_force[0],
                load.node_a_force[1],
                load.node_b_force[0],
                load.node_b_force[1],
            ];
            if force_values.into_iter().any(|value| !value.is_finite()) {
                return Err(FxRapierSnapshotError::InvalidValue("prestress baseline load").into());
            }
        }
    }
    let mut materials = BTreeSet::new();
    for (material, properties) in &snapshot.contact_materials {
        if !materials.insert(*material) {
            return Err(FxRapierSnapshotError::StateMismatch("duplicate contact material").into());
        }
        if !properties.friction.is_finite() || !properties.restitution.is_finite() {
            return Err(FxRapierSnapshotError::InvalidValue("contact material").into());
        }
    }
    let mut material_hardness = BTreeSet::new();
    for (material, hardness) in &snapshot.material_impact_hardness {
        if !material_hardness.insert(*material) {
            return Err(
                FxRapierSnapshotError::StateMismatch("duplicate material impact hardness").into(),
            );
        }
        if !hardness.is_finite() || *hardness < 0.0 {
            return Err(FxRapierSnapshotError::InvalidValue("material impact hardness").into());
        }
    }
    Ok(())
}

fn validate_integration_snapshot(
    snapshot: crate::snapshot::IntegrationSnapshot,
) -> Result<(), FxRapierError> {
    let p = snapshot.params;
    let soft = p.soft_bodies;
    let recovery = soft.recovery;
    let scalars = [
        p.dt, p.min_ccd_dt, p.contact_softness.natural_frequency,
        p.contact_softness.damping_ratio, p.static_contact_softness.natural_frequency,
        p.static_contact_softness.damping_ratio, p.warmstart_coefficient, p.length_unit,
        p.normalized_allowed_linear_error, p.normalized_max_corrective_velocity,
        p.normalized_prediction_distance, p.normalized_max_linear_velocity,
        p.normalized_contact_recycle_distance, soft.resweep_strain, soft.contact_stiffening,
        recovery.recovery_pace, recovery.overlap_constraint_pace, recovery.overlap_kept_depth,
        recovery.overlap_progress_margin,
    ];
    if scalars.into_iter().any(|value| !value.is_finite()) {
        return Err(FxRapierSnapshotError::InvalidValue("integration").into());
    }
    Ok(())
}

fn validate_stress_snapshot(snapshot: StressSettingsSnapshot) -> Result<(), FxRapierError> {
    if !snapshot.tension_limit_scale.is_finite()
        || !snapshot.shear_limit_scale.is_finite()
        || !snapshot.damage_per_overload.is_finite()
        || !snapshot.fracture_energy_budget.is_finite()
        || snapshot.fracture_energy_budget < 0.0
        || !snapshot.beam_bending_moment_scale.is_finite()
        || snapshot.beam_bending_moment_scale < 0.0
        || !snapshot.section_axis_dot_min.is_finite()
        || snapshot.section_axis_dot_min < 0.0
        || snapshot.section_axis_dot_min > 1.0
        || !snapshot.convergence_epsilon.is_finite()
    {
        return Err(FxRapierSnapshotError::InvalidValue("stress").into());
    }
    if !snapshot.compression_limit_scale.is_finite() || snapshot.compression_limit_scale < 0.0 {
        return Err(FxRapierSnapshotError::InvalidValue("stress.compression_limit_scale").into());
    }
    if !snapshot.impact_inertial_stiffness.is_finite() || snapshot.impact_inertial_stiffness < 0.0 {
        return Err(FxRapierSnapshotError::InvalidValue("stress.impact_inertial_stiffness").into());
    }
    Ok(())
}

fn validate_quick_impact_settings_snapshot(
    settings: crate::hooks::QuickImpactSettings,
) -> Result<(), FxRapierError> {
    let values = [
        settings.static_soften_impulse_threshold,
        settings.static_suppress_impulse_threshold,
        settings.dynamic_soften_impulse_threshold,
        settings.dynamic_suppress_impulse_threshold,
        settings.penetration_impulse_scale,
        settings.stress_force_scale,
        settings.softened_friction_scale,
        settings.softened_restitution_scale,
    ];
    if values
        .into_iter()
        .any(|value| !value.is_finite() || value < 0.0)
    {
        return Err(FxRapierSnapshotError::InvalidValue("quick impact settings").into());
    }
    if !settings.contact_force_scale.is_finite() || settings.contact_force_scale <= 0.0 {
        return Err(FxRapierSnapshotError::InvalidValue("quick_impact.contact_force_scale").into());
    }
    if settings.static_suppress_impulse_threshold < settings.static_soften_impulse_threshold
        || settings.dynamic_suppress_impulse_threshold < settings.dynamic_soften_impulse_threshold
        || settings.softened_friction_scale > 1.0
        || settings.softened_restitution_scale > 1.0
    {
        return Err(FxRapierSnapshotError::InvalidValue("quick impact settings").into());
    }
    Ok(())
}

fn validate_queued_fracture_field_snapshot(
    field: &FractureField2D,
    families: &BTreeSet<FxFamilyId>,
) -> Result<(), FxRapierError> {
    let values = [
        field.center.x,
        field.center.y,
        field.radius,
        field.force.x,
        field.force.y,
        field.health_loss,
        field.effective_length_loss,
    ];
    if values.into_iter().any(|value| !value.is_finite()) || field.radius < 0.0 {
        return Err(FxRapierSnapshotError::InvalidValue("queued fracture field").into());
    }
    if matches!(field.mode, FractureFieldMode::DirectDamage)
        && (field.health_loss < 0.0 || field.effective_length_loss < 0.0)
    {
        return Err(FxRapierSnapshotError::InvalidValue("queued fracture field").into());
    }
    if let Some(family) = field.family {
        if !families.contains(&family) {
            return Err(FxRapierSnapshotError::StateMismatch(
                "queued fracture field unknown family",
            )
            .into());
        }
    }
    Ok(())
}

fn child_world_translation(snapshot: BodySnapshot, child_local_com: Vec2) -> Vector {
    let delta = Vector::new(
        child_local_com.x - snapshot.body_local_origin_in_asset.x,
        child_local_com.y - snapshot.body_local_origin_in_asset.y,
    );
    snapshot.position.translation + snapshot.position.rotation * delta
}

fn joint_endpoint_for_body(
    joint: &ImpulseJoint,
    body: RigidBodyHandle,
) -> Option<(JointEndpoint, Vector)> {
    if joint.body1() == body {
        Some((JointEndpoint::Body1, joint.data.local_anchor1()))
    } else if joint.body2() == body {
        Some((JointEndpoint::Body2, joint.data.local_anchor2()))
    } else {
        None
    }
}

fn support_node_for_asset_point(
    asset: &AuthoredVoxelAsset,
    candidates: &[SupportNodeId],
    point: Vec2,
) -> Option<SupportNodeId> {
    let candidate_set = candidates.iter().copied().collect::<BTreeSet<_>>();
    let voxel_size = asset.core().voxel_size();
    if point.x >= 0.0 && point.y >= 0.0 {
        let coord = GridCoord::new(
            (point.x / voxel_size).floor() as u32,
            (point.y / voxel_size).floor() as u32,
        );
        if let Some(node) = asset.core().node_at(coord)
            && candidate_set.contains(&node)
        {
            return Some(node);
        }
    }

    let mut best = None;
    for node_id in candidates {
        let Some(node) = asset.core().node(*node_id) else {
            continue;
        };
        for voxel in &node.voxels {
            let center = voxel.center(voxel_size);
            let delta = center - point;
            let distance2 = delta.dot(delta);
            match best {
                Some((_, old_distance2)) if old_distance2 <= distance2 => {}
                _ => best = Some((*node_id, distance2)),
            }
        }
    }
    best.map(|(node, _)| node)
}

fn merged_body_snapshot(
    kept_snapshot: BodySnapshot,
    snapshot_a: BodySnapshot,
    mass_a: f32,
    snapshot_b: BodySnapshot,
    mass_b: f32,
    body_local_origin_in_asset: Vec2,
) -> BodySnapshot {
    let total_mass = mass_a + mass_b;
    let (weight_a, weight_b) = if total_mass > 0.0 && total_mass.is_finite() {
        (mass_a / total_mass, mass_b / total_mass)
    } else {
        (0.5, 0.5)
    };
    // Phase 4 preserves linear momentum exactly for the merged body. Angular
    // momentum is approximated deterministically with a mass-weighted angular
    // velocity because full inertia transfer across two arbitrary body poses is
    // outside the MVP connection contract.
    BodySnapshot {
        position: Pose::from_parts(
            snapshot_a.world_center_of_mass * weight_a + snapshot_b.world_center_of_mass * weight_b,
            kept_snapshot.position.rotation,
        ),
        world_center_of_mass: snapshot_a.world_center_of_mass * weight_a
            + snapshot_b.world_center_of_mass * weight_b,
        linvel: snapshot_a.linvel * weight_a + snapshot_b.linvel * weight_b,
        angvel: snapshot_a.angvel * weight_a + snapshot_b.angvel * weight_b,
        ccd_enabled: snapshot_a.ccd_enabled || snapshot_b.ccd_enabled,
        soft_ccd_prediction: snapshot_a
            .soft_ccd_prediction
            .max(snapshot_b.soft_ccd_prediction),
        was_sleeping: snapshot_a.was_sleeping && snapshot_b.was_sleeping,
        body_local_origin_in_asset,
    }
}

fn rigid_body_type_for_anchor_policy(policy: StaticAnchorBodyPolicy) -> RigidBodyType {
    match policy {
        StaticAnchorBodyPolicy::Preserve => RigidBodyType::Dynamic,
        StaticAnchorBodyPolicy::Fixed => RigidBodyType::Fixed,
        StaticAnchorBodyPolicy::KinematicVelocityBased => RigidBodyType::KinematicVelocityBased,
    }
}

fn fx_actor_body_type_from_rapier(body_type: RigidBodyType) -> FxActorBodyType {
    match body_type {
        RigidBodyType::Dynamic => FxActorBodyType::Dynamic,
        RigidBodyType::KinematicVelocityBased => FxActorBodyType::KinematicVelocityBased,
        RigidBodyType::Fixed => FxActorBodyType::Fixed,
        RigidBodyType::KinematicPositionBased => FxActorBodyType::KinematicPositionBased,
        RigidBodyType::SoftFrame => unreachable!("fracture actors cannot be soft frames"),
    }
}

fn fx_family_body_mode_from_actor_body_type(body_type: FxActorBodyType) -> FxFamilyBodyMode {
    match body_type {
        FxActorBodyType::Dynamic => FxFamilyBodyMode::Dynamic,
        FxActorBodyType::KinematicVelocityBased => FxFamilyBodyMode::KinematicVelocityBased,
        FxActorBodyType::Fixed => FxFamilyBodyMode::Fixed,
        FxActorBodyType::KinematicPositionBased => FxFamilyBodyMode::KinematicPositionBased,
    }
}

#[cfg(test)]
fn fx_actor_anchor_policy_from_static_anchor_policy(
    policy: StaticAnchorBodyPolicy,
) -> FxActorAppliedStaticAnchorPolicy {
    match policy {
        StaticAnchorBodyPolicy::Preserve => FxActorAppliedStaticAnchorPolicy::Preserve,
        StaticAnchorBodyPolicy::Fixed => FxActorAppliedStaticAnchorPolicy::Fixed,
        StaticAnchorBodyPolicy::KinematicVelocityBased => {
            FxActorAppliedStaticAnchorPolicy::KinematicVelocityBased
        }
    }
}

fn rapier_handle_readback((index, generation): (u32, u32)) -> FxRapierHandleReadback {
    FxRapierHandleReadback {
        index,
        generation,
        packed_id: u64::from(index) | (u64::from(generation) << 32),
    }
}

fn combine_static_anchor_body_policy(
    current: StaticAnchorBodyPolicy,
    next: StaticAnchorBodyPolicy,
) -> StaticAnchorBodyPolicy {
    match (current, next) {
        (StaticAnchorBodyPolicy::Fixed, _) | (_, StaticAnchorBodyPolicy::Fixed) => {
            StaticAnchorBodyPolicy::Fixed
        }
        (StaticAnchorBodyPolicy::KinematicVelocityBased, _)
        | (_, StaticAnchorBodyPolicy::KinematicVelocityBased) => {
            StaticAnchorBodyPolicy::KinematicVelocityBased
        }
        _ => StaticAnchorBodyPolicy::Preserve,
    }
}

fn collect_subshape_yield_forces(
    family: &FxFamily,
    voxels: &[VoxelContact],
) -> Vec<(u32, f32)> {
    let mut node_cache = BTreeMap::<SupportNodeId, Option<f32>>::new();
    let mut out = Vec::new();
    for v in voxels {
        let f_opt = *node_cache
            .entry(v.node)
            .or_insert_with(|| subshape_yield_force(family, v.node));
        if let Some(f) = f_opt {
            out.push((v.subshape, f));
        }
    }
    out
}

fn subshape_yield_force(family: &FxFamily, node_id: SupportNodeId) -> Option<f32> {
    let asset = family.asset();
    let mut sum = 0.0f32;
    for &bond_id in asset.incident_bonds(node_id) {
        let Some(bond) = asset.bond(bond_id) else {
            continue;
        };
        let Some(state) = family.bond_state(bond_id) else {
            continue;
        };
        if state.is_broken() || bond.base_health <= 0.0 {
            continue;
        }
        let h_ratio = (state.health / bond.base_health).clamp(0.0, 1.0);
        let limit = bond.tension_limit.min(bond.shear_limit);
        sum += limit * state.effective_length * h_ratio;
    }
    for (_, bond) in family.external_bonds() {
        if bond.node == node_id && !bond.runtime.is_broken() && bond.base_health > 0.0 {
            let h_ratio = (bond.runtime.health / bond.base_health).clamp(0.0, 1.0);
            let limit = bond.tension_limit.min(bond.shear_limit);
            sum += limit * bond.runtime.effective_length * h_ratio;
        }
    }
    (sum > 0.0).then_some(sum * 1.15)
}
