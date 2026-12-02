use crate::bounding_volume::{Aabb, BoundingVolume};
use crate::math::{IVector, IVectorExt, Int, Pose, Real, Vector, VectorExt, DIM};
use crate::query::{
    ContactManifold, ContactManifoldsWorkspace, PersistentQueryDispatcher, PointQuery,
    TrackedContact, TypedWorkspaceData, WorkspaceData,
};
use crate::shape::{
    AxisMask, Cuboid, PackedFeatureId, Shape, SupportMap, VoxelData, VoxelType, Voxels,
};
use crate::utils::hashmap::{Entry, HashMap};
use crate::utils::PoseOpt;
use alloc::{boxed::Box, vec::Vec};
use num::AsPrimitive;

#[cfg_attr(feature = "serde-serialize", derive(Serialize, Deserialize))]
#[cfg_attr(
    feature = "rkyv",
    derive(rkyv::Archive, rkyv::Deserialize, rkyv::Serialize)
)]
#[derive(Clone)]
pub(crate) struct VoxelsShapeSubDetector {
    pub manifold_id: usize,
    pub selected_contacts: u32,
    pub timestamp: bool,
}

#[cfg_attr(feature = "serde-serialize", derive(Serialize, Deserialize))]
#[derive(Clone, Eq, Hash, PartialEq)]
pub(crate) struct VoxelsWorkspaceKey<const N: usize> {
    #[cfg_attr(feature = "serde-serialize", serde(with = "serde_arrays"))]
    idx: [u32; N],
}

impl<const N: usize> From<[u32; N]> for VoxelsWorkspaceKey<N> {
    fn from(idx: [u32; N]) -> Self {
        Self { idx }
    }
}

// NOTE: this is using a similar kind of cache as compound shape and height-field.
//       It is different from the trimesh cash though. Which one is better?
/// A workspace for collision-detection against voxels shape.
#[cfg_attr(feature = "serde-serialize", derive(Serialize, Deserialize))]
#[derive(Clone, Default)]
pub struct VoxelsShapeContactManifoldsWorkspace<const N: usize> {
    pub(crate) timestamp: bool,
    pub(crate) sub_detectors: HashMap<VoxelsWorkspaceKey<N>, VoxelsShapeSubDetector>,
}

impl<const N: usize> VoxelsShapeContactManifoldsWorkspace<N> {
    /// A new empty workspace for collision-detection against voxels shape.
    pub fn new() -> Self {
        Self::default()
    }

    pub(crate) fn ensure_exists(workspace: &mut Option<ContactManifoldsWorkspace>)
    where
        Self: WorkspaceData,
    {
        if workspace
            .as_ref()
            .and_then(|w| {
                w.0.downcast_ref::<VoxelsShapeContactManifoldsWorkspace<N>>()
            })
            .is_some()
        {
            return;
        }

        *workspace = Some(ContactManifoldsWorkspace(Box::new(
            VoxelsShapeContactManifoldsWorkspace::new(),
        )));
    }
}

impl WorkspaceData for VoxelsShapeContactManifoldsWorkspace<2> {
    fn as_typed_workspace_data(&self) -> TypedWorkspaceData<'_> {
        TypedWorkspaceData::VoxelsShapeContactManifoldsWorkspace(self)
    }

    fn clone_dyn(&self) -> Box<dyn WorkspaceData> {
        Box::new(self.clone())
    }
}

/// Computes the contact manifold between a convex shape and a voxels shape, both represented as a `Shape` trait-object.
pub fn contact_manifolds_voxels_shape_shapes<ManifoldData, ContactData>(
    dispatcher: &dyn PersistentQueryDispatcher<ManifoldData, ContactData>,
    pos12: &Pose,
    shape1: &dyn Shape,
    shape2: &dyn Shape,
    prediction: Real,
    manifolds: &mut Vec<ContactManifold<ManifoldData, ContactData>>,
    workspace: &mut Option<ContactManifoldsWorkspace>,
) where
    ManifoldData: Default + Clone,
    ContactData: Default + Copy,
{
    if let Some(voxels1) = shape1.as_voxels() {
        contact_manifolds_voxels_shape(
            dispatcher, pos12, voxels1, shape2, prediction, manifolds, workspace, false,
        );
    } else if let Some(voxels2) = shape2.as_voxels() {
        contact_manifolds_voxels_shape(
            dispatcher,
            &pos12.inverse(),
            voxels2,
            shape1,
            prediction,
            manifolds,
            workspace,
            true,
        );
    }
}

/// Computes the contact manifold between a convex shape and a voxels shape.
pub fn contact_manifolds_voxels_shape<ManifoldData, ContactData>(
    dispatcher: &dyn PersistentQueryDispatcher<ManifoldData, ContactData>,
    pos12: &Pose,
    voxels1: &Voxels,
    shape2: &dyn Shape,
    prediction: Real,
    manifolds: &mut Vec<ContactManifold<ManifoldData, ContactData>>,
    workspace: &mut Option<ContactManifoldsWorkspace>,
    flipped: bool,
) where
    ManifoldData: Default + Clone,
    ContactData: Default + Copy,
{
    VoxelsShapeContactManifoldsWorkspace::<2>::ensure_exists(workspace);
    let workspace: &mut VoxelsShapeContactManifoldsWorkspace<2> =
        workspace.as_mut().unwrap().0.downcast_mut().unwrap();
    let new_timestamp = !workspace.timestamp;
    workspace.timestamp = new_timestamp;

    // TODO: avoid reallocating the new `manifolds` vec at each step.
    let mut old_manifolds = core::mem::take(manifolds);

    let radius1 = voxels1.voxel_size() / 2.0;

    let aabb1 = voxels1.local_aabb();
    // Loosen by `prediction` (like the trimesh/heightfield/compound manifold generators do)
    // so that speculative contacts within the prediction distance are generated too.
    let tight_aabb2_1 = shape2.compute_aabb(pos12);
    let tight_center2_1 = tight_aabb2_1.center();
    let tight_half2_1 = tight_aabb2_1.half_extents();
    let aabb2_1 = tight_aabb2_1.loosened(prediction);
    let domain2_1 = Aabb {
        mins: aabb2_1.mins - radius1 * 10.0,
        maxs: aabb2_1.maxs + radius1 * 10.0,
    };

    let mut best_interior: Option<(VoxelData, Real)> = None;

    if let Some(intersection_aabb1) = aabb1.intersection(&aabb2_1) {
        for vox1 in voxels1.voxels_intersecting_local_aabb(&intersection_aabb1) {
            let vox_type1 = vox1.state.voxel_type();

            if vox_type1 == VoxelType::Empty {
                continue;
            }
            if vox_type1 == VoxelType::Interior {
                update_best_interior_voxel(
                    &mut best_interior,
                    &vox1,
                    tight_center2_1,
                    tight_half2_1,
                    radius1,
                );
                continue;
            }

            let canon1 = CanonicalVoxelShape::from_voxel(voxels1, &vox1);

            // TODO: could we refactor the workspace system between Voxels, HeightField, and CompoundShape?
            //       (and maybe TriMesh too but it’s using a different approach).
            let (sub_detector, manifold_updated) =
                match workspace.sub_detectors.entry(canon1.workspace_key.into()) {
                    Entry::Occupied(entry) => {
                        let sub_detector = entry.into_mut();

                        if sub_detector.timestamp != new_timestamp {
                            let manifold = old_manifolds[sub_detector.manifold_id].take();
                            *sub_detector = VoxelsShapeSubDetector {
                                manifold_id: manifolds.len(),
                                timestamp: new_timestamp,
                                selected_contacts: 0,
                            };

                            manifolds.push(manifold);
                            (sub_detector, false)
                        } else {
                            (sub_detector, true)
                        }
                    }
                    Entry::Vacant(entry) => {
                        let sub_detector = VoxelsShapeSubDetector {
                            manifold_id: manifolds.len(),
                            selected_contacts: 0,
                            timestamp: new_timestamp,
                        };

                        let vid = vox1.linear_id.flat_id() as u32;
                        let (id1, id2) = if flipped { (0, vid) } else { (vid, 0) };
                        manifolds.push(ContactManifold::with_data(
                            id1,
                            id2,
                            ManifoldData::default(),
                        ));

                        (entry.insert(sub_detector), false)
                    }
                };

            /*
             * Update the contact manifold if needed.
             */
            let manifold = &mut manifolds[sub_detector.manifold_id];

            if !manifold_updated {
                let (canonical_center1, canonical_pseudo_cube1) =
                    canon1.cuboid(voxels1, &vox1, domain2_1);

                let canonical_shape1 = &canonical_pseudo_cube1 as &dyn Shape;
                let canonical_pos12 = Pose::from_translation(-canonical_center1) * pos12;

                // If we already computed contacts in the previous simulation step, their
                // local points are relative to the previously calculated canonical shape
                // which might not have the same local center as the one computed in this
                // step (because it’s based on the position of shape2 relative to voxels1).
                // So we need to adjust the local points to account for the position difference
                // and keep the point at the same "canonica-shape-space" location as in the previous frame.
                let prev_center = if flipped {
                    manifold
                        .subshape_pos2()
                        .as_ref()
                        .map(|p| p.translation)
                        .unwrap_or_default()
                } else {
                    manifold
                        .subshape_pos1()
                        .as_ref()
                        .map(|p| p.translation)
                        .unwrap_or_default()
                };
                let delta_center = canonical_center1 - prev_center;

                if flipped {
                    for pt in &mut manifold.points {
                        pt.local_p2 -= delta_center;
                    }
                } else {
                    for pt in &mut manifold.points {
                        pt.local_p1 -= delta_center;
                    }
                }

                // Update contacts.
                if flipped {
                    manifold.set_subshape_pos2(Some(Pose::from_translation(canonical_center1)));
                    let _ = dispatcher.contact_manifold_convex_convex(
                        &canonical_pos12.inverse(),
                        shape2,
                        canonical_shape1,
                        None,
                        None,
                        prediction,
                        manifold,
                    );
                } else {
                    manifold.set_subshape_pos1(Some(Pose::from_translation(canonical_center1)));
                    let _ = dispatcher.contact_manifold_convex_convex(
                        &canonical_pos12,
                        canonical_shape1,
                        shape2,
                        None,
                        None,
                        prediction,
                        manifold,
                    );
                }
            }

            /*
             * Filter-out points that don’t belong to this block.
             */
            let test_voxel = Cuboid::new(radius1 + Vector::splat(1.0e-2));
            let penetration_dir1 = if flipped {
                manifold.local_n2
            } else {
                manifold.local_n1
            };

            for (i, pt) in manifold.points.iter().enumerate() {
                if pt.dist < 0.0 {
                    // If this is a penetration, double-check that we are not hitting the
                    // interior of the infinitely expanded canonical shape by checking if
                    // the opposite normal had led to a better vector.
                    let cuboid1 = Cuboid::new(radius1);
                    let sp1 = cuboid1.local_support_point(-penetration_dir1) + vox1.center;
                    let sm2 = shape2
                        .as_support_map()
                        .expect("Unsupported collision pair.");
                    let sp2 = sm2.support_point(pos12, penetration_dir1);
                    let test_dist = (sp2 - sp1).dot(-penetration_dir1);
                    let keep = test_dist < pt.dist;

                    if !keep {
                        // We don’t want to keep this point as it is an incorrect penetration
                        // caused by the canonical shape expansion.
                        continue;
                    }
                }

                let pt_in_voxel_space = if flipped {
                    manifold.subshape_pos2().transform_point(pt.local_p2) - vox1.center
                } else {
                    manifold.subshape_pos1().transform_point(pt.local_p1) - vox1.center
                };
                sub_detector.selected_contacts |=
                    (test_voxel.contains_local_point(pt_in_voxel_space) as u32) << i;
            }
        }
    }

    // Remove contacts marked as ignored.
    for sub_detector in workspace.sub_detectors.values() {
        if sub_detector.timestamp == new_timestamp {
            let manifold = &mut manifolds[sub_detector.manifold_id];
            let mut k = 0;
            manifold.points.retain(|_| {
                let keep = (sub_detector.selected_contacts & (1 << k)) != 0;
                k += 1;
                keep
            });
        }
    }

    // Remove detectors which no longer index a valid manifold.
    workspace
        .sub_detectors
        .retain(|_, detector| detector.timestamp == new_timestamp);

    let has_surface_contact = manifolds.iter().any(|m| !m.points.is_empty());
    if !has_surface_contact {
        if let Some((interior_vox, _)) = best_interior {
            if let Some(sm2) = shape2.as_support_map() {
                push_interior_voxel_escape_manifold(
                    voxels1,
                    pos12,
                    &interior_vox,
                    flipped,
                    |dir_in_1| Some((sm2.support_point(pos12, dir_in_1), 0u32)),
                    manifolds,
                );
            }
        }
    }
}

pub(crate) fn update_best_interior_voxel(
    best: &mut Option<(VoxelData, Real)>,
    vox: &VoxelData,
    tight_center2_1: Vector,
    tight_half2_1: Vector,
    radius1: Vector,
) {
    let delta = vox.center - tight_center2_1;
    let overlaps = delta.x.abs() <= tight_half2_1.x + radius1.x
        && delta.y.abs() <= tight_half2_1.y + radius1.y;
    #[cfg(feature = "dim3")]
    let overlaps = overlaps && delta.z.abs() <= tight_half2_1.z + radius1.z;
    if !overlaps {
        return;
    }
    let dist_sq = delta.length_squared();
    if best.is_none_or(|(_, best_d2)| dist_sq < best_d2) {
        *best = Some((*vox, dist_sq));
    }
}

pub(crate) fn push_interior_voxel_escape_manifold<ManifoldData, ContactData>(
    voxels1: &Voxels,
    pos12: &Pose,
    interior_vox: &VoxelData,
    flipped: bool,
    mut find_support_in_1: impl FnMut(Vector) -> Option<(Vector, u32)>,
    manifolds: &mut Vec<ContactManifold<ManifoldData, ContactData>>,
) where
    ManifoldData: Default + Clone,
    ContactData: Default + Copy,
{
    const MAX_INTERIOR_ESCAPE_STEPS: usize = 64;

    #[cfg(feature = "dim2")]
    let dirs: [(IVector, Vector, AxisMask); 4] = [
        (IVector::new(-1, 0), Vector::new(-1.0, 0.0), AxisMask::X_NEG),
        (IVector::new(1, 0), Vector::new(1.0, 0.0), AxisMask::X_POS),
        (IVector::new(0, -1), Vector::new(0.0, -1.0), AxisMask::Y_NEG),
        (IVector::new(0, 1), Vector::new(0.0, 1.0), AxisMask::Y_POS),
    ];
    #[cfg(feature = "dim3")]
    let dirs: [(IVector, Vector, AxisMask); 6] = [
        (IVector::new(-1, 0, 0), Vector::new(-1.0, 0.0, 0.0), AxisMask::X_NEG),
        (IVector::new(1, 0, 0), Vector::new(1.0, 0.0, 0.0), AxisMask::X_POS),
        (IVector::new(0, -1, 0), Vector::new(0.0, -1.0, 0.0), AxisMask::Y_NEG),
        (IVector::new(0, 1, 0), Vector::new(0.0, 1.0, 0.0), AxisMask::Y_POS),
        (IVector::new(0, 0, -1), Vector::new(0.0, 0.0, -1.0), AxisMask::Z_NEG),
        (IVector::new(0, 0, 1), Vector::new(0.0, 0.0, 1.0), AxisMask::Z_POS),
    ];

    let start = interior_vox.grid_coords;
    let mut best_primary: Option<(usize, Vector, IVector)> = None;
    let mut best_fallback: Option<(usize, Vector, IVector)> = None;

    for &(grid_dir, unit_dir, axis_mask) in &dirs {
        for step in 1..=MAX_INTERIOR_ESCAPE_STEPS {
            let prev_coord = start + grid_dir * (step as Int - 1);
            let next_coord = start + grid_dir * (step as Int);
            if let Some(prev_state) = voxels1.voxel_state(prev_coord) {
                if !prev_state.is_empty() && prev_state.free_faces().contains(axis_mask) {
                    if best_primary.is_none_or(|(s, _, _)| step < s) {
                        best_primary = Some((step, unit_dir, prev_coord));
                    }
                    break;
                }
            }
            match voxels1.voxel_state(next_coord) {
                None => {
                    if best_fallback.is_none_or(|(s, _, _)| step < s) {
                        best_fallback = Some((step, unit_dir, prev_coord));
                    }
                    break;
                }
                Some(next_state) if next_state.is_empty() => {
                    if best_primary.is_none_or(|(s, _, _)| step < s) {
                        best_primary = Some((step, unit_dir, prev_coord));
                    }
                    break;
                }
                Some(_) => {}
            }
        }
    }

    let Some((_, escape_dir, boundary_coord)) = best_primary.or(best_fallback) else {
        return;
    };

    let radius1 = voxels1.voxel_size() / 2.0;
    let escape_plane_pt = voxels1.voxel_center(boundary_coord) + escape_dir * radius1;

    #[cfg(feature = "dim2")]
    let support_dirs: [Vector; 2] = {
        let tangent = Vector::new(-escape_dir.y, escape_dir.x);
        let d_pos = (-escape_dir + tangent * 1.0e-3).normalize();
        let d_neg = (-escape_dir - tangent * 1.0e-3).normalize();
        [d_pos, d_neg]
    };
    #[cfg(feature = "dim3")]
    let support_dirs: [Vector; 1] = [-escape_dir];

    let mut chosen_pts: Vec<(Vector, Real, u32)> = Vec::new();
    for &query_dir in &support_dirs {
        let Some((deepest_in_1, leaf2)) = find_support_in_1(query_dir) else {
            continue;
        };
        let dist = (deepest_in_1 - escape_plane_pt).dot(escape_dir);
        if dist < 0.0
            && chosen_pts
                .iter()
                .all(|(existing, _, _)| (*existing - deepest_in_1).length_squared() > 1.0e-4)
        {
            chosen_pts.push((deepest_in_1, dist, leaf2));
        }
    }

    if chosen_pts.is_empty() {
        return;
    }

    let boundary_id = voxels1
        .linear_index(boundary_coord)
        .map(|vid| vid.flat_id() as u32)
        .unwrap_or_else(|| interior_vox.linear_id.flat_id() as u32);
    let primary_leaf2 = chosen_pts
        .iter()
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|x| x.2)
        .unwrap_or(0);
    let (id1, id2) = if flipped {
        (primary_leaf2, boundary_id)
    } else {
        (boundary_id, primary_leaf2)
    };
    let mut manifold = ContactManifold::with_data(id1, id2, ManifoldData::default());
    let n2_in_2 = pos12.rotation.inverse() * (-escape_dir);
    if flipped {
        manifold.local_n1 = n2_in_2;
        manifold.local_n2 = escape_dir;
    } else {
        manifold.local_n1 = escape_dir;
        manifold.local_n2 = n2_in_2;
    }

    for (deepest_in_1, dist, _) in chosen_pts {
        let p1_in_1 = deepest_in_1 - escape_dir * dist;
        let p2_in_2 = pos12.inverse_transform_point(deepest_in_1);
        let (lp1, lp2) = if flipped {
            (p2_in_2, p1_in_1)
        } else {
            (p1_in_1, p2_in_2)
        };
        manifold.points.push(TrackedContact::new(
            lp1,
            lp2,
            PackedFeatureId::UNKNOWN,
            PackedFeatureId::UNKNOWN,
            dist,
        ));
    }

    if !manifold.points.is_empty() {
        manifolds.push(manifold);
    }
}

#[derive(Copy, Clone, Debug)]
pub(crate) struct CanonicalVoxelShape {
    pub range: [IVector; 2],
    pub workspace_key: [u32; 2],
}

impl CanonicalVoxelShape {
    pub fn from_voxel(voxels: &Voxels, vox: &VoxelData) -> Self {
        let mut key_low = vox.grid_coords;
        let mut key_high = key_low;

        // NOTE: the mins/maxs here are offset by 1 so we can expand past the last voxel if it
        //       happens to also be infinite along the same axis (due to cross-voxels internal edges
        //       detection).
        let mins = voxels.domain()[0] - IVector::splat(1);
        let maxs = voxels.domain()[1];
        let counts = maxs - mins;
        let mask1 = vox.state.free_faces();

        let adjust_canon = |axis: AxisMask, i: usize, key: &mut IVector, val: Int| {
            if !mask1.contains(axis) {
                key.ivset(i, val.as_());
            }
        };

        adjust_canon(AxisMask::X_POS, 0, &mut key_high, maxs.x);
        adjust_canon(AxisMask::X_NEG, 0, &mut key_low, mins.x);
        adjust_canon(AxisMask::Y_POS, 1, &mut key_high, maxs.y);
        adjust_canon(AxisMask::Y_NEG, 1, &mut key_low, mins.y);

        #[cfg(feature = "dim3")]
        {
            adjust_canon(AxisMask::Z_POS, 2, &mut key_high, maxs.z);
            adjust_canon(AxisMask::Z_NEG, 2, &mut key_low, mins.z);
        }

        #[cfg(feature = "dim2")]
        let workspace_id = |vox: IVector| {
            let local = vox - mins;
            (local.x + local.y * counts.x) as u32
        };

        #[cfg(feature = "dim3")]
        let workspace_id = |vox: IVector| {
            let local = vox - mins;
            (local.x + local.y * counts.x + local.z * counts.x * counts.y) as u32
        };

        Self {
            range: [key_low, key_high],
            workspace_key: [workspace_id(key_low), workspace_id(key_high)],
        }
    }

    pub fn cuboid(&self, voxels: &Voxels, vox: &VoxelData, domain2_1: Aabb) -> (Vector, Cuboid) {
        let radius = voxels.voxel_size() / 2.0;
        let mut canonical_mins = voxels.voxel_center(self.range[0]);
        let mut canonical_maxs = voxels.voxel_center(self.range[1]);

        for k in 0..DIM {
            if self.range[0].ivget(k) != vox.grid_coords.ivget(k) {
                canonical_mins.vset(k, canonical_mins.vget(k).max(domain2_1.mins.vget(k)));
            }

            if self.range[1].ivget(k) != vox.grid_coords.ivget(k) {
                canonical_maxs.vset(k, canonical_maxs.vget(k).min(domain2_1.maxs.vget(k)));
            }
        }

        let canonical_half_extents = (canonical_maxs - canonical_mins) / 2.0 + radius;
        let canonical_center = canonical_mins.midpoint(canonical_maxs);
        let canonical_cube = Cuboid::new(canonical_half_extents);

        (canonical_center, canonical_cube)
    }
}
