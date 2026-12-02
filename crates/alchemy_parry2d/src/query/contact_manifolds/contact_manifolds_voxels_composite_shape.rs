use super::contact_manifold::ManifoldOrder;
use crate::bounding_volume::{Aabb, BoundingVolume};
use crate::math::{Pose, Real, Vector};
use crate::query::details::{
    push_interior_voxel_escape_manifold, update_best_interior_voxel, CanonicalVoxelShape,
    VoxelsShapeContactManifoldsWorkspace, VoxelsShapeSubDetector,
};
use crate::query::{
    ContactManifold, ContactManifoldsWorkspace, PersistentQueryDispatcher, PointQuery,
    TypedWorkspaceData, WorkspaceData,
};
use crate::shape::{CompositeShape, Cuboid, Shape, SupportMap, VoxelData, VoxelType, Voxels};
use crate::utils::hashmap::Entry;
use crate::utils::PoseOpt;
use alloc::{boxed::Box, vec::Vec};
use arrayvec::ArrayVec;

impl WorkspaceData for VoxelsShapeContactManifoldsWorkspace<3> {
    fn as_typed_workspace_data(&self) -> TypedWorkspaceData<'_> {
        TypedWorkspaceData::VoxelsCompositeShapeContactManifoldsWorkspace(self)
    }

    fn clone_dyn(&self) -> Box<dyn WorkspaceData> {
        Box::new(self.clone())
    }
}

/// Computes the contact manifold between voxels and a composite shape, both represented as a `Shape` trait-object.
pub fn contact_manifolds_voxels_composite_shape_shapes<ManifoldData, ContactData>(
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
    if let (Some(voxels1), Some(shape2)) = (shape1.as_voxels(), shape2.as_composite_shape()) {
        contact_manifolds_voxels_composite_shape(
            dispatcher, pos12, voxels1, shape2, prediction, manifolds, workspace, false,
        );
    } else if let (Some(shape1), Some(voxels2)) = (shape1.as_composite_shape(), shape2.as_voxels())
    {
        contact_manifolds_voxels_composite_shape(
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

/// Computes the contact manifold between voxels and a composite shape.
pub fn contact_manifolds_voxels_composite_shape<ManifoldData, ContactData>(
    dispatcher: &dyn PersistentQueryDispatcher<ManifoldData, ContactData>,
    pos12: &Pose,
    voxels1: &Voxels,
    shape2: &dyn CompositeShape,
    prediction: Real,
    manifolds: &mut Vec<ContactManifold<ManifoldData, ContactData>>,
    workspace: &mut Option<ContactManifoldsWorkspace>,
    flipped: bool,
) where
    ManifoldData: Default + Clone,
    ContactData: Default + Copy,
{
    VoxelsShapeContactManifoldsWorkspace::<3>::ensure_exists(workspace);
    let workspace: &mut VoxelsShapeContactManifoldsWorkspace<3> =
        workspace.as_mut().unwrap().0.downcast_mut().unwrap();
    let new_timestamp = !workspace.timestamp;
    workspace.timestamp = new_timestamp;

    let mut order = ManifoldOrder::new();
    let bvh2 = shape2.bvh();
    let deformable = shape2.is_deformable();

    let radius1 = voxels1.voxel_size() / 2.0;

    let aabb1 = voxels1.local_aabb();
    // Include speculative contacts when the two shapes are not yet overlapping.
    let tight_aabb2_1 = shape2.bvh().root_aabb().transform_by(pos12);
    let tight_center2_1 = tight_aabb2_1.center();
    let tight_half2_1 = tight_aabb2_1.half_extents();
    let aabb2_1 = tight_aabb2_1.loosened(prediction);
    let domain2_1 = Aabb {
        mins: aabb2_1.mins - radius1 * 10.0,
        maxs: aabb2_1.maxs + radius1 * 10.0,
    };

    let mut best_interior: Option<(VoxelData, Real)> = None;
    let intersection_aabb1_opt = aabb1.intersection(&aabb2_1);

    if let Some(intersection_aabb1) = intersection_aabb1_opt {
        let mut surface = voxels1.voxels_intersecting_local_aabb(&intersection_aabb1)
            .filter(|v| {
                let vtype = v.state.voxel_type();
                if vtype == VoxelType::Empty {
                    return false;
                }
                if vtype == VoxelType::Interior {
                    if !deformable {
                        let vox_aabb_2 = Aabb::from_half_extents(v.center, radius1).transform_by(&pos12.inverse());
                        if bvh2.intersect_aabb(&vox_aabb_2).next().is_some() {
                            update_best_interior_voxel(
                                &mut best_interior,
                                v,
                                tight_center2_1,
                                tight_half2_1,
                                radius1,
                            );
                        }
                    }
                    return false;
                }
                true
            })
            .map(|v| (CanonicalVoxelShape::from_voxel(voxels1, &v), v))
            .peekable();
        let mut centers = ArrayVec::<Vector, 16>::new();
        while let Some((canon1, vox1)) = surface.next() {
            // Consecutive voxels with the same expanded faces query the same leaves.
            // Keep their individual centers: even on one plane there can be gaps.
            centers.clear();
            centers.push(vox1.center);
            while !centers.is_full() {
                let Some((_, next)) = surface.next_if(|(canon, next)| {
                    canon.range == canon1.range && next.state.free_faces() == vox1.state.free_faces()
                }) else { break };
                centers.push(next.center);
            }
            let (canonical_center1, canonical_shape1) = canon1.cuboid(voxels1, &vox1, domain2_1);
            let canonical_pose12 = Pose::from_translation(-canonical_center1) * pos12;

            let mut detect_hit = |leaf2: u32| {
                let key = [canon1.workspace_key[0], canon1.workspace_key[1], leaf2];

                // TODO: could we refactor the workspace system between Voxels, HeightField, and CompoundShape?
                //       (and maybe TriMesh too but it's using a different approach).
                let (sub_detector, manifold_updated) =
                    match workspace.sub_detectors.entry(key.into()) {
                        Entry::Occupied(entry) => {
                            let sub_detector = entry.into_mut();

                            if sub_detector.timestamp != new_timestamp {
                                *sub_detector = VoxelsShapeSubDetector {
                                    manifold_id: order.reuse(manifolds, sub_detector.manifold_id),
                                    timestamp: new_timestamp,
                                    selected_contacts: 0,
                                };

                                (sub_detector, false)
                            } else {
                                (sub_detector, true)
                            }
                        }
                        Entry::Vacant(entry) => {
                            let vox_id = vox1.linear_id.flat_id() as u32;
                            let (id1, id2) = if flipped {
                                (leaf2, vox_id)
                            } else {
                                (vox_id, leaf2)
                            };
                            let id = order.insert(manifolds, ContactManifold::with_data(
                                id1,
                                id2,
                                ManifoldData::default(),
                            ));

                            (entry.insert(VoxelsShapeSubDetector {
                                manifold_id: id,
                                selected_contacts: 0,
                                timestamp: new_timestamp,
                            }), false)
                        }
                    };

                /*
                 * Update the contact manifold if needed.
                 */
                let manifold = &mut manifolds[sub_detector.manifold_id];

                // Repeated voxels can reference the same canonical manifold. Once
                // every point is selected, further visits cannot change its mask.
                if manifold_updated && sub_detector.selected_contacts.count_ones() as usize == manifold.points.len() {
                    return;
                }

                shape2.map_part_at(leaf2, &mut |part_pos2, part_shape2, _| {
                    let relative_pos12 = part_pos2.prepend_to(&canonical_pose12);

                    if !manifold_updated {
                        if deformable {
                            manifold.mark_shapes_deformed();
                        }

                        // If we already computed contacts in the previous simulation step, their
                        // local points are relative to the previously calculated canonical shape
                        // which might not have the same local center as the one computed in this
                        // step (because it’s based on the position of shape2 relative to voxels1).
                        // So we need to adjust the local points to account for the position difference
                        // and keep the point at the same "canonical-shape-space" location as in the previous frame.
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
                            manifold.set_subshape_pos1(part_pos2.copied());
                            manifold
                                .set_subshape_pos2(Some(Pose::from_translation(canonical_center1)));
                            let _ = dispatcher.contact_manifold_convex_convex(
                                &relative_pos12.inverse(),
                                part_shape2,
                                &canonical_shape1,
                                None,
                                None,
                                prediction,
                                manifold,
                            );
                        } else {
                            manifold
                                .set_subshape_pos1(Some(Pose::from_translation(canonical_center1)));
                            manifold.set_subshape_pos2(part_pos2.copied());
                            let _ = dispatcher.contact_manifold_convex_convex(
                                &relative_pos12,
                                &canonical_shape1,
                                part_shape2,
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
                        if sub_detector.selected_contacts & (1 << i) != 0 {
                            continue;
                        }
                        let point = if flipped {
                            manifold.subshape_pos2().transform_point(pt.local_p2)
                        } else {
                            manifold.subshape_pos1().transform_point(pt.local_p1)
                        };
                        // Reject a penetration through the interior of the expanded cuboid.
                        // Both the distance and the containment test must pass on the same voxel.
                        let support = (pt.dist < 0.0).then(|| {
                            let local = Cuboid::new(radius1).local_support_point(-penetration_dir1);
                            let opposite = part_shape2.as_support_map().expect("Unsupported collision pair.")
                                .support_point(&relative_pos12, penetration_dir1) + canonical_center1;
                            (local, opposite)
                        });
                        let selected = centers.iter().any(|&center| {
                            test_voxel.contains_local_point(point - center)
                                && support.is_none_or(|(local, opposite)| {
                                    (opposite - (local + center)).dot(-penetration_dir1) < pt.dist
                                })
                        });
                        if selected {
                            sub_detector.selected_contacts |= 1 << i;
                        }
                    }
                });
            };

            // The composite-leaf traversal must use the same prediction band.
            let canon_aabb1_2 = canonical_shape1.compute_aabb(&canonical_pose12.inverse()).loosened(prediction);

            for leaf_id in bvh2.intersect_aabb(&canon_aabb1_2) {
                detect_hit(leaf_id);
            }
        }
    }

    order.finish(manifolds);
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
        if let (Some((interior_vox, _)), Some(intersection_aabb1)) =
            (best_interior, intersection_aabb1_opt)
        {
            let composite_aabb1_2 = intersection_aabb1.transform_by(&pos12.inverse());
            push_interior_voxel_escape_manifold(
                voxels1,
                pos12,
                &interior_vox,
                flipped,
                |dir_in_1| {
                    let mut best_pt: Option<(Vector, Real, u32)> = None;
                    for leaf_id in bvh2.intersect_aabb(&composite_aabb1_2) {
                        shape2.map_part_at(leaf_id, &mut |part_pos2, part_shape2, _| {
                            if let Some(sm2) = part_shape2.as_support_map() {
                                let part_pose12 = part_pos2.prepend_to(pos12);
                                let pt = sm2.support_point(&part_pose12, dir_in_1);
                                let proj = pt.dot(dir_in_1);
                                if best_pt.is_none_or(|(_, best_proj, _)| proj > best_proj) {
                                    best_pt = Some((pt, proj, leaf_id));
                                }
                            }
                        });
                    }
                    best_pt.map(|(pt, _, leaf_id)| (pt, leaf_id))
                },
                manifolds,
            );
        }
    }
}
