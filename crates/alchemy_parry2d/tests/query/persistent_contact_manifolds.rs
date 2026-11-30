use parry2d::math::{IVector, Pose, Vector};
use parry2d::query::{ContactManifold, DefaultQueryDispatcher, PersistentQueryDispatcher};
use parry2d::shape::SharedShape;
use std::collections::BTreeMap;

#[test]
fn persistent_subshape_pairs_keep_their_data_as_neighbors_enter_and_leave() {
    let part = SharedShape::cuboid(0.49, 0.49);
    let row = |count| {
        SharedShape::compound(
            (0..count)
                .map(|i| {
                    (
                        Pose::from_translation(Vector::new(3.0 * i as f32, 0.0)),
                        part.clone(),
                    )
                })
                .collect(),
        )
    };
    let voxels = SharedShape::voxels(
        Vector::ONE,
        &(0..6).map(|i| IVector::new(3 * i, 0)).collect::<Vec<_>>(),
    );
    let moving = row(3);
    for fixed in [row(6), voxels] {
        let mut manifolds: Vec<ContactManifold<u64, ()>> = Vec::new();
        let mut workspace = None;
        let mut previous = BTreeMap::new();
        let mut next_tag = 1;
        let mut reused = 0;
        let mut retired = 0;
        for x in [0.0, 0.05, 3.0, 3.05, 9.0, 9.05, 60.0, 0.0] {
            DefaultQueryDispatcher
                .contact_manifolds(
                    &Pose::from_translation(Vector::new(x, 0.1)),
                    &*fixed,
                    &*moving,
                    0.1,
                    &mut manifolds,
                    &mut workspace,
                )
                .unwrap();
            let mut current = BTreeMap::new();
            for m in &mut manifolds {
                let key = (m.subshape1, m.subshape2);
                if let Some(&tag) = previous.get(&key) {
                    assert_eq!(m.data, tag);
                    reused += 1;
                } else {
                    assert_eq!(m.data, 0);
                    m.data = next_tag;
                    next_tag += 1;
                }
                assert!(current.insert(key, m.data).is_none());
            }
            retired += previous
                .keys()
                .filter(|key| !current.contains_key(*key))
                .count();
            previous = current;
        }
        assert!(reused > 0 && retired > 0);
    }
}

#[test]
fn compound_contacts_on_a_voxel_face_preserve_gaps_in_both_orders() {
    let mut cells = Vec::new();
    for y in (0..60).filter(|y| !(18..23).contains(y)) {
        cells.extend([IVector::new(0, y), IVector::new(1, y)]);
    }
    let terrain = SharedShape::voxels(Vector::ONE, &cells);
    let foot = SharedShape::cuboid(0.25, 0.25);
    let feet = SharedShape::compound([8.5, 20.5, 44.5].into_iter().map(|y| {
        (Pose::from_translation(Vector::new(0.0, y)), foot.clone())
    }).collect());

    for flipped in [false, true] {
        let mut manifolds: Vec<ContactManifold<(), ()>> = Vec::new();
        let mut workspace = None;
        for offset in [0.0, 6.0, 0.0] {
            let pose = Pose::from_translation(Vector::new(2.2, offset));
            let (relative, a, b) = if flipped {
                (pose.inverse(), &feet, &terrain)
            } else {
                (pose, &terrain, &feet)
            };
            DefaultQueryDispatcher.contact_manifolds(
                &relative, &**a, &**b, 0.05, &mut manifolds, &mut workspace,
            ).unwrap();
            let mut touching = [false; 3];
            for manifold in &manifolds {
                if manifold.points.iter().any(|p| p.dist < 0.0) {
                    let foot_id = if flipped { manifold.subshape1 } else { manifold.subshape2 };
                    touching[foot_id as usize] = true;
                }
            }
            assert_eq!(touching, [true, offset != 0.0, true]);
        }
    }
}
