use rapier2d::prelude::*;

struct CapHook {
    cap: Real,
}

impl PhysicsHooks for CapHook {
    fn modify_solver_contacts(&self, context: &mut ContactModificationContext) {
        let Some(rigid) = context.rigid_mut() else {
            return;
        };
        *rigid.restitution = 0.0;
        *rigid.friction = 0.0;
        for slot in rigid
            .contact_max_normal_impulses
            .iter_mut()
            .take(rigid.solver_contacts.len())
        {
            *slot = Some(self.cap);
        }
    }
}

fn step_ball_against_capped_wall(vx: Real, mass: Real, cap: Real) -> (Real, Real, Real) {
    let mut pipeline = PhysicsPipeline::new();
    let gravity = Vector::ZERO;
    let integration_parameters = IntegrationParameters::default();
    let mut islands = IslandManager::new();
    let mut broad_phase = BroadPhaseBvh::new();
    let mut narrow_phase = NarrowPhase::new();
    let mut bodies = RigidBodySet::new();
    let mut colliders = ColliderSet::new();
    let mut impulse_joints = ImpulseJointSet::new();
    let mut multibody_joints = MultibodyJointSet::new();
    let mut soft_bodies = SoftBodySet::new();
    let mut ccd_solver = CCDSolver::new();

    let wall_body = bodies.insert(RigidBodyBuilder::fixed().translation(Vector::new(5.0, 0.0)));
    let wall_collider = colliders.insert_with_parent(
        ColliderBuilder::cuboid(0.5, 10.0),
        wall_body,
        &mut bodies,
    );

    let area = std::f32::consts::PI * 0.5 * 0.5;
    let ball_body = bodies.insert(
        RigidBodyBuilder::dynamic()
            .translation(Vector::new(3.98, 0.0))
            .linvel(Vector::new(vx, 0.0)),
    );
    let ball_collider = colliders.insert_with_parent(
        ColliderBuilder::ball(0.5)
            .density(mass / area)
            .active_hooks(ActiveHooks::MODIFY_SOLVER_CONTACTS),
        ball_body,
        &mut bodies,
    );

    let hooks = CapHook { cap };
    pipeline.step(
        gravity,
        &integration_parameters,
        &mut islands,
        &mut broad_phase,
        &mut narrow_phase,
        &mut bodies,
        &mut colliders,
        &mut impulse_joints,
        &mut multibody_joints,
        &mut soft_bodies,
        &mut ccd_solver,
        &hooks,
        &(),
    );

    let mut applied_impulse = 0.0;
    if let Some(pair) = narrow_phase.contact_pair(ball_collider, wall_collider) {
        for m in pair.manifolds() {
            for pt in &m.points {
                applied_impulse += pt.data.impulse.abs();
            }
        }
    }
    let body = &bodies[ball_body];
    (body.linvel().x, body.translation().x, applied_impulse)
}

#[test]
fn heavy_ball_plows_through_max_normal_impulse_wall_losing_exact_impulse() {
    // p = 10 * 20 = 200, cap = 50 => post-step vx ~= 15.0 (dp = 50.0) and moves forward.
    let (vx_after, x_after, applied) = step_ball_against_capped_wall(20.0, 10.0, 50.0);
    assert!(
        (vx_after - 15.0).abs() < 0.25,
        "expected vx_after ~= 15.0, got {vx_after} (applied impulse={applied}, x={x_after})"
    );
    assert!(
        (applied - 50.0).abs() < 0.25,
        "expected manifold impulse ~= 50.0, got {applied}"
    );
    assert!(
        x_after > 4.0,
        "ball should advance into/through the yielded wall, got x={x_after}"
    );
}

#[test]
fn slow_ball_below_max_normal_impulse_stops_at_wall() {
    // p = 10 * 2 = 20 < cap 50 => ball stops without punching through.
    let (vx_after, _x_after, applied) = step_ball_against_capped_wall(2.0, 10.0, 50.0);
    assert!(
        vx_after.abs() <= 0.1,
        "expected slow ball to stop at wall, got vx_after={vx_after} (applied={applied})"
    );
    assert!(
        (applied - 20.0).abs() < 1.0,
        "expected applied impulse ~= 20.0, got {applied}"
    );
}
