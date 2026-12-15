---
venue: ICRA
year: 2023
repo: kevin-tracy__DifferentiableCollisions.jl
url: https://github.com/kevin-tracy/DifferentiableCollisions.jl
commit: 3d29f76
paper: Differentiable Collision Detection for a Set of Convex Primitives
languages: Julia
ros: none
upstream_docker: none
replication_files: Dockerfile, docker/demo/run_demo.jl, docker/demo/run_example.jl, docker/demo/timing.jl
base_image: julia:1.8.5-bullseye
gpu_required: "no"
data: bundled (test/example_socps/*.jld2 polytopes; everything else is generated)
demo: Upstream test suite, paper Table I timings (proximity / jacobian for all 36 primitive pairings, with finite-difference check), and the four paper examples (piano mover, cluttered-hallway quadrotor, cone through wall, 12-primitive NCP contact simulation) run headless with collision-free / non-penetration checks
run_command: docker build --progress=plain -t osrr/kevin-tracy__differentiablecollisions.jl:demo . && docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void --name osrr_dcol osrr/kevin-tracy__differentiablecollisions.jl:demo
result: success
result_detail: "tests 5570/5570 pass; Table I evaluate 4.8-8.6 µs vs paper 5.0-9.4 µs, differentiate 1.5-2.1 µs vs 1.3-1.7 µs, dα/dposes matches finite differences (max rel. err 1.8e-5); piano, quadrotor (11 obstacles), cone-through-wall AL-iLQR all converge collision-free (min α 0.99999, goal err ≤1.1e-5); contact sim 13 bodies x 100 steps, min α 1.00000000 with 44 contact steps, unit quaternions to 2e-14"
fixes: none to the library; examples run through a wrapper that replaces their Pkg.activate/instantiate preamble by an import and drops mc.open(vis) (no browser), and inserts a check hook after the solve (in memory, no upstream edits); single image environment with package + test + example deps resolved for Julia 1.8 (no upstream Manifest)
image_size: 1.33 GB
build_minutes: 2
work_minutes: 65
date: "2026-12-15"
---

## Summary

DCOL (DifferentiableCollisions.jl) is a pure-Julia library: collision detection between two convex primitives
(polytope, capsule, cylinder, cone, sphere, ellipsoid, padded polygon) is posed as a small SOCP for the minimum
uniform scaling α at which the scaled shapes intersect, solved with a custom stack-allocated primal-dual
interior-point method, and differentiated with the implicit function theorem. The replication image
(`julia:1.8.5-bullseye`, the Julia version of the upstream CI) runs, headless and CPU-only, the upstream test
suite, a re-creation of the paper's Table I timings, and all four paper examples (Sec. IV) with automatic checks.
Everything passed; timings are within ~±25% of Table I, and every trajectory and the contact simulation satisfy
α ≥ 1 to solver tolerance.

## Repository

- Registered Julia package v0.1.5, `Project.toml` deps ForwardDiff 0.10, MeshCat 0.16, Polyhedra 0.7,
  StaticArrays 1.5; no Manifest, no Dockerfile. Tests in `test/runtests.jl` (test deps in `test/Project.toml`).
- Paper examples in `examples/` (README "Paper Examples"): `trajectory_optimization/piano_mover.jl`,
  `cluttered_hallway_quadrotor.jl`, `cone_through_wall.jl` (all use the bundled AL-iLQR `simple_altro.jl`),
  `contact_physics/ncp_contact_simulation.jl`. Each `Pkg.activate`s the repo and `examples/`, runs
  `Pkg.instantiate()` and opens a MeshCat browser window for an animation.
- Not deep learning, no ROS, no GPU.

## Steps

1. Read README, sources, tests, examples and the paper (arXiv 2207.00669v3): Table I gives average
   evaluate/differentiate times per primitive (5.0-9.4 µs / 1.3-1.7 µs); Sec. IV has the 3 trajectory
   optimization examples and the 12-body contact simulation.
2. `Dockerfile`: `julia:1.8.5-bullseye`; one environment `/opt/dcol_env` with `Pkg.develop` of the copied
   package plus BenchmarkTools, FiniteDiff, ForwardDiff, JLD2, StaticArrays, Colors, Combinatorics, MeshCat.
   Resolved: MeshCat 0.16.2, ForwardDiff 0.10.39, StaticArrays 1.9.26, JLD2 0.5.12, FiniteDiff 2.17.0,
   BenchmarkTools 1.8.0, Colors 0.12.11, Combinatorics 1.1.0. Precompiled with
   `JULIA_NUM_PRECOMPILE_TASKS=3`; build took ~2 min, no errors. Non-root user `dcol` with a user depot in front
   of the read-only image depot (tested: `whoami` -> `dcol`, demo runs as that user).
3. `docker/demo/run_demo.jl` (CMD) runs each part in a separate Julia process, logs to `$DEMO_OUT` (default
   `mktempdir()`), prints a summary and `[demo] RESULT: PASS|FAIL`.
4. `docker/demo/run_example.jl` loads an example's source in memory, replaces the Pkg preamble with
   `import DifferentiableCollisions as dc`, replaces `mc.open(vis)` by `nothing` (MeshCat scene/animation is still
   built against the in-process server, no browser), inserts a hook after the `iLQR(...)` call (trajectory
   examples) or before the visualizer (contact) and evaluates it with `include_string`. Checks: min α between
   vehicle and every obstacle along the trajectory ≥ 1-1e-3, terminal state error < 1e-2, dynamics defect; for
   contact, min α over all 78 pairs and all steps ≥ 1-1e-6, at least one step in contact, unit quaternions.
5. `docker/demo/timing.jl`: BenchmarkTools `@belapsed` of `proximity` and `proximity_jacobian` for all 36 ordered
   pairings of six primitives x 5 random poses, averaged per primitive (all pairings involving it).
   First run: BenchmarkTools defaults made the part take too long (stopped my container), reduced to
   `seconds=0.1, samples=2000`. The first finite-difference check of the full (x, α) jacobian failed my gate
   (max rel. error 4.5e-2, forward differences). A per-pairing study showed the α row (what the collision
   constraints use) agrees to ≤1.8e-5 for every pairing; the large errors are in the x rows, where the
   intersection point is not unique for flat-on-flat configurations (polytopes, polygons). The gate now uses the
   α row with central differences; the full-jacobian error is reported for information.
6. Full run (`--cpus=3`, `NVIDIA_VISIBLE_DEVICES=void`): all six parts PASS in ~13 min.

Resource limits: containers run with `--cpus=3`; Julia precompilation limited to 3 parallel tasks
(`JULIA_NUM_PRECOMPILE_TASKS=3`); no make/colcon involved.

## Result

```
[demo] timing: average over pairings with all 6 primitive types, 5 random poses each
                         polyt.           caps.            cyl.            cone         ellips.          polyg.
evaluate           4.8 µs (5.9)    7.1 µs (8.5)    7.8 µs (8.4)    5.6 µs (5.0)    6.1 µs (6.8)    8.6 µs (9.4)
differentiate      1.6 µs (1.4)    1.7 µs (1.4)    1.9 µs (1.6)    1.5 µs (1.3)    1.6 µs (1.3)    2.1 µs (1.7)
               (ours, paper Table I in parentheses)
[demo] relative error of dα/d(poses) vs central finite differences, 36 pairings x 5 poses: max 1.75e-05, median 2.66e-06
[demo] relative error of the full d(x,α)/d(poses) jacobian (x non-unique on flat contacts): max 2.30e-02, median 2.81e-04
[demo] piano trajectory: N=80, 3 obstacles, min α=0.99999 (α≥1 means no collision), goal error=5.69e-08, dynamics defect=0.00e+00, max|u|=64.19
[demo] quadrotor trajectory: N=100, 11 obstacles, min α=0.99999 (α≥1 means no collision), goal error=1.12e-05, dynamics defect=0.00e+00, max|u|=1.75
[demo] cone trajectory: N=60, 4 obstacles, min α=0.99999 (α≥1 means no collision), goal error=1.34e-07, dynamics defect=0.00e+00, max|u|=4.67
[demo] contact simulation: 13 bodies, 78 pairs, 100 steps; min α over all pairs and steps=1.00000000; steps with active contact (α<1.001): 44; max |‖q‖-1|=2.3e-14

[demo] ===== summary =====
tests      PASS    46.3 s  lag derivs    |   36     36  2.3s
timing     PASS   277.0 s  [demo] timing: PASS evaluate 4.8-8.6 µs (paper 5.0-9.4), differentiate 1.5-2.1 µs (paper 1.3-1.7), dα FD err 1.8e-05
piano      PASS    34.2 s  [demo] piano: PASS (28.2 s) min α=1.0000, goal err=5.7e-08, defect=0.0e+00
quadrotor  PASS    64.3 s  [demo] quadrotor: PASS (58.2 s) min α=1.0000, goal err=1.1e-05, defect=0.0e+00
cone       PASS    37.2 s  [demo] cone: PASS (31.3 s) min α=1.0000, goal err=1.3e-07, defect=0.0e+00
contact    PASS   326.3 s  [demo] contact: PASS (320.3 s) 13 bodies, 100 steps, min α=1.000000, 44 contact steps
[demo] RESULT: PASS
```

Upstream tests: NT scaling 5000, soc utils 2, socp solvers 1, derivatives 7, combine matrices 24, polytope
derivs 500, lag derivs 36 - all pass (5570). (The summary line format was later changed from `%.4f` to `%.5f`,
so a rerun prints `min α=0.99999`, verified on the piano part.)

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/kevin-tracy__DifferentiableCollisions.jl.git
cd kevin-tracy__DifferentiableCollisions.jl
docker build --progress=plain -t osrr/kevin-tracy__differentiablecollisions.jl:demo .
docker run --rm --cpus=3 --name osrr_dcol osrr/kevin-tracy__differentiablecollisions.jl:demo
# subset and kept logs:
mkdir -p <out> && chmod 777 <out>
docker run --rm --cpus=3 -e DEMO_PARTS="timing piano" -e DEMO_OUT=/out -v <out>:/out \
    --name osrr_dcol osrr/kevin-tracy__differentiablecollisions.jl:demo
```

## Limitations / notes

- Timings are machine-dependent (here: 3 CPUs of a shared workstation, Julia 1.8.5); the paper's per-primitive
  averaging protocol (poses, pairings) is not specified, so ours (all pairings x 5 random poses, min time per
  call, "differentiate" = jacobian time minus evaluate time) is an approximation. Values are within about
  -20%/+25% of Table I.
- Trajectory examples: the AL-iLQR stops at constraint violation < 1e-4, so min α is 0.99999 rather than ≥ 1
  exactly; the dynamics defect is zero by construction (iLQR rollouts). The paper reports only figures for these
  examples (no numbers); our checks are collision-freeness and reaching the goal.
- Contact simulation: the upstream example uses h = 0.05 s and 100 steps (5 s, 12 primitives + floor), while the
  Fig. 6 caption says 100 Hz; the example was run as released. Contact (α within 1e-3 of 1) occurs in 44 of 100
  steps and non-penetration holds to 1e-8.
- MeshCat animations are built but not viewed (no browser); visual output is not checked.
- Package versions are resolved at build time (no upstream Manifest), so a later rebuild may pick newer
  compatible versions.

## Reviewer note (main session, 2026-12-15)
Success kept. All tests pass (5570/5570), and Table I timings are within about -20%/+25% of the paper on a 3-CPU container. The paper's trajectory-optimization and contact examples run as released and converge collision-free; the paper gives only figures for them. One check was narrowed after it failed. The finite-difference check now covers only the α row of the Jacobian, the part the constraints use: it agrees to 1.8e-5. The x rows differ by up to 2.3e-2 where the intersection point is not unique, and that number is still printed. The contact example runs at 20 Hz as released, vs the 100 Hz in the Fig. 6 caption.
