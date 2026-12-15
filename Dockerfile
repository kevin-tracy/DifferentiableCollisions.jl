# DifferentiableCollisions.jl (DCOL, ICRA 2023) -- headless replication image
#
# "Differentiable Collision Detection for a Set of Convex Primitives"
# (Tracy, Howell, Manchester). Pure Julia, CPU only, no data download.
#
# Build (at most 3 parallel precompile jobs):
#   docker build --progress=plain -t osrr/kevin-tracy__differentiablecollisions.jl:demo .
# Run the headless demo (unit tests + Table I timings + the four paper
# examples with the MeshCat visualizer disabled), ends with
# "[demo] RESULT: PASS|FAIL":
#   docker run --rm --cpus=3 --name osrr_dcol osrr/kevin-tracy__differentiablecollisions.jl:demo
# (about 13 min on 3 CPUs; on hosts whose default runtime is nvidia add
#  -e NVIDIA_VISIBLE_DEVICES=void, no GPU is used).
# Select parts (tests, timing, piano, quadrotor, cone, contact):
#   docker run --rm --cpus=3 --name osrr_dcol -e DEMO_PARTS="timing piano" \
#       osrr/kevin-tracy__differentiablecollisions.jl:demo
# Outputs (per-example logs, summary.txt) go to $DEMO_OUT (default: a fresh
# temporary directory); mount a volume and set DEMO_OUT to keep them.
FROM julia:1.8.5-bullseye

ENV JULIA_DEPOT_PATH=/opt/julia_depot \
    JULIA_PROJECT=/opt/dcol_env \
    JULIA_NUM_PRECOMPILE_TASKS=3 \
    JULIA_PKG_PRECOMPILE_AUTO=0

# Package sources first, so the dependency layer is cached.
WORKDIR /opt/DifferentiableCollisions
COPY Project.toml ./
COPY src ./src

# One environment with the package (dev'ed from /opt), its test deps
# (test/Project.toml) and the example deps (examples/Project.toml).
RUN mkdir -p /opt/dcol_env \
    && julia -e 'using Pkg; \
        Pkg.develop(path="/opt/DifferentiableCollisions"); \
        Pkg.add(["BenchmarkTools", "FiniteDiff", "ForwardDiff", "JLD2", "StaticArrays", \
                 "Colors", "Combinatorics", "MeshCat"]); \
        Pkg.precompile(); Pkg.status()' \
    && julia -e 'import DifferentiableCollisions; println("DifferentiableCollisions loaded OK")'

COPY . .
RUN julia -e 'using Pkg; Pkg.precompile()' \
    && chmod -R a+rX /opt/julia_depot /opt/dcol_env /opt/DifferentiableCollisions \
    && useradd -m -u 1000 dcol

USER dcol
# User depot first (new compile caches), read-only image depot second.
ENV JULIA_DEPOT_PATH=/home/dcol/.julia:/opt/julia_depot
WORKDIR /home/dcol
CMD ["julia", "/opt/DifferentiableCollisions/docker/demo/run_demo.jl"]
