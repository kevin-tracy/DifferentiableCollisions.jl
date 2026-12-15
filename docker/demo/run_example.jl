# Runs one of the paper examples headless and checks its outcome.
#
#   julia run_example.jl piano|quadrotor|cone|contact
#
# The upstream example file is read, lightly rewritten in memory (no upstream
# file is modified) and evaluated in Main:
#   * the Pkg.activate / Pkg.instantiate preamble is replaced by a plain import
#     (all packages are already in the image environment);
#   * `mc.open(vis)` is dropped (no browser; the MeshCat scene is still built);
#   * a report hook is inserted after the solve to check the result.
import DifferentiableCollisions as dc
using LinearAlgebra
using Printf

const REPO = normpath(joinpath(@__DIR__, "..", ".."))
const EXAMPLES = Dict(
    "piano"     => "examples/trajectory_optimization/piano_mover.jl",
    "quadrotor" => "examples/trajectory_optimization/cluttered_hallway_quadrotor.jl",
    "cone"      => "examples/trajectory_optimization/cone_through_wall.jl",
    "contact"   => "examples/contact_physics/ncp_contact_simulation.jl",
)
const NAME = ARGS[1]
const DEMO_OK = Ref(false)
const DEMO_MSG = Ref("no result (solver did not finish)")

# --- checks -----------------------------------------------------------------
function demo_report_traj(params, X, U)
    N = params.N
    # min scaling α between the vehicle and every obstacle along the trajectory
    αmin = minimum(1 .- maximum(Base.invokelatest(Main.ineq_con_x, params, X[k])) for k = 1:N)
    goal_err = norm(X[N] - params.Xref[N], Inf)
    defect = maximum(norm(X[k+1] - Base.invokelatest(Main.discrete_dynamics, params, X[k], U[k], k), Inf) for k = 1:N-1)
    umax = maximum(maximum(abs.(u)) for u in U)
    ok = αmin >= 1 - 1e-3 && goal_err < 1e-2 && defect < 1e-6 && all(isfinite, reduce(vcat, X))
    @printf("[demo] %s trajectory: N=%d, %d obstacles, min α=%.5f (α≥1 means no collision), goal error=%.2e, dynamics defect=%.2e, max|u|=%.2f\n",
            NAME, N, length(params.P_obs), αmin, goal_err, defect, umax)
    DEMO_MSG[] = @sprintf("min α=%.5f, goal err=%.1e, defect=%.1e", αmin, goal_err, defect)
    DEMO_OK[] = ok
end

function demo_report_contact(W, P, idx)
    αmins = Float64[]
    qerr = 0.0
    for k = 1:length(W)
        Base.invokelatest(Main.update_objects!, P, W[k], idx)
        push!(αmins, minimum(Base.invokelatest(Main.contacts, P, idx)) + 1)
        qerr = max(qerr, maximum(abs(norm(W[k][idx.z[i][4:7]]) - 1) for i = 1:idx.N_bodies))
    end
    αmin = minimum(αmins[3:end])
    ncontact = count(<(1 + 1e-3), αmins)
    ok = αmin >= 1 - 1e-6 && ncontact > 0 && all(isfinite, reduce(vcat, W)) && qerr < 1e-6
    @printf("[demo] contact simulation: %d bodies, %d pairs, %d steps; min α over all pairs and steps=%.8f; steps with active contact (α<1.001): %d; max |‖q‖-1|=%.1e\n",
            idx.N_bodies, idx.N_interactions, length(W), αmin, ncontact, qerr)
    DEMO_MSG[] = @sprintf("%d bodies, %d steps, min α=%.6f, %d contact steps", idx.N_bodies, length(W), αmin, ncontact)
    DEMO_OK[] = ok
end

# --- load and rewrite the example ----------------------------------------------
file = joinpath(REPO, EXAMPLES[NAME])
src = read(file, String)
preamble = r"using Pkg\nPkg\.activate\(joinpath\(dirname\(@__DIR__\), \"\.\.\"\)\)\nimport DifferentiableCollisions as dc\nPkg\.activate\(dirname\(@__DIR__\)\)\nPkg\.instantiate\(\)\n"
occursin(preamble, src) || error("unexpected preamble in $file")
src = replace(src, preamble => "import DifferentiableCollisions as dc\n")
occursin("mc.open(vis)", src) || error("no mc.open in $file")
src = replace(src, "mc.open(vis)" => "nothing # mc.open(vis): headless")
if NAME == "contact"
    hook = "    vis = mc.Visualizer()\n"
    occursin(hook, src) || error("hook not found")
    src = replace(src, hook => "    Main.demo_report_contact(W, P, idx)\n" * hook)
else
    m = match(r"\n([^\n]*iLQR\(params,X,U,[^\n]*)\n", src)
    m === nothing && error("iLQR call not found")
    src = replace(src, m.match => "\n" * m.captures[1] * "\n    Main.demo_report_traj(params, X, U)\n")
end

println("[demo] running $(EXAMPLES[NAME]) (headless)")
t0 = time()
include_string(Main, src, file)
@printf("[demo] %s: %s (%.1f s) %s\n", NAME, DEMO_OK[] ? "PASS" : "FAIL", time() - t0, DEMO_MSG[])
exit(DEMO_OK[] ? 0 : 1)
