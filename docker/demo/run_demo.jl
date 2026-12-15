# Headless demo driver for DifferentiableCollisions.jl (DCOL, ICRA 2023).
#
# Runs, each in its own Julia process:
#   tests     - the upstream test suite (test/runtests.jl)
#   timing    - Table I: average proximity (evaluate) and jacobian (differentiate) times
#   piano     - examples/trajectory_optimization/piano_mover.jl
#   quadrotor - examples/trajectory_optimization/cluttered_hallway_quadrotor.jl
#   cone      - examples/trajectory_optimization/cone_through_wall.jl
#   contact   - examples/contact_physics/ncp_contact_simulation.jl
# and prints "[demo] RESULT: PASS" if every selected part passed.
#
# Env: DEMO_PARTS (space-separated subset), DEMO_OUT (output dir, default: temp dir).

using Printf

const REPO = normpath(joinpath(@__DIR__, "..", ".."))
const HERE = @__DIR__
const ALL_PARTS = ["tests", "timing", "piano", "quadrotor", "cone", "contact"]

parts = split(get(ENV, "DEMO_PARTS", join(ALL_PARTS, " ")))
outdir = get(ENV, "DEMO_OUT", "")
outdir = isempty(outdir) ? mktempdir(; cleanup = false) : mkpath(outdir)
println("[demo] repo: ", REPO)
println("[demo] parts: ", join(parts, " "))
println("[demo] output dir: ", outdir)

julia = Base.julia_cmd()
results = Tuple{String,Bool,Float64,String}[]

function run_part(part)
    cmd = if part == "tests"
        `$julia --color=no -e "cd(joinpath(ARGS[1], \"test\")); include(joinpath(ARGS[1], \"test\", \"runtests.jl\"))" $REPO`
    elseif part == "timing"
        `$julia --color=no $(joinpath(HERE, "timing.jl"))`
    else
        `$julia --color=no $(joinpath(HERE, "run_example.jl")) $part`
    end
    logfile = joinpath(outdir, part * ".log")
    println("\n[demo] ===== $part =====")
    t0 = time()
    ok = true
    open(logfile, "w") do io
        p = run(pipeline(ignorestatus(cmd); stdout = io, stderr = io))
        ok = success(p)
    end
    dt = time() - t0
    out = read(logfile, String)
    # echo the lines that carry the outcome
    keep = filter(l -> occursin(r"\[demo\]|Test Summary|^\S.*\|\s+\d|Error|error|convio|success!", l),
                  split(out, '\n'))
    foreach(println, keep[max(1, end - 40):end])
    if part != "tests" && part != "timing"
        ok &= occursin("[demo] $part: PASS", out)
    end
    i = findlast(l -> startswith(l, "[demo] $part:"), keep)
    detail = i === nothing ? (isempty(keep) ? "" : strip(String(keep[end]))) : String(keep[i])
    @printf("[demo] part %s: %s (%.1f s)\n", part, ok ? "PASS" : "FAIL", dt)
    push!(results, (part, ok, dt, detail))
end

for part in parts
    part in ALL_PARTS || error("unknown part $part (choose from $(join(ALL_PARTS, ' ')))")
    run_part(part)
end

open(joinpath(outdir, "summary.txt"), "w") do io
    for (part, ok, dt, detail) in results
        @printf(io, "%-10s %s %7.1f s  %s\n", part, ok ? "PASS" : "FAIL", dt, detail)
    end
end
println("\n[demo] ===== summary =====")
print(read(joinpath(outdir, "summary.txt"), String))
allok = all(r -> r[2], results)
println("[demo] RESULT: ", allok ? "PASS" : "FAIL")
exit(allok ? 0 : 1)
