# Table I of the paper: average DCOL computation times per primitive.
# For every primitive type, the time of `proximity` (evaluate) and the extra
# time of `proximity_jacobian` over `proximity` (differentiate) are averaged
# over all pairings with the six primitive types at random poses.
# Also checks, for every pairing, the jacobian against central finite differences:
# the α row (what the collision constraints α ≥ 1 use) and the full (x, α) jacobian
# (x is not unique for flat-on-flat contacts, so its error is reported only).
import DifferentiableCollisions as dc
using BenchmarkTools
using LinearAlgebra
using Printf
using StaticArrays
import FiniteDiff
import Random

Random.seed!(1234)
const NPOSES = parse(Int, get(ENV, "DEMO_TIMING_POSES", "5"))
const PAPER_EVAL = [5.9, 8.5, 8.4, 5.0, 6.8, 9.4]
const PAPER_DIFF = [1.4, 1.4, 1.6, 1.3, 1.3, 1.7]
const NAMES = ["polyt.", "caps.", "cyl.", "cone", "ellips.", "polyg."]

function make(i)
    if i == 1
        dc.create_rect_prism(1.0, 2.0, 1.5; attitude = :quat)[1]
    elseif i == 2
        dc.Capsule(0.4, 1.5)
    elseif i == 3
        dc.Cylinder(0.6, 1.8)
    elseif i == 4
        dc.Cone(2.0, deg2rad(22))
    elseif i == 5
        dc.Ellipsoid(SMatrix{3,3}(Diagonal(SA[1 / 0.8^2, 1 / 1.1^2, 1 / 0.5^2])))
    else
        dc.Polygon(dc.create_n_sided(6, 0.7)..., 0.15)
    end
end

randpose!(P) = (P.r = 2.0 * (@SVector randn(3)); P.q = normalize(@SVector randn(4)); P)

function fd_check(P1, P2)
    # finite-difference check of d(x, α)/d(r1, q1, r2, q2)
    α, x, J = dc.proximity_jacobian(P1, P2; pdip_tol = 1e-10)
    r1, q1, r2, q2 = P1.r, P1.q, P2.r, P2.q
    f = function (v)
        P1.r = SVector{3}(v[1:3]); P1.q = SVector{4}(v[4:7])
        P2.r = SVector{3}(v[8:10]); P2.q = SVector{4}(v[11:14])
        a, xx = dc.proximity(P1, P2; pdip_tol = 1e-10)
        [xx; a]
    end
    Jfd = FiniteDiff.finite_difference_jacobian(f, Vector([r1; q1; r2; q2]), Val(:central))
    P1.r, P1.q, P2.r, P2.q = r1, q1, r2, q2
    norm(J[4, :] - Jfd[4, :]) / max(1.0, norm(J[4, :])), norm(J - Jfd) / max(1.0, norm(J))
end

ev = zeros(6, 6); df = zeros(6, 6); fderr = zeros(6, 6); fderrx = zeros(6, 6); nan = 0
for i = 1:6, j = 1:6
    P1 = make(i); P2 = make(j)
    for _ = 1:NPOSES
        randpose!(P1); randpose!(P2)
        te = @belapsed dc.proximity($P1, $P2) seconds = 0.1 samples = 2000
        tj = @belapsed dc.proximity_jacobian($P1, $P2) seconds = 0.1 samples = 2000
        α, = dc.proximity(P1, P2)
        global nan += !isfinite(α)
        ev[i, j] += 1e6 * te / NPOSES
        df[i, j] += 1e6 * max(tj - te, 0.0) / NPOSES
        ea, ex = fd_check(P1, P2)
        fderr[i, j] = max(fderr[i, j], ea)
        fderrx[i, j] = max(fderrx[i, j], ex)
    end
end

# average over all pairs that involve primitive i
println("[demo] timing: average over pairings with all 6 primitive types, $NPOSES random poses each")
@printf("%-14s %s\n", "", join([lpad(n, 16) for n in NAMES]))
evp = [(sum(ev[i, :]) + sum(ev[:, i]) - ev[i, i]) / 11 for i = 1:6]
dfp = [(sum(df[i, :]) + sum(df[:, i]) - df[i, i]) / 11 for i = 1:6]
@printf("%-14s %s\n", "evaluate", join([lpad(@sprintf("%.1f µs (%.1f)", evp[i], PAPER_EVAL[i]), 16) for i = 1:6]))
@printf("%-14s %s\n", "differentiate", join([lpad(@sprintf("%.1f µs (%.1f)", dfp[i], PAPER_DIFF[i]), 16) for i = 1:6]))
println("               (ours, paper Table I in parentheses)")
@printf("[demo] relative error of dα/d(poses) vs central finite differences, 36 pairings x %d poses: max %.2e, median %.2e\n",
        NPOSES, maximum(fderr), sort(vec(fderr))[18])
@printf("[demo] relative error of the full d(x,α)/d(poses) jacobian (x non-unique on flat contacts): max %.2e, median %.2e\n",
        maximum(fderrx), sort(vec(fderrx))[18])
ok = nan == 0 && maximum(fderr) < 1e-3 && maximum(evp) < 100.0
@printf("[demo] timing: %s evaluate %.1f-%.1f µs (paper 5.0-9.4), differentiate %.1f-%.1f µs (paper 1.3-1.7), dα FD err %.1e\n",
        ok ? "PASS" : "FAIL", minimum(evp), maximum(evp), minimum(dfp), maximum(dfp), maximum(fderr))
exit(ok ? 0 : 1)
