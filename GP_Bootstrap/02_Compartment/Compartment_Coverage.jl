using Plots
using Random
using Distributions
using DifferentialEquations
using NLopt
using LaTeXStrings
using BSplineKit
using Statistics
using SparseArrays
using StatsAPI
using LinearAlgebra
using KernelDensity
using Measures
using JLD2

gr()

default(
    fontfamily = "Computer Modern",
    guidefontfamily = "Computer Modern",
    tickfontfamily = "Computer Modern",
    legendfontfamily = "Computer Modern",
    guidefontsize = 18,
    tickfontsize = 14,
    legend = false
)

Random.seed!(2026)

# Time grids
Tend = 50.0
t  = LinRange(0, Tend, 21)
tf = LinRange(0, Tend, 1001)

# Multiplicative override for Scott KDE bandwidths
kde_bandwidth_scale = 1.0

# Total number of individuals
N = 200

# Initial conditions
C0 = [Float64(N), 0.0, 0.0]

# True transition-rate parameters
k12t = 0.10
k21t = 0.05
k23t = 0.08

θtrue = [k12t, k21t, k23t]
φtrue = log.(θtrue)

println("True rates θ = ", θtrue)
println("True log-rates φ = ", φtrue)

# ------------------------------------------------------------
# Compartment ODE
# ------------------------------------------------------------

function compartmentODE!(dC, C, θ, t)

    k12 = θ[1]
    k21 = θ[2]
    k23 = θ[3]

    C1 = C[1]
    C2 = C[2]

    dC[1] = -k12*C1 + k21*C2
    dC[2] =  k12*C1 - (k21 + k23)*C2
    dC[3] =  k23*C2

end


# The public solution function accepts log-parameters φ.
function compartment_solution(tout, φ, C0)

    θ = exp.(φ)

    prob = ODEProblem(
        compartmentODE!,
        C0,
        (first(tout), last(tout)),
        θ
    )

    sol = solve(
        prob,
        Tsit5(),
        saveat = collect(tout),
        abstol = 1.0e-6,
        reltol = 1.0e-6
    )

    return Array(sol)

end

# True solution on the fine and observation grids
C_true_f = compartment_solution(tf, φtrue, C0)
C_true   = compartment_solution(t,  φtrue, C0)

# ------------------------------------------------------------
# Generate multinomial count data
# ------------------------------------------------------------

data_obs = zeros(Int, 3, length(t))

for jj in eachindex(t)

    # Convert deterministic compartment numbers to probabilities
    p = C_true[:, jj] ./ sum(C_true[:, jj])

    # Protect against tiny numerical errors from the ODE solver
    p = max.(p, 0.0)
    p ./= sum(p)

    # One multinomial observation with total count N
    data_obs[:, jj] = rand(
        Multinomial(N, p)
    )

end


# ------------------------------------------------------------
# Plot exact solutions and multinomial observations
# ------------------------------------------------------------

p1 = plot(
    tf,
    C_true_f[1, :],
    lw = 3,
    color = :blue,
    label = false,
    xlabel = L"t",
    ylabel = L"u_i(t)"
)

plot!(
    p1,
    tf,
    C_true_f[2, :],
    lw = 3,
    color = :red,
    label = false
)

plot!(
    p1,
    tf,
    C_true_f[3, :],
    lw = 3,
    color = :green,
    label = false
)

scatter!(
    p1,
    t,
    data_obs[1, :],
    ms = 5,
    mc = :blue,
    msc = :blue,
    markershape = :circle,
    label = false
)

scatter!(
    p1,
    t,
    data_obs[2, :],
    ms = 5,
    mc = :red,
    msc = :red,
    markershape = :square,
    label = false
)

scatter!(
    p1,
    t,
    data_obs[3, :],
    ms = 5,
    mc = :green,
    msc = :green,
    markershape = :diamond,
    label = false
)

display(p1)


function loglhood(data, C, Cf, dCf, tf, w, φ)

    θ = exp.(φ)

    k12 = θ[1]
    k21 = θ[2]
    k23 = θ[3]

    # Multinomial data discrepancy
    ℓd = 0.0

    for jj in axes(data, 2)

        y = data[:, jj]
        Nj = sum(y)
        Cj = C[:, jj]

        if any(Cj .<= 0.0) || sum(Cj) <= 0.0
            return -Inf
        end

        p = Cj ./ sum(Cj)

        for ii in 1:3
            if y[ii] > 0
                ℓd += 2.0 * y[ii] *
                      log(y[ii] / (Nj * p[ii]))
            end
        end
    end

    ℓd /= size(data, 2)

    # Differential-equation discrepancies
    r1 =
        dCf[1, :] .-
        (-k12 .* Cf[1, :] .+
          k21 .* Cf[2, :])

    r2 =
        dCf[2, :] .-
        ( k12 .* Cf[1, :] .-
         (k21 + k23) .* Cf[2, :])

    r3 =
        dCf[3, :] .-
        (k23 .* Cf[2, :])

    ℓm =
        (sum(r1.^2) +
         sum(r2.^2) +
         sum(r3.^2)) / length(tf)

    return -w[1] * ℓd - w[2] * ℓm

end

function Optimise(fun, θ₀, lb, ub)

    tomax = (θ, ∂θ) -> fun(θ)

    opt = Opt(:LN_NELDERMEAD, length(θ₀))

    opt.max_objective = tomax
    opt.lower_bounds = lb
    opt.upper_bounds = ub
    opt.maxtime = 60.0

    optf, optx, ret = optimize(opt, θ₀)

    return optx, optf

end

function GPfit(data, t, tf;
               φG = log.([0.2, 0.2, 0.2]),
               θlb = fill(1.0e-6, 3),
               θub = fill(1.0, 3),
               niter = 5,
               weight_damping = 1.0,
               nIRLS = 5,
               IRLStol = 1.0e-6,
               fast_parameter_update = true,
               verbose = false)

    # Log-scale bounds used only by the bounded fallback optimizer.
    φlb = log.(θlb)
    φub = log.(θub)

    N = Float64(sum(data[:, 1]))

    nt = length(t)
    nf = length(tf)

    # --------------------------------------------------------
    # Initial spline approximation
    # --------------------------------------------------------

    data_init = Float64.(data) .+ 0.5

    for jj in axes(data_init, 2)
        data_init[:, jj] .*= N / sum(data_init[:, jj])
    end

    S1_interp = interpolate(
        t,
        data_init[1, :],
        BSplineOrder(4)
    )

    S2_interp = interpolate(
        t,
        data_init[2, :],
        BSplineOrder(4)
    )

    Bspline = basis(S1_interp)

    c1 = Float64.(coefficients(S1_interp))
    c2 = Float64.(coefficients(S2_interp))

    # --------------------------------------------------------
    # Collocation matrices
    # --------------------------------------------------------

    Csp = Matrix(
        collocation_matrix(
            Bspline,
            t,
            Derivative(0),
            SparseMatrixCSC{Float64,Int}
        )
    )

    Cspf = Matrix(
        collocation_matrix(
            Bspline,
            tf,
            Derivative(0),
            SparseMatrixCSC{Float64,Int}
        )
    )

    C1spf = Matrix(
        collocation_matrix(
            Bspline,
            tf,
            Derivative(1),
            SparseMatrixCSC{Float64,Int}
        )
    )

    ncoeff = length(c1)
    x = vcat(c1, c2)

    # --------------------------------------------------------
    # Evaluate spline trajectories and derivatives
    # --------------------------------------------------------

    function evaluate_splines(x)

        c1 = x[1:ncoeff]
        c2 = x[(ncoeff + 1):(2*ncoeff)]

        C1 = Csp * c1
        C2 = Csp * c2
        C3 = N .- C1 .- C2

        C1f = Cspf * c1
        C2f = Cspf * c2
        C3f = N .- C1f .- C2f

        dC1f = C1spf * c1
        dC2f = C1spf * c2
        dC3f = .-dC1f .- dC2f

        C = permutedims(hcat(C1, C2, C3))
        Cf = permutedims(hcat(C1f, C2f, C3f))
        dCf = permutedims(hcat(dC1f, dC2f, dC3f))

        return C, Cf, dCf

    end

    function feasible(x)

        C, Cf, _ = evaluate_splines(x)
        ϵpos = 1.0e-8

        return minimum(C) > ϵpos &&
               minimum(Cf) > ϵpos

    end

    xsafe = vcat(
        fill(N / 3.0, ncoeff),
        fill(N / 3.0, ncoeff)
    )

    nfix = 0

    while !feasible(x) && nfix < 50
        x = 0.5 .* x .+ 0.5 .* xsafe
        nfix += 1
    end

    if !feasible(x)
        error("Could not construct positive initial spline trajectories.")
    end

    # --------------------------------------------------------
    # ODE quantities use θ = exp(φ)
    # --------------------------------------------------------

    function model_rhs(Cf, φ)

        θ = exp.(φ)

        k12 = θ[1]
        k21 = θ[2]
        k23 = θ[3]

        dmodel = similar(Cf)

        dmodel[1, :] =
            -k12 .* Cf[1, :] .+
             k21 .* Cf[2, :]

        dmodel[2, :] =
             k12 .* Cf[1, :] .-
            (k21 + k23) .* Cf[2, :]

        dmodel[3, :] =
             k23 .* Cf[2, :]

        return dmodel

    end

    function model_error(Cf, dCf, φ)

        dmodel = model_rhs(Cf, φ)

        return sum((dCf .- dmodel).^2) / nf

    end

    # --------------------------------------------------------
    # Multinomial deviance
    # --------------------------------------------------------

    function data_error(C)

        ℓd = 0.0

        for jj in axes(data, 2)

            y = data[:, jj]
            Nj = sum(y)

            p = C[:, jj] ./ sum(C[:, jj])

            for kk in 1:3
                if y[kk] > 0
                    ℓd +=
                        2.0 *
                        y[kk] *
                        log(y[kk] / (Nj * p[kk]))
                end
            end
        end

        return ℓd / nt

    end

    # --------------------------------------------------------
    # Multinomial IRLS working system
    # --------------------------------------------------------

    function multinomial_IRLS(x)

        C, _, _ = evaluate_splines(x)

        Adata = zeros(2*nt, 2*ncoeff)
        bdata = zeros(2*nt)

        for jj in 1:nt

            C1 = C[1, jj]
            C2 = C[2, jj]
            C3 = C[3, jj]

            y1 = data[1, jj]
            y2 = data[2, jj]
            y3 = data[3, jj]

            g =
                [
                    y1 / C1 - y3 / C3,
                    y2 / C2 - y3 / C3
                ]

            W =
                [
                    1.0/C1 + 1.0/C3    1.0/C3;
                    1.0/C3             1.0/C2 + 1.0/C3
                ]

            zwork = [C1, C2] .+ W \ g

            R = cholesky(Symmetric(W)).U

            G = zeros(2, 2*ncoeff)

            G[1, 1:ncoeff] =
                Csp[jj, :]

            G[2, (ncoeff+1):(2*ncoeff)] =
                Csp[jj, :]

            rows = (2*jj - 1):(2*jj)

            Adata[rows, :] =
                (R * G) / sqrt(nt)

            bdata[rows] =
                (R * zwork) / sqrt(nt)

        end

        return Adata, bdata

    end

    # --------------------------------------------------------
    # Exact quadratic ODE penalty for fixed φ
    # --------------------------------------------------------

    function model_matrix(φ)

        θ = exp.(φ)

        k12 = θ[1]
        k21 = θ[2]
        k23 = θ[3]

        A1 =
            hcat(
                C1spf .+ k12 .* Cspf,
                -k21 .* Cspf
            )

        A2 =
            hcat(
                -k12 .* Cspf,
                C1spf .+ (k21 + k23) .* Cspf
            )

        A3 =
            hcat(
                -C1spf,
                -C1spf .- k23 .* Cspf
            )

        return vcat(A1, A2, A3) / sqrt(nf)

    end

    # --------------------------------------------------------
    # IRLS spline update at fixed log-parameter φ
    # --------------------------------------------------------

    function update_splines_IRLS(x0, φ, w)

        xcurrent = copy(x0)

        for jj in 1:nIRLS

            Adata, bdata =
                multinomial_IRLS(xcurrent)

            Amodel = model_matrix(φ)
            bmodel = zeros(size(Amodel, 1))

            A =
                vcat(
                    sqrt(w[1]) .* Adata,
                    sqrt(w[2]) .* Amodel
                )

            b =
                vcat(
                    sqrt(w[1]) .* bdata,
                    sqrt(w[2]) .* bmodel
                )

            xLS = A \ b

            Ccurrent, Cfcurrent, dCfcurrent =
                evaluate_splines(xcurrent)

            objcurrent =
                loglhood(
                    data,
                    Ccurrent,
                    Cfcurrent,
                    dCfcurrent,
                    tf,
                    w,
                    φ
                )

            α = 1.0
            accepted = false
            xnew = copy(xcurrent)

            for kk in 1:20

                xtrial =
                    xcurrent .+
                    α .* (xLS .- xcurrent)

                if feasible(xtrial)

                    Ctrial, Cftrial, dCftrial =
                        evaluate_splines(xtrial)

                    objtrial =
                        loglhood(
                            data,
                            Ctrial,
                            Cftrial,
                            dCftrial,
                            tf,
                            w,
                            φ
                        )

                    if isfinite(objtrial) &&
                       objtrial >= objcurrent

                        xnew = xtrial
                        accepted = true
                        break
                    end
                end

                α *= 0.5
            end

            if !accepted
                if verbose
                    println(
                        "IRLS stopped: no acceptable step at IRLS iteration ",
                        jj
                    )
                end
                break
            end

            relchange =
                norm(xnew .- xcurrent) /
                max(norm(xcurrent), 1.0)

            xcurrent = xnew

            if relchange < IRLStol
                if verbose
                    println(
                        "IRLS converged at iteration ", jj,
                        " with relative change = ", relchange
                    )
                end
                break
            elseif jj == nIRLS && verbose
                println(
                    "IRLS reached nIRLS = ", nIRLS,
                    " with relative change = ", relchange
                )
            end
        end

        return xcurrent

    end

    # --------------------------------------------------------
    # Parameter update
    #
    # For fixed splines, the residual is linear in the physical
    # rates θ. Minimising over positive θ and then mapping
    # φ = log(θ) is equivalent to minimising the same objective
    # over φ because exp is one-to-one.
    # --------------------------------------------------------

    function update_parameters(C, Cf, dCf, φcurrent, w)

        if fast_parameter_update

            C1f = vec(Cf[1, :])
            C2f = vec(Cf[2, :])

            zf = zeros(nf)

            Aθ =
                vcat(
                    hcat(-C1f,  C2f, zf),
                    hcat( C1f, -C2f, -C2f),
                    hcat( zf,    zf,   C2f)
                )

            bθ =
                vcat(
                    vec(dCf[1, :]),
                    vec(dCf[2, :]),
                    vec(dCf[3, :])
                )

            θLS = Aθ \ bθ

            if all(isfinite.(θLS)) &&
               all(θLS .>= θlb) &&
               all(θLS .<= θub)

                return log.(θLS)
            end
        end

        funopt =
            φ -> loglhood(
                data,
                C,
                Cf,
                dCf,
                tf,
                w,
                φ
            )

        φopt, _ =
            Optimise(
                funopt,
                φcurrent,
                φlb,
                φub
            )

        return φopt

    end

    C, Cf, dCf =
        evaluate_splines(x)

    φnew = copy(φG)

    w = [1.0, 1.0]
    ϵ = 1.0e-10

    # --------------------------------------------------------
    # Generalized profiling iterations
    # --------------------------------------------------------

    for ii in 1:niter

        w_used = copy(w)

        φnew =
            update_parameters(
                C,
                Cf,
                dCf,
                φnew,
                w
            )

        x =
            update_splines_IRLS(
                x,
                φnew,
                w
            )

        C, Cf, dCf =
            evaluate_splines(x)

        ℓd = data_error(C)
        ℓm = model_error(Cf, dCf, φnew)

        if ii == 1
            wd_raw = 1.0
            wm_raw = 1.0 / max(ℓm, ϵ)
        else
            wd_raw = 1.0 / max(ℓd, ϵ)
            wm_raw = 1.0 / max(ℓm, ϵ)
        end

        α = weight_damping

        w[1] =
            (1.0 - α) * w[1] +
            α * wd_raw

        w[2] =
            (1.0 - α) * w[2] +
            α * wm_raw

        if verbose
            println("Iteration ", ii)
            println("φ = ", φnew)
            println("θ = exp(φ) = ", exp.(φnew))
            println("ℓd = ", ℓd)
            println("ℓm = ", ℓm)
            println("weights used = ", w_used)
            println("weights next = ", w)
            println()
        end
    end

    return φnew, C, Cf

end

φhat, Cfit, Cfit_f = GPfit(
    data_obs,
    t,
    tf;
    niter = 5,
    nIRLS = 5,
    IRLStol = 1.0e-6,
    fast_parameter_update = true,
    verbose = true
)

θhat = exp.(φhat)

println()
println("True rates:")
println("k12 = ", θtrue[1])
println("k21 = ", θtrue[2])
println("k23 = ", θtrue[3])

println()
println("GP rate estimates:")
println("k12 = ", θhat[1])
println("k21 = ", θhat[2])
println("k23 = ", θhat[3])

println()
println("GP log-rate estimates:")
println("log(k12) = ", φhat[1])
println("log(k21) = ", φhat[2])
println("log(k23) = ", φhat[3])


# Plot fitted generalized-profiling splines and data
p1 = plot(
    tf,
    Cfit_f[1, :],
    lw = 3,
    color = :blue,
    label = false,
    xlabel = L"t",
    ylabel = L"u_i(t)"
)

plot!(p1, tf, Cfit_f[2, :], lw = 3, color = :red, label = false)
plot!(p1, tf, Cfit_f[3, :], lw = 3, color = :green, label = false)

scatter!(
    p1,
    t,
    data_obs[1, :],
    ms = 5,
    mc = :blue,
    msc = :blue,
    markershape = :circle,
    label = false
)

scatter!(
    p1,
    t,
    data_obs[2, :],
    ms = 5,
    mc = :red,
    msc = :red,
    markershape = :square,
    label = false
)

scatter!(
    p1,
    t,
    data_obs[3, :],
    ms = 5,
    mc = :green,
    msc = :green,
    markershape = :diamond,
    label = false
)

display(p1)


# ------------------------------------------------------------
# Numerical-convergence diagnostic
# ------------------------------------------------------------

println("Numerical convergence diagnostic")
println("--------------------------------")

diagnostic_settings = [
    (niter = 3, nIRLS = 3,  IRLStol = 1.0e-3),
    (niter = 5, nIRLS = 5,  IRLStol = 1.0e-5),
    (niter = 5, nIRLS = 10, IRLStol = 1.0e-6)
]

for cfg in diagnostic_settings

    φtmp, _, _ =
        GPfit(
            data_obs,
            t,
            tf;
            niter = cfg.niter,
            nIRLS = cfg.nIRLS,
            IRLStol = cfg.IRLStol,
            fast_parameter_update = true
        )

    println(
        "niter = ", cfg.niter,
        ", nIRLS = ", cfg.nIRLS,
        ", IRLStol = ", cfg.IRLStol,
        "   θ = ", exp.(φtmp),
        "   φ = ", φtmp
    )

end

println()
println("Fine-grid sensitivity with converged GP/IRLS settings")

for nf_test in (201, 501, 1001)

    tf_test = LinRange(0, Tend, nf_test)

    φtmp, _, _ =
        GPfit(
            data_obs,
            t,
            tf_test;
            niter = 5,
            nIRLS = 10,
            IRLStol = 1.0e-6,
            fast_parameter_update = true
        )

    println(
        "length(tf) = ", nf_test,
        "   θ = ", exp.(φtmp),
        "   φ = ", φtmp
    )

end


function GPbootstrap(
    φhat,
    Bboot,
    t,
    tf,
    C0;
    rng = Random.default_rng(),
    niter = 5,
    weight_damping = 1.0,
    nIRLS = 5,
    IRLStol = 1.0e-6,
    fast_parameter_update = true,
    progress_every = 100
)

    φboot = zeros(3, Bboot)

    N = Int(round(sum(C0)))

    # Exact compartment solution at fitted log-parameters
    C_boot_mean =
        compartment_solution(
            t,
            φhat,
            C0
        )

    for bb in 1:Bboot

        if progress_every > 0 && mod(bb, progress_every) == 0
            println("Bootstrap replicate ", bb, " of ", Bboot)
            flush(stdout)
        end

        data_boot = zeros(Int, 3, length(t))

        for jj in eachindex(t)

            p =
                C_boot_mean[:, jj] ./
                sum(C_boot_mean[:, jj])

            p = max.(p, 0.0)
            p ./= sum(p)

            data_boot[:, jj] =
                rand(
                    rng,
                    Multinomial(N, p)
                )
        end

        φfit, _, _ =
            GPfit(
                data_boot,
                t,
                tf;
                niter = niter,
                weight_damping = weight_damping,
                nIRLS = nIRLS,
                IRLStol = IRLStol,
                fast_parameter_update = fast_parameter_update
            )

        φboot[:, bb] = φfit
    end

    return φboot

end

# Main bootstrap for Figures 1 and 3.
Bboot = 1000

rng_boot_main = MersenneTwister(2026)

φboot =
    GPbootstrap(
        φhat,
        Bboot,
        t,
        tf,
        C0;
        rng = rng_boot_main,
        niter = 5,
        weight_damping = 1.0,
        nIRLS = 5,
        IRLStol = 1.0e-6,
        fast_parameter_update = true
    )

θboot = exp.(φboot)

# ------------------------------------------------------------
# Reflected bootstrap confidence sample in LOG-PARAMETER space
# ------------------------------------------------------------

φconf =
    2.0 .* reshape(φhat, length(φhat), 1) .-
    φboot

# Physical-rate representation of exactly the same confidence sample
θconf = exp.(φconf)

# ------------------------------------------------------------
# Three-dimensional Gaussian KDE
# Used here in log-parameter space
# ------------------------------------------------------------

function KDE3D(
    sample;
    bandwidth = nothing,
    bandwidth_scale = 1.0,
    nsim = 20000,
    rng = Random.default_rng()
)

    d, B = size(sample)
    @assert d == 3

    if bandwidth === nothing
        s = vec(std(sample, dims = 2))
        Scott = B^(-1.0 / (d + 4.0))
        h = bandwidth_scale .* Scott .* s
    else
        h = Float64.(collect(bandwidth))
    end

    h = max.(h, sqrt(eps(Float64)))

    function density(x)

        val = 0.0

        for bb in 1:B
            z = (x .- sample[:, bb]) ./ h
            val += exp(-0.5 * sum(z.^2))
        end

        normconst =
            B *
            (2.0 * π)^(d / 2) *
            prod(h)

        return val / normconst
    end

    sim = zeros(d, nsim)
    simdensity = zeros(nsim)

    for mm in 1:nsim

        bb = rand(rng, 1:B)

        sim[:, mm] =
            sample[:, bb] .+
            h .* randn(rng, d)

        simdensity[mm] =
            density(sim[:, mm])
    end

    return (
        sample = sample,
        bandwidth = h,
        density = density,
        sim = sim,
        simdensity = simdensity
    )

end


function KDEthresholds3D(kd, qvalues)

    return [
        quantile(kd.simdensity, 1.0 - q)
        for q in qvalues
    ]

end


function insideKDE3D(x, kd, cq)

    return kd.density(x) >= cq

end

# ------------------------------------------------------------
# 95% highest-density confidence region in log-parameter space
# ------------------------------------------------------------

rng_kde_main = MersenneTwister(2027)

kd =
    KDE3D(
        φconf;
        bandwidth_scale = kde_bandwidth_scale,
        nsim = 10_000,
        rng = rng_kde_main
    )

c95 = KDEthresholds3D(kd, [0.95])[1]

inside = [
    insideKDE3D(φconf[:, bb], kd, c95)
    for bb in 1:size(φconf, 2)
]

inside_true =
    insideKDE3D(
        φtrue,
        kd,
        c95
    )

println("KDE bandwidth on log scale = ", kd.bandwidth)
println("Bandwidth scale relative to Scott = ", kde_bandwidth_scale)
println("95% KDE threshold = ", c95)
println("True log-parameter inside nominal 95% region = ", inside_true)

function KDE95_pair(sample; bandwidth_scale = 1.0)

    d, B = size(sample)

    @assert d == 2

    # Scott's rule for automatic bandwidth selection
    scott_factor = B^(-1.0 / (d + 4.0))

    bandwidth = Tuple(
        bandwidth_scale * std(sample[ii, :]) * scott_factor
        for ii in 1:d
    )

    # Two-dimensional kernel density estimate
    kd = kde(
        (sample[1, :], sample[2, :]),
        bandwidth = bandwidth
    )

    # Grid spacings
    dx = kd.x[2] - kd.x[1]
    dy = kd.y[2] - kd.y[1]

    # Sort density values from largest to smallest
    dsort = sort(
        vec(kd.density),
        rev = true
    )

    # Cumulative probability mass
    cumprob = cumsum(
        dsort .* dx .* dy
    )

    cumprob ./= cumprob[end]

    # Density threshold defining the 95% HDR
    i95 = findfirst(
        cumprob .>= 0.95
    )

    c95 = dsort[i95]

    return kd, c95, bandwidth

end

function insideKDE95_pair(x, kd, c95)

    # If the point lies outside the KDE grid,
    # classify it as outside the confidence region
    if x[1] < first(kd.x) ||
       x[1] > last(kd.x)  ||
       x[2] < first(kd.y) ||
       x[2] > last(kd.y)

        return false
    end

    # Locate nearest KDE grid point
    i = argmin(abs.(kd.x .- x[1]))
    j = argmin(abs.(kd.y .- x[2]))

    # Point is inside if its KDE density exceeds
    # the 95% highest-density threshold
    return kd.density[i, j] >= c95

end


# ------------------------------------------------------------
# Figure 1: fitted trajectories and log-parameter bootstrap regions
# ------------------------------------------------------------

# Panel (a): GP spline fit and data
p_fit = plot(
    xlabel = L"t",
    ylabel = L"u_i(t)",
    fontfamily = "Computer Modern",
    guidefontfamily = "Computer Modern",
    tickfontfamily = "Computer Modern",
    guidefontsize = 18,
    tickfontsize = 14,
    framestyle = :box,
    legend = false
)

cols = [:blue, :red, :green]
shapes = [:circle, :square, :diamond]

for jj in 1:3

    plot!(
        p_fit,
        tf,
        Cfit_f[jj, :],
        lw = 3,
        color = cols[jj],
        label = false
    )

    scatter!(
        p_fit,
        t,
        data_obs[jj, :],
        ms = 5,
        marker = shapes[jj],
        markercolor = cols[jj],
        markerstrokecolor = cols[jj],
        label = false
    )
end


# Bivariate reflected-bootstrap marginal in log-parameter space.
# As requested, Figure 1 does NOT plot true trajectories or true parameter values.
function pairplot_bootstrap(i, j, xlab, ylab)

    φpair = φconf[[i, j], :]

    kd2, c95_pair, _ = KDE95_pair(φpair; bandwidth_scale = kde_bandwidth_scale)

    inside_pair = [
        insideKDE95_pair(
            φpair[:, bb],
            kd2,
            c95_pair
        )
        for bb in 1:size(φpair, 2)
    ]

    outside_pair = .!inside_pair

    p = scatter(
        φpair[1, inside_pair],
        φpair[2, inside_pair],
        markersize = 3,
        markercolor = :blue,
        markerstrokecolor = :blue,
        alpha = 0.50,
        xlabel = xlab,
        ylabel = ylab,
        fontfamily = "Computer Modern",
        guidefontfamily = "Computer Modern",
        tickfontfamily = "Computer Modern",
        guidefontsize = 18,
        tickfontsize = 14,
        framestyle = :box,
        legend = false,
        label = false
    )

    scatter!(
        p,
        φpair[1, outside_pair],
        φpair[2, outside_pair],
        markersize = 3,
        markercolor = :red,
        markerstrokecolor = :red,
        alpha = 0.50,
        label = false
    )

    contour!(
        p,
        kd2.x,
        kd2.y,
        kd2.density',
        levels = [c95_pair],
        linewidth = 3,
        color = :black,
        colorbar = false,
        label = false
    )

    # GP estimate / reflection centre only
    scatter!(
        p,
        [φhat[i]],
        [φhat[j]],
        marker = :circle,
        markersize = 6,
        markercolor = :black,
        markerstrokecolor = :black,
        label = false
    )

    return p
end


p12_boot = pairplot_bootstrap(1, 2, L"\log k_{12}", L"\log k_{21}")
p13_boot = pairplot_bootstrap(1, 3, L"\log k_{12}", L"\log k_{23}")
p23_boot = pairplot_bootstrap(2, 3, L"\log k_{21}", L"\log k_{23}")

Figure1 = plot(
    p_fit,
    p12_boot,
    p13_boot,
    p23_boot,
    layout = (2, 2),
    size = (1100, 820),
    left_margin = 8mm,
    right_margin = 5mm,
    bottom_margin = 8mm,
    top_margin = 5mm
)

display(Figure1)

savefig(
    Figure1,
    "Compartment_Log_Figure1.pdf"
)

# ------------------------------------------------------------
# Coverage calibration experiment in LOG-PARAMETER space
# LOCAL diagnostic settings
# ------------------------------------------------------------

# These values are intended to give quick local insight.
# If the log transformation improves coverage, move to HPC
# with M = 100 or 500 and Bboot_cov = 200 or 500.
M = 500
Bboot_cov = 1000
nsim_cov = 5000

qvalues = collect(0.95:0.005:0.995)
nq = length(qvalues)

gp_niter = 5
gp_weight_damping = 1.0
gp_nIRLS = 5
gp_IRLStol = 1.0e-6
gp_fast_parameter_update = true

base_seed = 2026
checkpoint_every = 100

output_prefix = "CompartmentLogCoverage_M500_B1000_bw2_tf1001_local"

checkpoint_file =
    output_prefix * "_checkpoint.jld2"

checkpoint_tmp =
    output_prefix * "_checkpoint_tmp.jld2"

final_file =
    output_prefix * "_final.jld2"

resume_from_checkpoint = false


# ------------------------------------------------------------
# Allocate storage
# ------------------------------------------------------------

covered_q = falses(nq, M)

data_outer_all =
    zeros(Int, 3, length(t), M)

φhat_outer_all =
    zeros(3, M)

φboot_outer_all =
    zeros(3, Bboot_cov, M)

bandwidth_outer_all =
    zeros(3, M)

cq_outer_all =
    zeros(nq, M)


# ------------------------------------------------------------
# Optionally resume from checkpoint
# ------------------------------------------------------------

start_mm = 1

if resume_from_checkpoint && isfile(checkpoint_file)

    println("Loading checkpoint: ", checkpoint_file)

    state = load(checkpoint_file)

    @assert state["M"] == M
    @assert state["Bboot_cov"] == Bboot_cov
    @assert state["nsim_cov"] == nsim_cov

    completed = state["completed"]

    covered_q = state["covered_q"]
    data_outer_all = state["data_outer_all"]
    φhat_outer_all = state["φhat_outer_all"]
    φboot_outer_all = state["φboot_outer_all"]
    bandwidth_outer_all = state["bandwidth_outer_all"]
    cq_outer_all = state["cq_outer_all"]

    start_mm = completed + 1

    println("Restarting from outer simulation ", start_mm)
end


# ------------------------------------------------------------
# Exact solution at the TRUE log-parameter
# ------------------------------------------------------------

C_outer_true =
    compartment_solution(
        t,
        φtrue,
        C0
    )

N_cov =
    Int(round(sum(C0)))


# ------------------------------------------------------------
# Outer coverage simulation
# ------------------------------------------------------------

for mm in start_mm:M

    println()
    println("Outer dataset ", mm, " of ", M)
    flush(stdout)

    rng_outer =
        MersenneTwister(
            base_seed + mm
        )

    rng_boot =
        MersenneTwister(
            base_seed + 1_000_000 + mm
        )

    rng_kde =
        MersenneTwister(
            base_seed + 2_000_000 + mm
        )

    # Generate multinomial data at the true rate
    data_outer =
        zeros(Int, 3, length(t))

    for jj in eachindex(t)

        p =
            C_outer_true[:, jj] ./
            sum(C_outer_true[:, jj])

        p = max.(p, 0.0)
        p ./= sum(p)

        data_outer[:, jj] =
            rand(
                rng_outer,
                Multinomial(N_cov, p)
            )
    end

    data_outer_all[:, :, mm] =
        data_outer

    # Fit and store log-parameter estimate
    φhat_outer, _, _ =
        GPfit(
            data_outer,
            t,
            tf;
            niter = gp_niter,
            weight_damping = gp_weight_damping,
            nIRLS = gp_nIRLS,
            IRLStol = gp_IRLStol,
            fast_parameter_update = gp_fast_parameter_update
        )

    φhat_outer_all[:, mm] =
        φhat_outer

    # Parametric bootstrap on log scale
    φboot_outer =
        GPbootstrap(
            φhat_outer,
            Bboot_cov,
            t,
            tf,
            C0;
            rng = rng_boot,
            niter = gp_niter,
            weight_damping = gp_weight_damping,
            nIRLS = gp_nIRLS,
            IRLStol = gp_IRLStol,
            fast_parameter_update = gp_fast_parameter_update,
            progress_every = 0
        )

    φboot_outer_all[:, :, mm] =
        φboot_outer

    # Basic/reflected bootstrap in log-parameter space
    φconf_outer =
        2.0 .* reshape(
            φhat_outer,
            length(φhat_outer),
            1
        ) .-
        φboot_outer

    # KDE is also fitted in log-parameter space
    kd_outer =
        KDE3D(
            φconf_outer;
            bandwidth_scale = kde_bandwidth_scale,
            nsim = nsim_cov,
            rng = rng_kde
        )

    bandwidth_outer_all[:, mm] =
        kd_outer.bandwidth

    cq =
        KDEthresholds3D(
            kd_outer,
            qvalues
        )

    cq_outer_all[:, mm] =
        cq

    for ii in eachindex(qvalues)

        covered_q[ii, mm] =
            insideKDE3D(
                φtrue,
                kd_outer,
                cq[ii]
            )
    end

    if mod(mm, checkpoint_every) == 0 || mm == M

        println("Saving checkpoint after outer simulation ", mm)
        flush(stdout)

        θhat_outer_all = exp.(φhat_outer_all)
        θboot_outer_all = exp.(φboot_outer_all)

        jldsave(
            checkpoint_tmp;

            completed = mm,

            M = M,
            Bboot_cov = Bboot_cov,
            nsim_cov = nsim_cov,
            kde_bandwidth_scale = kde_bandwidth_scale,

            qvalues = qvalues,

            gp_niter = gp_niter,
            gp_weight_damping = gp_weight_damping,
            gp_nIRLS = gp_nIRLS,
            gp_IRLStol = gp_IRLStol,
            gp_fast_parameter_update = gp_fast_parameter_update,

            base_seed = base_seed,

            θtrue = θtrue,
            φtrue = φtrue,
            C0 = C0,

            t = collect(t),
            tf = collect(tf),

            covered_q = covered_q,
            data_outer_all = data_outer_all,

            φhat_outer_all = φhat_outer_all,
            φboot_outer_all = φboot_outer_all,

            θhat_outer_all = θhat_outer_all,
            θboot_outer_all = θboot_outer_all,

            bandwidth_outer_all = bandwidth_outer_all,
            cq_outer_all = cq_outer_all,

            julia_version = string(VERSION)
        )

        mv(
            checkpoint_tmp,
            checkpoint_file;
            force = true
        )
    end
end


# ------------------------------------------------------------
# Coverage and diagnostics
# ------------------------------------------------------------

coverage_q =
    vec(
        sum(
            covered_q,
            dims = 2
        )
    ) ./ M

MCSE_q =
    sqrt.(
        coverage_q .*
        (1.0 .- coverage_q) ./ M
    )

println()
println("--------------------------------------------")
println("Internal KDE mass     Empirical coverage")
println("--------------------------------------------")

for ii in eachindex(qvalues)

    println(
        round(qvalues[ii], digits = 3),
        "                  ",
        round(coverage_q[ii], digits = 3),
        "   (MCSE = ",
        round(MCSE_q[ii], digits = 4),
        ")"
    )
end

println("--------------------------------------------")

ibest =
    argmin(
        abs.(coverage_q .- 0.95)
    )

println()
println(
    "Internal KDE mass closest to 95% coverage = ",
    qvalues[ibest]
)

println(
    "Corresponding empirical coverage = ",
    coverage_q[ibest]
)


# Convert outer estimates back to rate scale for interpretation
θhat_outer_all = exp.(φhat_outer_all)
θboot_outer_all = exp.(φboot_outer_all)

println()
println("Mean rate estimates:")
println(vec(mean(θhat_outer_all, dims = 2)))

println("Rate-scale bias:")
println(
    vec(mean(θhat_outer_all, dims = 2)) .-
    θtrue
)

println()
println("Mean log-rate estimates:")
println(vec(mean(φhat_outer_all, dims = 2)))

println("Log-scale bias:")
println(
    vec(mean(φhat_outer_all, dims = 2)) .-
    φtrue
)


# Compare bootstrap and outer SDs on BOTH scales
outer_sd_log =
    vec(std(φhat_outer_all, dims = 2))

boot_sd_log =
    zeros(3)

outer_sd_rate =
    vec(std(θhat_outer_all, dims = 2))

boot_sd_rate =
    zeros(3)

for mm in 1:M

    boot_sd_log .+=
        vec(std(φboot_outer_all[:, :, mm], dims = 2)) ./ M

    boot_sd_rate .+=
        vec(std(θboot_outer_all[:, :, mm], dims = 2)) ./ M
end

println()
println("Log scale: bootstrap SD / outer SD = ")
println(boot_sd_log ./ outer_sd_log)

println("Rate scale: bootstrap SD / outer SD = ")
println(boot_sd_rate ./ outer_sd_rate)


# ------------------------------------------------------------
# Final save
# ------------------------------------------------------------

jldsave(
    final_file;

    completed = M,

    M = M,
    Bboot_cov = Bboot_cov,
    nsim_cov = nsim_cov,
    kde_bandwidth_scale = kde_bandwidth_scale,

    qvalues = qvalues,

    gp_niter = gp_niter,
    gp_weight_damping = gp_weight_damping,
    gp_nIRLS = gp_nIRLS,
    gp_IRLStol = gp_IRLStol,
    gp_fast_parameter_update = gp_fast_parameter_update,

    base_seed = base_seed,

    θtrue = θtrue,
    φtrue = φtrue,
    C0 = C0,

    t = collect(t),
    tf = collect(tf),

    covered_q = covered_q,
    data_outer_all = data_outer_all,

    φhat_outer_all = φhat_outer_all,
    φboot_outer_all = φboot_outer_all,

    θhat_outer_all = θhat_outer_all,
    θboot_outer_all = θboot_outer_all,

    bandwidth_outer_all = bandwidth_outer_all,
    cq_outer_all = cq_outer_all,

    coverage_q = coverage_q,
    MCSE_q = MCSE_q,

    outer_sd_log = outer_sd_log,
    boot_sd_log = boot_sd_log,
    outer_sd_rate = outer_sd_rate,
    boot_sd_rate = boot_sd_rate,

    julia_version = string(VERSION)
)

println()
println("Final results saved to: ", final_file)


# ------------------------------------------------------------
# Figure 2: log-parameter sampling distributions and calibration
# ------------------------------------------------------------

φmean = vec(mean(φhat_outer_all, dims = 2))

function pairplot_sampling(i, j, xlab, ylab)

    p = scatter(
        φhat_outer_all[i, :],
        φhat_outer_all[j, :],
        markersize = 4,
        markercolor = :blue,
        markerstrokecolor = :blue,
        alpha = 0.45,
        xlabel = xlab,
        ylabel = ylab,
        label = false,
        fontfamily = "Computer Modern",
        guidefontfamily = "Computer Modern",
        tickfontfamily = "Computer Modern",
        guidefontsize = 18,
        tickfontsize = 14,
        framestyle = :box,
        legend = false
    )

    # True log-parameter
    scatter!(
        p,
        [φtrue[i]],
        [φtrue[j]],
        marker = :star5,
        markersize = 10,
        markercolor = :black,
        markerstrokecolor = :black,
        label = false
    )

    # Mean GP log-parameter estimate
    scatter!(
        p,
        [φmean[i]],
        [φmean[j]],
        marker = :diamond,
        markersize = 7,
        markercolor = :red,
        markerstrokecolor = :red,
        label = false
    )

    return p
end


p12_sampling = pairplot_sampling(1, 2, L"\log k_{12}", L"\log k_{21}")
p13_sampling = pairplot_sampling(1, 3, L"\log k_{12}", L"\log k_{23}")
p23_sampling = pairplot_sampling(2, 3, L"\log k_{21}", L"\log k_{23}")


pcal = scatter(
    qvalues,
    coverage_q,
    linewidth = 0.7,
    markersize = 5,
    markercolor = :blue,
    markerstrokecolor = :blue,
    xlabel = L"q",
    ylabel = L"\widehat{\operatorname{Cov}}(q)",
    yerror = 2.0 .* MCSE_q,
    label = false,
    fontfamily = "Computer Modern",
    guidefontfamily = "Computer Modern",
    tickfontfamily = "Computer Modern",
    guidefontsize = 18,
    tickfontsize = 14,
    framestyle = :box,
    legend = false
)


plot!(
    pcal,
    qvalues,
    qvalues,
    linestyle = :dash,
    linewidth = 2,
    color = :black,
    label = false
)

Figure2 = plot(
    p12_sampling,
    p13_sampling,
    p23_sampling,
    pcal,
    layout = (2, 2),
    size = (1100, 820),
    left_margin = 8mm,
    right_margin = 5mm,
    bottom_margin = 8mm,
    top_margin = 5mm
)

display(Figure2)

savefig(
    Figure2,
    "Compartment_Log_Figure2.pdf"
)


# ------------------------------------------------------------
# Bootstrap confidence samples in prediction space
# ------------------------------------------------------------

Bpred = size(φconf, 2)

# Fitted deterministic trajectory
C_hat =
    compartment_solution(
        tf,
        φhat,
        C0
    )

# Each reflected log-parameter sample is mapped back through
# exp(φ) and then through the ODE model.
C_conf =
    zeros(3, length(tf), Bpred)

for bb in 1:Bpred

    C_conf[:, :, bb] =
        compartment_solution(
            tf,
            φconf[:, bb],
            C0
        )
end

# Pointwise 95% confidence intervals for latent trajectories
C_lower = zeros(3, length(tf))
C_upper = zeros(3, length(tf))

for jj in 1:3

    C_lower[jj, :] = [
        quantile(view(C_conf, jj, ii, :), 0.025)
        for ii in eachindex(tf)
    ]

    C_upper[jj, :] = [
        quantile(view(C_conf, jj, ii, :), 0.975)
        for ii in eachindex(tf)
    ]
end

C_true_pred =
    compartment_solution(
        tf,
        φtrue,
        C0
    )


# ------------------------------------------------------------
# Predictive samples for future multinomial observations
# ------------------------------------------------------------

Y_pred = zeros(Int, 3, length(tf), Bpred)
N_pred = Int(round(sum(C0)))
rng_pred = MersenneTwister(2028)

for bb in 1:Bpred

    for ii in eachindex(tf)

        p = copy(C_conf[:, ii, bb])

        p = max.(p, 0.0)
        p ./= sum(p)

        Y_pred[:, ii, bb] =
            rand(
                rng_pred,
                Multinomial(N_pred, p)
            )
    end
end

Y_lower = zeros(3, length(tf))
Y_upper = zeros(3, length(tf))

for jj in 1:3

    Y_lower[jj, :] = [
        quantile(view(Y_pred, jj, ii, :), 0.025)
        for ii in eachindex(tf)
    ]

    Y_upper[jj, :] = [
        quantile(view(Y_pred, jj, ii, :), 0.975)
        for ii in eachindex(tf)
    ]
end


# ------------------------------------------------------------
# Figure 3: confidence bands and prediction intervals
# ------------------------------------------------------------

cols = [:blue, :red, :green]
shapes = [:circle, :square, :diamond]

# Common y-limits for all six panels
ymin3 = min(
    minimum(C_lower),
    minimum(Y_lower),
    minimum(data_obs)
)

ymax3 = max(
    maximum(C_upper),
    maximum(Y_upper),
    maximum(data_obs)
)

ypad = 0.05 * max(ymax3 - ymin3, 1.0)
ylims3 = (ymin3 - ypad, ymax3 + ypad)

pconf = Vector{Any}(undef, 3)
ppr = Vector{Any}(undef, 3)

for jj in 1:3

    # --------------------------------------------------------
    # Top row: pointwise 95% confidence band for u_j(t)
    # --------------------------------------------------------

    pconf[jj] = plot(
        tf,
        C_lower[jj, :],
        fillrange = C_upper[jj, :],
        fillalpha = 0.20,
        linewidth = 0,
        color = cols[jj],
        label = false,
        xlabel = L"t",
        ylabel = latexstring("u_{$jj}(t)"),
        ylims = ylims3,
        fontfamily = "Computer Modern",
        guidefontfamily = "Computer Modern",
        tickfontfamily = "Computer Modern",
        guidefontsize = 18,
        tickfontsize = 14,
        framestyle = :box,
        legend = false
    )

    # True trajectory
    plot!(
        pconf[jj],
        tf,
        C_true_pred[jj, :],
        lw = 3,
        linestyle = :dash,
        color = cols[jj],
        label = false
    )

    # Fitted trajectory
    plot!(
        pconf[jj],
        tf,
        C_hat[jj, :],
        lw = 3,
        color = cols[jj],
        label = false
    )

    # Observations
    scatter!(
        pconf[jj],
        t,
        data_obs[jj, :],
        ms = 5,
        marker = shapes[jj],
        markercolor = cols[jj],
        markerstrokecolor = cols[jj],
        label = false
    )


    # --------------------------------------------------------
    # Bottom row: 95% prediction interval for u_j(t)
    # --------------------------------------------------------

    ppr[jj] = plot(
        tf,
        Y_lower[jj, :],
        fillrange = Y_upper[jj, :],
        fillalpha = 0.20,
        linewidth = 0,
        color = cols[jj],
        label = false,
        xlabel = L"t",
        ylabel = latexstring("u_{$jj}(t)"),
        ylims = ylims3,
        fontfamily = "Computer Modern",
        guidefontfamily = "Computer Modern",
        tickfontfamily = "Computer Modern",
        guidefontsize = 18,
        tickfontsize = 14,
        framestyle = :box,
        legend = false
    )

    # True trajectory
    plot!(
        ppr[jj],
        tf,
        C_true_pred[jj, :],
        lw = 3,
        linestyle = :dash,
        color = cols[jj],
        label = false
    )

    # Fitted trajectory
    plot!(
        ppr[jj],
        tf,
        C_hat[jj, :],
        lw = 3,
        color = cols[jj],
        label = false
    )

    # Observations
    scatter!(
        ppr[jj],
        t,
        data_obs[jj, :],
        ms = 5,
        marker = shapes[jj],
        markercolor = cols[jj],
        markerstrokecolor = cols[jj],
        label = false
    )

end


# ------------------------------------------------------------
# Combine into Figure 3
# ------------------------------------------------------------

Figure3 = plot(
    pconf[1], pconf[2], pconf[3],
    ppr[1], ppr[2], ppr[3],
    layout = (2, 3),
    size = (1500, 760),
    left_margin = 7mm,
    right_margin = 4mm,
    bottom_margin = 7mm,
    top_margin = 4mm
)

display(Figure3)

savefig(
    Figure3,
    "Compartment_Log_Figure3.pdf"
)



