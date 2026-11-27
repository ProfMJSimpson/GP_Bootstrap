using Plots
using Random
using Distributions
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

# Make the synthetic experiment reproducible
Random.seed!(2026)

# Time grids
Tend = 100.0
t  = LinRange(0, Tend, 21)
tf = LinRange(0, Tend, 1001)

# Multiplicative override for Scott KDE bandwidths
kde_bandwidth_scale = 1.0

# True parameter values
Kt = 100.0
λt = 0.1
u0 = 10.0
σt = 5.0

θtrue = [λt, Kt]

println("True parameters θ = ", θtrue)


function logistic(t, θ, u0)

    λ = θ[1]
    K = θ[2]

    return K * u0 / (u0 + (K - u0) * exp(-λ * t))

end


# Exact solution at the observation times
u_true = logistic.(t, Ref(θtrue), u0)

# Independent additive Gaussian noise
data_obs = u_true .+ σt .* randn(length(t))

# Plot exact solution and noisy observations
p1 = plot(
    tf,
    logistic.(tf, Ref(θtrue), u0),
    lw = 3,
    label = "True solution",
    xlabel = L"t",
    ylabel = L"u(t)"
)

scatter!(
    p1,
    t,
    data_obs,
    ms = 5,
    label = "Data"
)

display(p1)


# ------------------------------------------------------------
# Generalized profiling discrepancies and objective
# ------------------------------------------------------------

# Gaussian data discrepancy:
# constant-free negative Gaussian log-likelihood
function data_discrepancy(data, C, σ)

    Dd = sum(abs2, data .- C) / (2.0 * σ^2)

    return Dd
end


# Differential-equation discrepancy
function model_discrepancy(Cf, dCf, tf, θ)

    λ = θ[1]
    K = θ[2]

    r =
        dCf .-
        λ .* Cf .* (1.0 .- Cf ./ K)

    Dm = sum(abs2, r) / length(tf)

    return Dm
end


# Penalized generalized profiling objective
#
# Optimise() maximizes its objective, so return -Q.
function GPobjective(data, C, Cf, dCf, tf, w, θ, σ)

    Dd = data_discrepancy(
        data,
        C,
        σ
    )

    Dm = model_discrepancy(
        Cf,
        dCf,
        tf,
        θ
    )

    Q =
        w[1] * Dd +
        w[2] * Dm

    return -Q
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


# ------------------------------------------------------------
# Linear least-squares spline update
# ------------------------------------------------------------

function spline_update(
    Csp,
    C1spf,
    d0,
    d1,
    w,
    σ,
    nf
)

    # Square-root weights.
    #
    # Squaring the residuals in least squares gives
    #
    #   w[1] * D_data + w[2] * D_model.
    #

    sd = sqrt(w[1] / (2.0 * σ^2))
    sm = sqrt(w[2] / nf)

    A = vcat(
        sd .* Csp,
        sm .* C1spf
    )

    b = vcat(
        sd .* d0,
        sm .* d1
    )

    return A \ b
end


# ------------------------------------------------------------
# Generalized profiling estimator
# ------------------------------------------------------------

function GPfit(data, t, tf, σ;
               θG = [0.1, 100.0],
               lb = [0.00, 50.0],
               ub = [1.0, 200.0],
               niter = 5,
               weight_damping = 1.0,
               verbose = false,
               return_spline = false)

    # --------------------------------------------------------
    # Initial interpolating spline
    # --------------------------------------------------------

    S_interp = interpolate(
        t,
        data,
        BSplineOrder(4)
    )

    Bspline = basis(S_interp)
    Coeff = coefficients(S_interp)

    Csp = collocation_matrix(
        Bspline,
        t,
        Derivative(0),
        SparseMatrixCSC{Float64,Int}
    )

    Cspf = collocation_matrix(
        Bspline,
        tf,
        Derivative(0),
        SparseMatrixCSC{Float64,Int}
    )

    C1spf = collocation_matrix(
        Bspline,
        tf,
        Derivative(1),
        SparseMatrixCSC{Float64,Int}
    )

    C   = Csp * Coeff
    Cf  = Cspf * Coeff
    dCf = C1spf * Coeff

    d0 = data
    nf = length(tf)

    # Initial weights
    w = [1.0, 1.0]

    # --------------------------------------------------------
    # Iteration 1
    # --------------------------------------------------------

    funopt = θ -> GPobjective(
        data,
        C,
        Cf,
        dCf,
        tf,
        w,
        θ,
        σ
    )

    θnew, fopt = Optimise(
        funopt,
        θG,
        lb,
        ub
    )

    # Freeze nonlinear logistic right-hand side
    d1 =
        θnew[1] .* Cf .*
        (1.0 .- Cf ./ θnew[2])

    # Spline update
    Coeff = spline_update(
        Csp,
        C1spf,
        d0,
        d1,
        w,
        σ,
        nf
    )

    C   = Csp * Coeff
    Cf  = Cspf * Coeff
    dCf = C1spf * Coeff

    if verbose

        Dd = data_discrepancy(
            data,
            C,
            σ
        )

        Dm = model_discrepancy(
            Cf,
            dCf,
            tf,
            θnew
        )

        println("Iteration 1")
        println("θ = ", θnew)
        println("w = ", w)
        println("D_data = ", Dd)
        println("D_model = ", Dm)
        println()

    end


    # --------------------------------------------------------
    # Iterations 2,...,niter
    # --------------------------------------------------------

    for ii in 2:niter

        # ----------------------------------------------------
        # Current discrepancies
        # ----------------------------------------------------

        Dd = data_discrepancy(
            data,
            C,
            σ
        )

        Dm = model_discrepancy(
            Cf,
            dCf,
            tf,
            θnew
        )

        # ----------------------------------------------------
        # Iterative weight update
        # ----------------------------------------------------

        # Under the Gaussian observation model,
        #
        #   D_data = sum((y-C)^2)/(2σ^2)
        #
        # has expected value approximately length(data)/2
        # when the spline fits to the observation-noise scale.
        #
        # Therefore do not allow improved interpolation of the
        # noisy observations to make the data weight diverge.

        Dd_floor = length(data) / 2.0

        wd_raw =
            1.0 / max(
                Dd,
                Dd_floor
            )

        wm_raw =
            1.0 / max(
                Dm,
                eps(Float64)
            )

        # Damped iterative update
        α = weight_damping

        w[1] =
            (1.0 - α) * w[1] +
            α * wd_raw

        w[2] =
            (1.0 - α) * w[2] +
            α * wm_raw

        # ----------------------------------------------------
        # Parameter update
        # ----------------------------------------------------

        funopt = θ -> GPobjective(
            data,
            C,
            Cf,
            dCf,
            tf,
            w,
            θ,
            σ
        )

        θnew, fopt = Optimise(
            funopt,
            θnew,
            lb,
            ub
        )

        # ----------------------------------------------------
        # Freeze nonlinear logistic right-hand side
        # ----------------------------------------------------

        d1 =
            θnew[1] .* Cf .*
            (1.0 .- Cf ./ θnew[2])

        # ----------------------------------------------------
        # Linear least-squares spline update
        # ----------------------------------------------------

        Coeff = spline_update(
            Csp,
            C1spf,
            d0,
            d1,
            w,
            σ,
            nf
        )

        C   = Csp * Coeff
        Cf  = Cspf * Coeff
        dCf = C1spf * Coeff

        # ----------------------------------------------------
        # Diagnostics after spline update
        # ----------------------------------------------------

        if verbose

            Dd_new = data_discrepancy(
                data,
                C,
                σ
            )

            Dm_new = model_discrepancy(
                Cf,
                dCf,
                tf,
                θnew
            )

            println("Iteration ", ii)
            println("θ = ", θnew)
            println("w = ", w)
            println("D_data = ", Dd_new)
            println("D_model = ", Dm_new)
            println()

        end

    end


    # --------------------------------------------------------
    # Return estimator
    # --------------------------------------------------------

    if return_spline
        return θnew, C, Cf
    else
        return θnew
    end

end


θhat, Cfit, Cfit_f = GPfit(
    data_obs,
    t,
    tf,
    σt;
    verbose = true,
    return_spline = true
)

println()
println("True parameters:")
println(θtrue)

println()
println("GP estimate:")
println(θhat)


# ------------------------------------------------------------
# Check sensitivity to number of GP iterations
# ------------------------------------------------------------

for nit in [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]

    θtmp = GPfit(
        data_obs,
        t,
        tf,
        σt;
        niter = nit
    )

    println(
        "niter = ", nit,
        "   λ = ", θtmp[1],
        "   K = ", θtmp[2]
    )

end


function GPbootstrap(
    θhat,
    Bboot,
    t,
    tf,
    u0,
    σ;
    rng = Random.default_rng(),
    niter = 5,
    weight_damping = 1.0,
    progress_every = 100
)

    θboot = zeros(2, Bboot)

    for bb in 1:Bboot

        if progress_every > 0 && mod(bb, progress_every) == 0
            println("Bootstrap replicate ", bb, " of ", Bboot)
            flush(stdout)
        end

        # Simulate from the exact logistic model
        # using the fitted GP parameters
        data_boot =
            logistic.(t, Ref(θhat), u0) .+
            σ .* randn(rng, length(t))

        # Re-run the complete GP algorithm
        θboot[:, bb] =
            GPfit(
                data_boot,
                t,
                tf,
                σ;
                niter = niter,
                weight_damping = weight_damping
            )

    end

    return θboot

end


# Main bootstrap for Figures 1 and 3.
# Retain the bootstrap size used in the existing logistic analysis.
Bboot = 1000

θboot = GPbootstrap(
    θhat,
    Bboot,
    t,
    tf,
    u0,
    σt
)


# ------------------------------------------------------------
# Reflected bootstrap confidence sample in PARAMETER space
# ------------------------------------------------------------

θconf =
    2.0 .* reshape(θhat, length(θhat), 1) .-
    θboot


# ------------------------------------------------------------
# Two-dimensional Gaussian KDE in parameter space
# ------------------------------------------------------------

function KDE95(sample; bandwidth_scale = 1.0)

    d, B = size(sample)
    @assert d == 2

    # Scott's rule for automatic bandwidth selection
    scott_factor = B^(-1.0 / (d + 4.0))

    bandwidth = Tuple(
        max(
            bandwidth_scale * std(sample[ii, :]) * scott_factor,
            sqrt(eps(Float64))
        )
        for ii in 1:d
    )

    kd = kde(
        (sample[1, :], sample[2, :]),
        bandwidth = bandwidth
    )

    dx = kd.x[2] - kd.x[1]
    dy = kd.y[2] - kd.y[1]

    dsort = sort(vec(kd.density), rev = true)

    cumprob = cumsum(dsort .* dx .* dy)
    cumprob ./= cumprob[end]

    i95 = findfirst(cumprob .>= 0.95)
    c95 = dsort[i95]

    return kd, c95, bandwidth
end


kd, c95, bandwidth = KDE95(
    θconf;
    bandwidth_scale = kde_bandwidth_scale
)

println("KDE bandwidth = ", bandwidth)
println("Bandwidth scale relative to Scott = ", kde_bandwidth_scale)
println("95% KDE threshold = ", c95)


function insideKDE95(x, kd, c95)

    # If the point lies outside the KDE grid,
    # classify it as outside the confidence region.
    if x[1] < first(kd.x) ||
       x[1] > last(kd.x)  ||
       x[2] < first(kd.y) ||
       x[2] > last(kd.y)

        return false
    end

    i = argmin(abs.(kd.x .- x[1]))
    j = argmin(abs.(kd.y .- x[2]))

    return kd.density[i, j] >= c95
end


# ------------------------------------------------------------
# Figure 1: fitted trajectory and parameter bootstrap region
# ------------------------------------------------------------

# Panel (a): GP spline fit and data
p_fit = plot(
    tf,
    Cfit_f,
    lw = 3,
    label = false,
    xlabel = L"t",
    ylabel = L"u(t)",
    fontfamily = "Computer Modern",
    guidefontfamily = "Computer Modern",
    tickfontfamily = "Computer Modern",
    guidefontsize = 18,
    tickfontsize = 14,
    framestyle = :box,
    legend = false
)

scatter!(
    p_fit,
    t,
    data_obs,
    ms = 5,
    markercolor = :green,
    markerstrokecolor = :green,
    label = false
)

# Panel (b): reflected-bootstrap confidence sample in (λ,K)-space
inside = [
    insideKDE95(θconf[:, bb], kd, c95)
    for bb in 1:size(θconf, 2)
]

outside = .!inside

p_boot = scatter(
    θconf[1, inside],
    θconf[2, inside],
    markersize = 3,
    markercolor = :blue,
    markerstrokecolor = :blue,
    alpha = 0.50,
    xlabel = L"\lambda",
    ylabel = L"K",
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
    p_boot,
    θconf[1, outside],
    θconf[2, outside],
    markersize = 3,
    markercolor = :red,
    markerstrokecolor = :red,
    alpha = 0.50,
    label = false
)

contour!(
    p_boot,
    kd.x,
    kd.y,
    kd.density',
    levels = [c95],
    linewidth = 3,
    color = :black,
    colorbar = false,
    label = false
)

# GP estimate / reflection centre only
scatter!(
    p_boot,
    [θhat[1]],
    [θhat[2]],
    marker = :circle,
    markersize = 6,
    markercolor = :black,
    markerstrokecolor = :black,
    label = false
)

Figure1 = plot(
    p_fit,
    p_boot,
    layout = (1, 2),
    size = (1200, 400),
    left_margin = 8mm,
    right_margin = 5mm,
    bottom_margin = 8mm,
    top_margin = 5mm
)

display(Figure1)

savefig(
    Figure1,
    "Logistic_Figure1.pdf"
)


function KDEthresholds(kd, qvalues)

    dx = kd.x[2] - kd.x[1]
    dy = kd.y[2] - kd.y[1]

    # Sort density values from largest to smallest
    dsort = sort(vec(kd.density), rev=true)

    # Cumulative probability mass
    cumprob = cumsum(dsort .* dx .* dy)
    cumprob ./= cumprob[end]

    # Density threshold corresponding to each q
    cq = zeros(length(qvalues))

    for ii in eachindex(qvalues)
        iq = findfirst(x -> x >= qvalues[ii], cumprob)
        cq[ii] = dsort[iq]
    end

    return cq
end


function insideKDE(θ, kd, cq)

    # Outside the KDE grid
    if θ[1] < first(kd.x) ||
       θ[1] > last(kd.x)  ||
       θ[2] < first(kd.y) ||
       θ[2] > last(kd.y)

        return false
    end

    # Nearest KDE grid point
    i = argmin(abs.(kd.x .- θ[1]))
    j = argmin(abs.(kd.y .- θ[2]))

    return kd.density[i, j] >= cq
end


# ------------------------------------------------------------
# Coverage calibration experiment
# Laptop smoke-test version
# ------------------------------------------------------------

# ------------------------------------------------------------
# Run settings
# ------------------------------------------------------------

M = 500
Bboot_cov = 1000

qvalues = collect(0.95:0.005:0.995)
nq = length(qvalues)

# GP settings used for EVERY outer and bootstrap fit
gp_niter = 5
gp_weight_damping = 1.0

# Reproducibility
base_seed = 2025

# Save frequently for the laptop test
checkpoint_every = 100


output_prefix = "LogisticCoverage_M500_B1000_bw1_tf1001_local"

checkpoint_file =
    output_prefix * "_checkpoint.jld2"

checkpoint_tmp =
    output_prefix * "_checkpoint_tmp.jld2"

final_file =
    output_prefix * "_final.jld2"

# Set this to true only if restarting an interrupted run
resume_from_checkpoint = false



# ------------------------------------------------------------
# Allocate storage
# ------------------------------------------------------------

covered_q =
    falses(nq, M)

data_outer_all =
    zeros(length(t), M)

θhat_outer_all =
    zeros(2, M)

θboot_outer_all =
    zeros(2, Bboot_cov, M)

bandwidth_outer_all =
    zeros(2, M)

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

    completed =
        state["completed"]

    covered_q =
        state["covered_q"]

    data_outer_all =
        state["data_outer_all"]

    θhat_outer_all =
        state["θhat_outer_all"]

    θboot_outer_all =
        state["θboot_outer_all"]

    bandwidth_outer_all =
        state["bandwidth_outer_all"]

    cq_outer_all =
        state["cq_outer_all"]

    start_mm = completed + 1

    println(
        "Restarting from outer simulation ",
        start_mm
    )

end


# ------------------------------------------------------------
# Outer coverage simulation
# ------------------------------------------------------------

for mm in start_mm:M

    println()
    println(
        "Outer dataset ",
        mm,
        " of ",
        M
    )
    flush(stdout)


    # --------------------------------------------------------
    # Independent reproducible RNG streams
    # --------------------------------------------------------

    rng_outer =
        MersenneTwister(
            base_seed + mm
        )

    rng_boot =
        MersenneTwister(
            base_seed + 1_000_000 + mm
        )


    # --------------------------------------------------------
    # 1. Generate data at the TRUE parameter
    # --------------------------------------------------------

    data_outer =
        logistic.(t, Ref(θtrue), u0) .+
        σt .* randn(
            rng_outer,
            length(t)
        )

    data_outer_all[:, mm] =
        data_outer


    # --------------------------------------------------------
    # 2. Fit using generalized profiling
    # --------------------------------------------------------

    θhat_outer =
        GPfit(
            data_outer,
            t,
            tf,
            σt;
            niter = gp_niter,
            weight_damping = gp_weight_damping
        )

    θhat_outer_all[:, mm] =
        θhat_outer


    # --------------------------------------------------------
    # 3. Parametric bootstrap
    # --------------------------------------------------------

    θboot_outer =
        GPbootstrap(
            θhat_outer,
            Bboot_cov,
            t,
            tf,
            u0,
            σt;
            rng = rng_boot,
            niter = gp_niter,
            weight_damping = gp_weight_damping,
            progress_every = 0
        )

    θboot_outer_all[:, :, mm] =
        θboot_outer


    # --------------------------------------------------------
    # 4. Reflected bootstrap confidence samples
    # --------------------------------------------------------

    θconf_outer =
        2.0 .* reshape(
            θhat_outer,
            length(θhat_outer),
            1
        ) .-
        θboot_outer


    # --------------------------------------------------------
    # 5. KDE using Scott's rule
    # --------------------------------------------------------

    d, B = size(θconf_outer)

    scott_factor =
        B^(-1.0 / (d + 4.0))

    bandwidth_outer =
        Tuple(
            max(
                kde_bandwidth_scale *
                std(θconf_outer[ii, :]) *
                scott_factor,
                sqrt(eps(Float64))
            )
            for ii in 1:d
        )

    bandwidth_outer_all[:, mm] =
        collect(bandwidth_outer)

    kd_outer =
        kde(
            (
                θconf_outer[1, :],
                θconf_outer[2, :]
            ),
            bandwidth = bandwidth_outer
        )


    # --------------------------------------------------------
    # 6. KDE thresholds for all q values
    # --------------------------------------------------------

    cq =
        KDEthresholds(
            kd_outer,
            qvalues
        )

    cq_outer_all[:, mm] =
        cq


    # --------------------------------------------------------
    # 7. Check whether θtrue is inside each region
    # --------------------------------------------------------

    for ii in eachindex(qvalues)

        covered_q[ii, mm] =
            insideKDE(
                θtrue,
                kd_outer,
                cq[ii]
            )

    end


    # --------------------------------------------------------
    # 8. Save checkpoint
    # --------------------------------------------------------

    if mod(mm, checkpoint_every) == 0 || mm == M

        println(
            "Saving checkpoint after outer simulation ",
            mm
        )
        flush(stdout)

        jldsave(
            checkpoint_tmp;

            completed = mm,

            M = M,
            Bboot_cov = Bboot_cov,

            qvalues = qvalues,

            gp_niter = gp_niter,
            gp_weight_damping = gp_weight_damping,
            kde_bandwidth_scale = kde_bandwidth_scale,

            base_seed = base_seed,

            θtrue = θtrue,
            σt = σt,
            u0 = u0,

            t = collect(t),
            tf = collect(tf),

            covered_q = covered_q,
            data_outer_all = data_outer_all,
            θhat_outer_all = θhat_outer_all,
            θboot_outer_all = θboot_outer_all,
            bandwidth_outer_all = bandwidth_outer_all,
            cq_outer_all = cq_outer_all,

            julia_version = string(VERSION)
        )

        # Only replace the good checkpoint after
        # the temporary file has been written successfully
        mv(
            checkpoint_tmp,
            checkpoint_file;
            force = true
        )

    end

end


# ------------------------------------------------------------
# Calculate empirical coverage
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


# ------------------------------------------------------------
# Display coverage results
# ------------------------------------------------------------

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


# ------------------------------------------------------------
# Find q giving coverage closest to 0.95
# ------------------------------------------------------------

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


# ------------------------------------------------------------
# Bias diagnostics
# ------------------------------------------------------------

println()
println(
    "Mean λ estimate = ",
    mean(θhat_outer_all[1, :])
)

println(
    "Mean K estimate = ",
    mean(θhat_outer_all[2, :])
)

println(
    "Bias in λ = ",
    mean(θhat_outer_all[1, :]) -
    θtrue[1]
)

println(
    "Bias in K = ",
    mean(θhat_outer_all[2, :]) -
    θtrue[2]
)


# ------------------------------------------------------------
# Final save
# ------------------------------------------------------------

jldsave(
    final_file;

    completed = M,

    M = M,
    Bboot_cov = Bboot_cov,

    qvalues = qvalues,

    gp_niter = gp_niter,
    gp_weight_damping = gp_weight_damping,
    kde_bandwidth_scale = kde_bandwidth_scale,

    base_seed = base_seed,

    θtrue = θtrue,
    σt = σt,
    u0 = u0,

    t = collect(t),
    tf = collect(tf),

    covered_q = covered_q,
    data_outer_all = data_outer_all,
    θhat_outer_all = θhat_outer_all,
    θboot_outer_all = θboot_outer_all,
    bandwidth_outer_all = bandwidth_outer_all,
    cq_outer_all = cq_outer_all,

    coverage_q = coverage_q,
    MCSE_q = MCSE_q,

    julia_version = string(VERSION)
)

println()
println(
    "Final results saved to: ",
    final_file
)


# ------------------------------------------------------------
# Figure 2: parameter sampling distribution and calibration
# ------------------------------------------------------------

θmean = vec(mean(θhat_outer_all, dims = 2))

p_sampling = scatter(
    θhat_outer_all[1, :],
    θhat_outer_all[2, :],
    markersize = 4,
    markercolor = :blue,
    markerstrokecolor = :blue,
    alpha = 0.45,
    xlabel = L"\lambda",
    ylabel = L"K",
    label = false,
    fontfamily = "Computer Modern",
    guidefontfamily = "Computer Modern",
    tickfontfamily = "Computer Modern",
    guidefontsize = 18,
    tickfontsize = 14,
    framestyle = :box,
    legend = false
)

# True parameter
scatter!(
    p_sampling,
    [θtrue[1]],
    [θtrue[2]],
    marker = :star5,
    markersize = 10,
    markercolor = :black,
    markerstrokecolor = :black,
    label = false
)

# Mean GP estimate across the outer simulations
scatter!(
    p_sampling,
    [θmean[1]],
    [θmean[2]],
    marker = :diamond,
    markersize = 7,
    markercolor = :red,
    markerstrokecolor = :red,
    label = false
)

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
    p_sampling,
    pcal,
    layout = (1, 2),
    size = (1200, 420),
    left_margin = 10mm,
    right_margin = 5mm,
    bottom_margin = 10mm,
    top_margin = 5mm
)

display(Figure2)

savefig(
    Figure2,
    "Logistic_Figure2.pdf"
)

println("SD λ estimate = ", std(θhat_outer_all[1, :]))
println("SD K estimate = ", std(θhat_outer_all[2, :]))
println("Median λ estimate = ", median(θhat_outer_all[1, :]))
println("Median K estimate = ", median(θhat_outer_all[2, :]))


# ------------------------------------------------------------
# Bootstrap confidence samples in prediction space
# ------------------------------------------------------------

Bpred = size(θboot, 2)

# Fitted deterministic trajectory
u_hat = logistic.(tf, Ref(θhat), u0)

# Trajectory corresponding to every bootstrap parameter estimate
u_boot = zeros(length(tf), Bpred)

for bb in 1:Bpred

    u_boot[:, bb] =
        logistic.(
            tf,
            Ref(θboot[:, bb]),
            u0
        )
end

# Retain the reflected prediction-space construction used in the
# existing logistic analysis.
u_conf =
    2.0 .* reshape(u_hat, length(tf), 1) .-
    u_boot

# Pointwise 95% confidence intervals for the latent trajectory
u_lower = [
    quantile(view(u_conf, ii, :), 0.025)
    for ii in eachindex(tf)
]

u_upper = [
    quantile(view(u_conf, ii, :), 0.975)
    for ii in eachindex(tf)
]

u_true_pred = logistic.(tf, Ref(θtrue), u0)


# ------------------------------------------------------------
# Predictive samples for future Gaussian observations
# ------------------------------------------------------------

Y_pred = zeros(length(tf), Bpred)

for bb in 1:Bpred

    Y_pred[:, bb] =
        u_conf[:, bb] .+
        σt .* randn(length(tf))
end

Y_lower = [
    quantile(view(Y_pred, ii, :), 0.025)
    for ii in eachindex(tf)
]

Y_upper = [
    quantile(view(Y_pred, ii, :), 0.975)
    for ii in eachindex(tf)
]


# ------------------------------------------------------------
# Figure 3: confidence band and prediction interval
# ------------------------------------------------------------

# Common y-limits for both panels
ymin3 = min(
    minimum(u_lower),
    minimum(Y_lower),
    minimum(data_obs)
)

ymax3 = max(
    maximum(u_upper),
    maximum(Y_upper),
    maximum(data_obs)
)

ypad = 0.05 * max(ymax3 - ymin3, 1.0)
ylims3 = (ymin3 - ypad, ymax3 + ypad)

# Panel (a): pointwise 95% confidence band for u(t)
pconf = plot(
    tf,
    u_lower,
    fillrange = u_upper,
    fillalpha = 0.20,
    linewidth = 0,
    label = false,
    xlabel = L"t",
    ylabel = L"u(t)",
    ylims = ylims3,
    fontfamily = "Computer Modern",
    guidefontfamily = "Computer Modern",
    tickfontfamily = "Computer Modern",
    guidefontsize = 18,
    tickfontsize = 14,
    framestyle = :box,
    legend = false
)

plot!(
    pconf,
    tf,
    u_true_pred,
    lw = 3,
    linestyle = :dash,
    label = false
)

plot!(
    pconf,
    tf,
    u_hat,
    lw = 3,
    label = false
)

scatter!(
    pconf,
    t,
    data_obs,
    ms = 5,
    markercolor = :green,
    markerstrokecolor = :green,
    label = false
)

# Panel (b): 95% prediction interval for a future observation
ppr = plot(
    tf,
    Y_lower,
    fillrange = Y_upper,
    fillalpha = 0.20,
    linewidth = 0,
    label = false,
    xlabel = L"t",
    ylabel = L"u(t)",
    ylims = ylims3,
    fontfamily = "Computer Modern",
    guidefontfamily = "Computer Modern",
    tickfontfamily = "Computer Modern",
    guidefontsize = 18,
    tickfontsize = 14,
    framestyle = :box,
    legend = false
)

plot!(
    ppr,
    tf,
    u_true_pred,
    lw = 3,
    linestyle = :dash,
    label = false
)

plot!(
    ppr,
    tf,
    u_hat,
    lw = 3,
    label = false
)

scatter!(
    ppr,
    t,
    data_obs,
    ms = 5,
    markercolor = :green,
    markerstrokecolor = :green,
    label = false
)

Figure3 = plot(
    pconf,
    ppr,
    layout = (1, 2),
    size = (1200, 400),
    left_margin = 8mm,
    right_margin = 5mm,
    bottom_margin = 8mm,
    top_margin = 5mm
)

display(Figure3)

savefig(
    Figure3,
    "Logistic_Figure3.pdf"
)

