using Random
using Distributions
using BSplineKit
using Statistics
using SparseArrays
using LinearAlgebra
using KernelDensity
using JLD2
using FastGaussQuadrature: gausslegendre

# ============================================================
# ADE coverage calculation for HPC -- hybrid confidence regions: ψ = (log D, v)
# ============================================================
# This script performs the expensive OUTER coverage experiment only.
# Figures 1 and 3 are produced locally from the notebook.
# Figure 2 is produced locally after copying the final JLD2 file back.
#
# Production run:
#     M_total = 500, Bboot_cov = 1000
#     five independent parts, M_part = 100 each
# ============================================================

# -----------------------------
# Production HPC settings
# -----------------------------
# Total target: M = 500 successful outer datasets, B = 1000
# bootstrap replicates per outer dataset.
#
# To make this an overnight calculation, the 500 outer datasets are
# split into five independent parts of 100 outer datasets each.
# Run this file five times, with command-line arguments 1,2,3,4,5.
# After all five parts finish, run the same file with argument "merge".

M_total = 500
n_parts = 5
M_part = div(M_total, n_parts)
Bboot_cov = 1000
nsim_cov = 20_000

@assert M_total % n_parts == 0

qvalues = collect(0.95:0.005:0.995)
nq = length(qvalues)

checkpoint_every = 5
resume_from_checkpoint = true
master_seed = parse(Int, get(ENV, "ADE_MASTER_SEED", "2026"))

# Generalized-profiling settings: identical to the tested notebook
gp_niter = 5
gp_weight_damping = 1.0
gp_nIRLS = 1000
gp_IRLStol = 1.0e-4
gp_IRLS_step_initial = 0.1
gp_IRLS_steps = (0.2, 0.15, 0.1, 0.075, 0.05)

kde_bandwidth_scale = 1.0

# Confidence-region coordinates:
#     ψ = (log D, v)^T
# Only diffusivity is transformed. Velocity remains on its original scale,
# so negative fitted/bootstrapped velocities are admissible.

# Keep each Julia process to one BLAS thread so that five independent
# parts can run concurrently without BLAS oversubscription.
BLAS.set_num_threads(1)

# ------------------------------------------------------------
# Merge mode: combine the five completed part files into the final
# M = 500, B = 1000 JLD2 file used by Figure 2.
# ------------------------------------------------------------

function merge_parts()

    part_files = [
        "ADE_Coverage_LogD_LinearV_seed$(master_seed)_M$(M_total)_B$(Bboot_cov)_part$(pp)of$(n_parts)_final.jld2"
        for pp in 1:n_parts
    ]

    missing_files = filter(f -> !isfile(f), part_files)

    if !isempty(missing_files)
        error(
            "Cannot merge because these part files are missing: " *
            join(missing_files, ", ")
        )
    end

    println("Loading completed part files...")
    states = [load(f) for f in part_files]

    for (pp, state) in enumerate(states)
        @assert state["M"] == M_part
        @assert state["Bboot_cov"] == Bboot_cov
        @assert state["nsim_cov"] == nsim_cov
        @assert state["qvalues"] == qvalues
        @assert state["master_seed"] == master_seed
        @assert state["transform"] == "psi = (log D, v)"
        if haskey(state, "part_id")
            @assert state["part_id"] == pp
        end
    end

    covered_q = hcat([state["covered_q"] for state in states]...)
    data_outer_all = hcat([state["data_outer_all"] for state in states]...)
    θhat_outer_all = hcat([state["θhat_outer_all"] for state in states]...)
    θboot_outer_all = cat([state["θboot_outer_all"] for state in states]...; dims = 3)
    ψhat_outer_all = hcat([state["ψhat_outer_all"] for state in states]...)
    ψboot_outer_all = cat([state["ψboot_outer_all"] for state in states]...; dims = 3)
    bandwidth_outer_all = hcat([state["bandwidth_outer_all"] for state in states]...)
    cq_outer_all = hcat([state["cq_outer_all"] for state in states]...)
    retry_outer_all = cat([state["retry_outer_all"] for state in states]...; dims = 2)
    outer_retry_level = vcat([state["outer_retry_level"] for state in states]...)

    @assert size(covered_q, 2) == M_total
    @assert size(θhat_outer_all, 2) == M_total
    @assert size(θboot_outer_all, 3) == M_total
    @assert size(ψhat_outer_all, 2) == M_total
    @assert size(ψboot_outer_all, 3) == M_total
    @assert size(retry_outer_all, 2) == M_total
    @assert length(outer_retry_level) == M_total

    θtrue = states[1]["θtrue"]
    ψtrue = states[1]["ψtrue"]
    Ut = states[1]["Ut"]
    ℓt = states[1]["ℓt"]
    x = states[1]["x"]
    t = states[1]["t"]
    x_data = states[1]["x_data"]
    t_data = states[1]["t_data"]

    coverage_q = vec(sum(covered_q, dims = 2)) ./ M_total
    MCSE_q = sqrt.(coverage_q .* (1.0 .- coverage_q) ./ M_total)

    θmean_outer = vec(mean(θhat_outer_all, dims = 2))
    θbias_outer = θmean_outer .- θtrue
    θsd_outer = vec(std(θhat_outer_all, dims = 2))

    boot_sd = zeros(2)
    for jj in 1:M_total
        boot_sd .+= vec(std(θboot_outer_all[:, :, jj], dims = 2)) ./ M_total
    end

    ψmean_outer = vec(mean(ψhat_outer_all, dims = 2))
    ψbias_outer = ψmean_outer .- ψtrue
    ψsd_outer = vec(std(ψhat_outer_all, dims = 2))

    boot_sd_hybrid = zeros(2)
    for jj in 1:M_total
        boot_sd_hybrid .+= vec(std(ψboot_outer_all[:, :, jj], dims = 2)) ./ M_total
    end

    nretry = count(>(0), retry_outer_all)
    retry_fraction = nretry / length(retry_outer_all)

    outer_attempts = sum(state["outer_attempts"] for state in states)
    outer_failed = sum(state["outer_failed"] for state in states)

    println()
    println("--------------------------------------------")
    println("MERGED PDE coverage summary: ψ = (log D, v)")
    println("--------------------------------------------")
    println("Successful outer datasets = ", M_total)
    println("Bootstrap replicates/outer = ", Bboot_cov)
    println("Total outer attempts      = ", outer_attempts)
    println("Discarded outer datasets  = ", outer_failed)
    println("True parameter            = ", θtrue)
    println("Mean outer estimate       = ", θmean_outer)
    println("Outer bias                = ", θbias_outer)
    println("Outer SD                  = ", θsd_outer)
    println("Mean bootstrap SD         = ", boot_sd)
    println("Bootstrap SD / outer SD   = ", boot_sd ./ θsd_outer)
    println("Bootstrap retry fraction  = ", retry_fraction)

    println()
    println("Hybrid parameter scale (log D, v):")
    println("True transformed parameter = ", ψtrue)
    println("Mean transformed estimate  = ", ψmean_outer)
    println("Transformed-scale bias     = ", ψbias_outer)
    println("Transformed-scale SD       = ", ψsd_outer)
    println("Mean bootstrap transformed SD = ", boot_sd_hybrid)
    println("Bootstrap / outer transformed SD = ", boot_sd_hybrid ./ ψsd_outer)

    println()
    println("Internal KDE mass     Empirical coverage")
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

    final_file = "ADE_Coverage_LogD_LinearV_seed$(master_seed)_M$(M_total)_B$(Bboot_cov)_final.jld2"

    jldsave(
        final_file;
        completed = M_total,
        outer_attempts = outer_attempts,
        outer_failed = outer_failed,
        M = M_total,
        M_total = M_total,
        n_parts = n_parts,
        Bboot_cov = Bboot_cov,
        nsim_cov = nsim_cov,
        qvalues = qvalues,
        gp_niter = states[1]["gp_niter"],
        gp_weight_damping = states[1]["gp_weight_damping"],
        gp_nIRLS = states[1]["gp_nIRLS"],
        gp_IRLStol = states[1]["gp_IRLStol"],
        gp_IRLS_step_initial = states[1]["gp_IRLS_step_initial"],
        gp_IRLS_steps = states[1]["gp_IRLS_steps"],
        kde_bandwidth_scale = states[1]["kde_bandwidth_scale"],
        master_seed = master_seed,
        transform = "psi = (log D, v)",
        θtrue = θtrue,
        ψtrue = ψtrue,
        Ut = Ut,
        ℓt = ℓt,
        x = x,
        t = t,
        x_data = x_data,
        t_data = t_data,
        covered_q = covered_q,
        data_outer_all = data_outer_all,
        θhat_outer_all = θhat_outer_all,
        θboot_outer_all = θboot_outer_all,
        ψhat_outer_all = ψhat_outer_all,
        ψboot_outer_all = ψboot_outer_all,
        bandwidth_outer_all = bandwidth_outer_all,
        cq_outer_all = cq_outer_all,
        retry_outer_all = retry_outer_all,
        outer_retry_level = outer_retry_level,
        coverage_q = coverage_q,
        MCSE_q = MCSE_q,
        θmean_outer = θmean_outer,
        θbias_outer = θbias_outer,
        θsd_outer = θsd_outer,
        boot_sd = boot_sd,
        ψmean_outer = ψmean_outer,
        ψbias_outer = ψbias_outer,
        ψsd_outer = ψsd_outer,
        boot_sd_hybrid = boot_sd_hybrid,
        retry_fraction = retry_fraction,
        julia_version = string(VERSION)
    )

    println()
    println("Merged final results saved to: ", final_file)
end

# ------------------------------------------------------------
# Command-line mode
# ------------------------------------------------------------

if isempty(ARGS)
    println("Usage:")
    println("  julia ADE_Coverage_LogD_LinearV_M500_B1000.jl 1   # part 1")
    println("  ...")
    println("  julia ADE_Coverage_LogD_LinearV_M500_B1000.jl 5   # part 5")
    println("  julia ADE_Coverage_LogD_LinearV_M500_B1000.jl merge")
    println("  ADE_MASTER_SEED=12026 julia ADE_Coverage_LogD_LinearV_M500_B1000.jl 1   # optional independent seed")
    exit(0)
end

if lowercase(ARGS[1]) == "merge"
    merge_parts()
    exit(0)
end

part_id = try
    parse(Int, ARGS[1])
catch
    error("First argument must be 1,2,3,4,5 or merge.")
end

@assert 1 <= part_id <= n_parts

M = M_part
global_outer_start = (part_id - 1) * M_part + 1
global_outer_stop = part_id * M_part
global_outer_indices = collect(global_outer_start:global_outer_stop)

# Give each part a widely separated reproducible random-number stream.
base_seed = master_seed + (part_id - 1) * 10_000_000

output_prefix =
    "ADE_Coverage_LogD_LinearV_seed$(master_seed)_M$(M_total)_B$(Bboot_cov)_part$(part_id)of$(n_parts)"

checkpoint_file = output_prefix * "_checkpoint.jld2"
checkpoint_tmp  = output_prefix * "_checkpoint_tmp.jld2"
final_file      = output_prefix * "_final.jld2"

println("--------------------------------------------")
println("ADE production coverage run")
println("--------------------------------------------")
println("Part                     = ", part_id, " of ", n_parts)
println("Global outer datasets    = ", global_outer_start, ":", global_outer_stop)
println("Successful outer/part    = ", M)
println("Bootstrap replicates     = ", Bboot_cov)
println("KDE Monte Carlo samples  = ", nsim_cov)
println("Checkpoint every         = ", checkpoint_every, " outer datasets")
println("Output prefix            = ", output_prefix)
println("Master seed              = ", master_seed)
println("Transform                = psi = (log D, v)")
println()

# -----------------------------
# ADE model/data-design constants
# -----------------------------
Dt = 1.0
vt = 0.2
Ut = 600.0
ℓt = 20.0
θtrue = [Dt, vt]
ψtrue = [log(θtrue[1]), θtrue[2]]

x = collect(-50.0:10.0:150.0)
t = collect(0.0:100.0:300)

x_matrix = [xx for xx in x, _ in t]
t_matrix = [tt for _ in x, tt in t]

x_data = vec(x_matrix') |> Vector
t_data = vec(t_matrix') |> Vector

function advection_diffusion_solution(
    x::Float64,
    t::Float64,
    θ::AbstractVector{Float64},
    U::Float64,
    ℓ::Float64
)::Float64

    D = θ[1]
    v = θ[2]

    width2 = ℓ^2 + 4.0 * D * t

    return U * ℓ / sqrt(width2) *
           exp(-(x - v * t)^2 / width2)
end

# Define the BSpline basis functions in the x and t direction.
gauss_order = 7
x_order = 5
t_order = 4

# Phi are the basis functions in x and Psi are the basis functions in t.
(phi,psi) = let 
    x_knots = deleteat!(copy(x), [2, 3, length(x) - 2, length(x) - 1])
    t_knots = deleteat!(copy(t), [2, length(t) - 1])
    phi = BSplineBasis(BSplineOrder(x_order), x_knots);
    psi = BSplineBasis(BSplineOrder(t_order), t_knots);
    (phi,psi)
end;

function construct_design_matrix(x_coords, y_coords, phi, psi; derivative_order_phi=0, derivative_order_psi=0)
# Uses the BSpline Basis functions to construct a design matrix to fit the splines.
    
    # Helper function
    function evaluate_tensor_spline_basis(x_basis, y_basis, x_coord, y_coord)
            # Returns the span x, span y and the corresponding nonzero values.
            x_index, x = x_basis(x_coord)
            y_index, y = y_basis(y_coord)

            x_spans = [x_index + 1 - i for i in eachindex(x) for _ in eachindex(y)]
            y_spans = [y_index + 1 - j for _ in eachindex(x) for j in eachindex(y)]
            basis_value = [x[i] * y[j] for i in eachindex(x) for j in eachindex(y)]

            return (x_spans, y_spans, basis_value)
    end

    ## Construct a sparse matrix containing phi(x_i)*psi(y_i) with specified derivative order applied to each basis.
        num_rows = length(x_coords)
        if (num_rows != length(y_coords))
                error("Covariates in design matrix are not the same size")
        end
        num_nz_basis_functions = order(phi) * order(psi)
        # Sparse Matrix array requirements.
        values = Vector{Float64}(undef, num_nz_basis_functions * num_rows)
        rows = Vector{Int}(undef, num_nz_basis_functions * num_rows)
        cols = Vector{Int}(undef, num_nz_basis_functions * num_rows)

        num_phi_basis = length(phi)
        num_psi_basis = length(psi)
        num_cols = num_phi_basis * num_psi_basis

        basis_phi = x -> phi(x, Derivative(derivative_order_phi))
        basis_psi = x -> psi(x, Derivative(derivative_order_psi))

        for i in eachindex(x_coords)
                x_span, y_span, basis_values = evaluate_tensor_spline_basis(basis_phi, basis_psi, x_coords[i], y_coords[i])
                fill_indices = num_nz_basis_functions * (i - 1) .+ (1:num_nz_basis_functions)
                rows[fill_indices] .= i
                cols[fill_indices] = num_psi_basis * (x_span .- 1) + y_span
                values[fill_indices] = basis_values
        end
        return sparse(rows, cols, values, num_rows, num_cols)
end;


function construct_factor_matrix(f; derivative_order=0, gauss_order::Union{Int,Nothing}=nothing)

        # What components are required.
        knot_locations = unique(knots(f))
        num_knot_spans = length(knot_locations) - 1
        spline_order = order(f)

        # Gauss implementation parameters.
        if (isnothing(gauss_order))
                gauss_order = ceil(Int, 0.5 * (2.0 * order(f) - 1))
        end
        gauss_points = zip(gausslegendre(gauss_order)...)

        # Number of quadrature points
        num_quadrature_points = gauss_order * num_knot_spans
        nz_per_row = order(f)
        num_cols = length(f) # This is not perfect as it is not removing the zero lengths 
        num_rows = num_quadrature_points

        non_zero_elements = num_rows * nz_per_row
        values = Vector{Float64}(undef, non_zero_elements)
        rows = Vector{Int}(undef, non_zero_elements)
        cols = Vector{Int}(undef, non_zero_elements)

        row = 1
        for index in 1:num_knot_spans
                x1 = knot_locations[index]
                x2 = knot_locations[index+1]

                if x1 == x2
                        # Zero contribution to the integral.
                        continue
                end

                # Gauss legendre integration
                J = 0.5 * (x2 - x1)
                shift = 0.5 * (x2 + x1)

                for (xi, _) in gauss_points
                        x = J * xi + shift
                        (f_index, f_eval) = f(x, Derivative(derivative_order))

                        # Evaluate the integral 
                        f_spans = [f_index + 1 - i for i in eachindex(f_eval)]
                        unscaled_integral = [f for f in f_eval]


                        fill_indices = spline_order * (row - 1) .+ (1:spline_order)
                        rows[fill_indices] .= row
                        cols[fill_indices] = f_spans
                        values[fill_indices] = unscaled_integral
                        row += 1
                end
        end
        @assert row == (num_quadrature_points + 1) "Incorrect number of weights and points"
        return sparse(rows, cols, values, num_rows, num_cols)
end;


function generate_gauss_points(f; gauss_order=nothing)
        # What components are required.
        knot_locations = unique(knots(f))
        num_knot_spans = length(knot_locations) - 1

        # Gauss implementation parameters.
        if (isnothing(gauss_order))
                gauss_order = ceil(Int, 0.5 * (2.0 * order(f) - 1))
        end
        gauss_points = zip(gausslegendre(gauss_order)...)

        # Number of quadrature points
        num_quadrature_points = gauss_order * num_knot_spans

        weights = Vector{Float64}(undef, num_quadrature_points)
        points = Vector{Float64}(undef, num_quadrature_points)

        row = 1
        for index in 1:num_knot_spans
                # Start and finish of knot span
                x1 = knot_locations[index]
                x2 = knot_locations[index+1]

                # Gauss legendre integration
                J = 0.5 * (x2 - x1)
                shift = 0.5 * (x2 + x1)

                for (xi, w) in gauss_points
                        points[row] = J * xi + shift
                        weights[row] = J * w
                        row += 1
                end
        end
        @assert row == (num_quadrature_points + 1) "Incorrect number of weights and points"

        return (points, Diagonal(weights))
end;

# ------------------------------------------------------------
# Matrices required for quadrature and PDE evaluation
# ------------------------------------------------------------

x_gauss_points, t_gauss_points, W = let

    x_points, W_x = generate_gauss_points(phi; gauss_order=gauss_order)
    t_points, W_t = generate_gauss_points(psi; gauss_order=gauss_order)

    x_gauss_points = [x for x in x_points for _ in t_points]
    t_gauss_points = [t for _ in x_points for t in t_points]

    (x_gauss_points, t_gauss_points, kron(W_x, W_t))
end

# Design matrix at observation points
X = construct_design_matrix(x_data, t_data, phi, psi)

# First spatial derivative evaluated at the quadrature points
X_x_quadrature_points =
    construct_design_matrix(
        x_gauss_points,
        t_gauss_points,
        phi,
        psi;
        derivative_order_phi = 1,
        derivative_order_psi = 0
    )

# One-dimensional basis and derivative matrices at Gauss points
Q0 = construct_factor_matrix(phi; gauss_order=gauss_order)
Q1 = construct_factor_matrix(phi; derivative_order=1, gauss_order=gauss_order)
Q2 = construct_factor_matrix(phi; derivative_order=2, gauss_order=gauss_order)

R0 = construct_factor_matrix(psi; gauss_order=gauss_order)
R1 = construct_factor_matrix(psi; derivative_order=1, gauss_order=gauss_order)
R2 = construct_factor_matrix(psi; derivative_order=2, gauss_order=gauss_order)

# Weighted tensor-product derivative matrices
etat  = sqrt(W) * kron(Q0, R1)
etatt = sqrt(W) * kron(Q0, R2)
etaxx = sqrt(W) * kron(Q2, R0)
etax  = sqrt(W) * kron(Q1, R0)

# ------------------------------------------------------------
# Transformed advection-diffusion PDE penalty
#
# We work with
#
#     η(x,t) = log u(x,t),     u(x,t) = exp(η(x,t))
#
# so that
#
#     η_t + v η_x - D η_xx - D (η_x)^2 = 0.
#
# The nonlinear factor η_x in (η_x)^2 is held fixed
# at the current spline approximation.
# ------------------------------------------------------------

function construct_penalty_decomposition(h, D, v)

    # Current unweighted spatial derivative η_x at quadrature points
    eta_x_old = X_x_quadrature_points * h

    # Weighted linearized PDE operator
    P =
        etat -
        D * etaxx +
        Diagonal(v .- D .* eta_x_old) * etax

    return P
end


# ------------------------------------------------------------
# Poisson observation log-likelihood
# ------------------------------------------------------------

function poisson_loglikelihood(data, h)

    mu = exp.(X * h)

    distribution = Poisson.(mu)

    return sum(logpdf.(distribution, data))
end


# ------------------------------------------------------------
# Integrated squared PDE residual
# ------------------------------------------------------------

function model_penalty(h, D, v)

    P = construct_penalty_decomposition(h, D, v)

    residual = P * h

    return sum(abs2, residual)
end

# ------------------------------------------------------------
# Generalized profiling fit for the advection-diffusion PDE
# Robust version: numerical failures return converged = false
# ------------------------------------------------------------

function GPfit(
    data;
    niter = 5,
    weight_damping = 1.0,
    nIRLS = 5,
    IRLStol = 1.0e-4,
    IRLS_step_initial = 0.1,
    IRLS_step = 0.2,
    verbose = false
)

    # --------------------------------------------------------
    # Parameter update
    # --------------------------------------------------------

    function update_parameters(h)

        # Do not attempt linear algebra with invalid spline coefficients
        if !all(isfinite, h)
            return [NaN, NaN], false
        end

        try

            eta_x =
                X_x_quadrature_points * h

            if !all(isfinite, eta_x)
                return [NaN, NaN], false
            end

            eta_x_gauss =
                Diagonal(eta_x)

            b1 =
                h' * (etat' * etax) * h

            b2 =
                -h' *
                (
                    etat' * eta_x_gauss * etax +
                    etat' * etaxx
                ) *
                h

            A11 =
                h' * etax' * etax * h

            A12 =
                -h' *
                (
                    etax' * eta_x_gauss * etax +
                    etax' * etaxx
                ) *
                h

            A21 =
                A12

            A22 =
                h' *
                (
                    etax' * eta_x_gauss^2 * etax +
                    etaxx' * etaxx +
                    2.0 * etax' * eta_x_gauss * etaxx
                ) *
                h

            Aθ =
                [A12 A11;
                 A22 A21]

            bθ =
                -[b1, b2]

            if !all(isfinite, Aθ) ||
               !all(isfinite, bθ)

                return [NaN, NaN], false
            end

            θ =
                Aθ \ bθ

            if !all(isfinite, θ)
                return [NaN, NaN], false
            end

            return θ, true

        catch err

            if verbose
                println(
                    "Parameter update failed: ",
                    err
                )
            end

            return [NaN, NaN], false
        end
    end


    # --------------------------------------------------------
    # IRLS spline update
    # --------------------------------------------------------

    function update_splines_IRLS(
        data,
        X,
        penalty_matrix,
        lambda_data,
        lambda_model,
        h,
        max_iters,
        tol,
        step
    )

        iter =
            0

        converged =
            false

        residual =
            Inf

        # h is always the last accepted finite iterate
        hcurrent =
            copy(h)

        while !converged &&
              iter < max_iters

            iter +=
                1

            # ------------------------------------------------
            # Current PDE penalty matrix
            # ------------------------------------------------

            P =
                try
                    penalty_matrix(hcurrent)
                catch
                    return hcurrent, false
                end

            if !all(isfinite, P)
                return hcurrent, false
            end


            # ------------------------------------------------
            # Current Poisson quantities
            # ------------------------------------------------

            eta =
                X * hcurrent

            if !all(isfinite, eta)
                return hcurrent, false
            end

            mu =
                exp.(eta)

            # exp(eta) can overflow or underflow numerically.
            # If this occurs, reject this IRLS attempt rather
            # than allowing NaN/Inf values to propagate.
            if !all(isfinite, mu) ||
               any(mu .<= 0.0)

                return hcurrent, false
            end

            W =
                mu

            z =
                eta .+
                (data .- mu) ./ mu

            if !all(isfinite, z)
                return hcurrent, false
            end


            # ------------------------------------------------
            # Data contribution
            # ------------------------------------------------

            sqrtweights =
                sqrt.(lambda_data .* W)

            if !all(isfinite, sqrtweights)
                return hcurrent, false
            end

            A_data =
                Diagonal(sqrtweights) * X

            b_data =
                sqrtweights .* z


            # ------------------------------------------------
            # PDE penalty contribution
            # ------------------------------------------------

            if !isfinite(lambda_model) ||
               lambda_model < 0.0

                return hcurrent, false
            end

            A_model =
                sqrt(lambda_model) * P

            b_model =
                zeros(size(P, 1))


            # ------------------------------------------------
            # Combined least-squares problem
            # ------------------------------------------------

            A =
                vcat(
                    A_data,
                    A_model
                )

            b =
                vcat(
                    b_data,
                    b_model
                )

            if !all(isfinite, A) ||
               !all(isfinite, b)

                return hcurrent, false
            end


            # ------------------------------------------------
            # Least-squares candidate
            # ------------------------------------------------

            h_LS =
                try
                    A \ b
                catch
                    return hcurrent, false
                end

            if !all(isfinite, h_LS)
                return hcurrent, false
            end


            # ------------------------------------------------
            # Damped IRLS candidate
            # ------------------------------------------------

            htrial =
                hcurrent .+
                step .* (h_LS .- hcurrent)

            if !all(isfinite, htrial)
                return hcurrent, false
            end


            # ------------------------------------------------
            # Convergence check
            # ------------------------------------------------

            residual =
                norm(htrial .- hcurrent) /
                max(
                    norm(hcurrent),
                    eps(Float64)
                )

            if !isfinite(residual)
                return hcurrent, false
            end

            # Accept finite candidate
            hcurrent =
                htrial

            converged =
                residual < tol
        end


        if verbose

            println(
                "IRLS: ",
                iter,
                " iterations, relative change = ",
                residual
            )
        end


        if !converged && verbose

    @warn(
        "IRLS did not converge",
        iterations = iter,
        residual = residual,
        step = step
    )
end


        return hcurrent, converged
    end


    # --------------------------------------------------------
    # Initial spline approximation
    # --------------------------------------------------------

    weights =
        [1.0, 0.1]

    h, converged_initial =
        let

            h0 =
                zeros(size(X, 2))

            ridge_matrix =
                spdiagm(
                    0 =>
                    ones(size(X, 2))
                )

            ridge_penalty(_) =
                ridge_matrix

            update_splines_IRLS(
                data,
                X,
                ridge_penalty,
                weights[1],
                weights[2],
                h0,
                nIRLS,
                IRLStol,
                IRLS_step_initial
            )
        end


    # If initial IRLS fails, do not attempt parameter update
    if !converged_initial ||
       !all(isfinite, h)

        if verbose
            println(
                "GPfit stopped: initial IRLS failed."
            )
        end

        return [NaN, NaN], h, false
    end


    # --------------------------------------------------------
    # Initial PDE parameter estimate
    # --------------------------------------------------------

    θnew, parameters_ok =
        update_parameters(h)

    if !parameters_ok

        if verbose
            println(
                "GPfit stopped: initial parameter update failed."
            )
        end

        return θnew, h, false
    end


    if verbose

        println(
            "Initial parameters θ = ",
            θnew
        )
    end


    # --------------------------------------------------------
    # Generalized profiling iterations
    # --------------------------------------------------------

    ϵ =
        1.0e-10

    for ii in 1:niter

        # ----------------------------------------------------
        # Current discrepancy measures
        # ----------------------------------------------------

        data_measure =
            try
                abs(
                    poisson_loglikelihood(
                        data,
                        h
                    )
                )
            catch
                Inf
            end

        model_measure =
            try
                model_penalty(
                    h,
                    θnew[1],
                    θnew[2]
                )
            catch
                Inf
            end


        if !isfinite(data_measure) ||
           !isfinite(model_measure)

            if verbose
                println(
                    "GPfit stopped: non-finite discrepancy ",
                    "at GP iteration ",
                    ii
                )
            end

            return θnew, h, false
        end


        # ----------------------------------------------------
        # Raw discrepancy weights
        # ----------------------------------------------------

        if ii == 1

            wd_raw =
                1.0

        else

            wd_raw =
                1.0 /
                max(
                    data_measure,
                    ϵ
                )

        end

        wm_raw =
            1.0 /
            max(
                model_measure,
                ϵ
            )


        if !isfinite(wd_raw) ||
           !isfinite(wm_raw)

            return θnew, h, false
        end


        # ----------------------------------------------------
        # Damped discrepancy-weight update
        # ----------------------------------------------------

        α =
            weight_damping

        weights[1] =
            (1.0 - α) * weights[1] +
            α * wd_raw

        weights[2] =
            (1.0 - α) * weights[2] +
            α * wm_raw


        # ----------------------------------------------------
        # Linearized transformed-PDE penalty
        # ----------------------------------------------------

        penalty_matrix =
            h_current ->
                construct_penalty_decomposition(
                    h_current,
                    θnew[1],
                    θnew[2]
                )


        # ----------------------------------------------------
        # Update spline coefficients
        # ----------------------------------------------------

        h_candidate, converged_irls =
            update_splines_IRLS(
                data,
                X,
                penalty_matrix,
                weights[1],
                weights[2],
                h,
                nIRLS,
                IRLStol,
                IRLS_step
            )


        # ----------------------------------------------------
        # IMPORTANT:
        # Stop this GPfit attempt immediately if IRLS fails.
        # The bootstrap routine can then retry the SAME data
        # using a smaller IRLS step.
        # ----------------------------------------------------

        if !converged_irls ||
           !all(isfinite, h_candidate)

            if verbose
                println(
                    "GPfit stopped: IRLS failed at GP iteration ",
                    ii,
                    " with step ",
                    IRLS_step
                )
            end

            return θnew, h, false
        end


        # Accept successful spline update
        h =
            h_candidate


        # ----------------------------------------------------
        # Update physical PDE parameters
        # ----------------------------------------------------

        θcandidate, parameters_ok =
            update_parameters(h)

        if !parameters_ok

            if verbose
                println(
                    "GPfit stopped: parameter update failed ",
                    "at GP iteration ",
                    ii
                )
            end

            return θnew, h, false
        end

        θnew =
            θcandidate


        if verbose

            println()
            println(
                "GP iteration ",
                ii
            )

            println(
                "θ = [D, v] = ",
                θnew
            )

            println(
                "Data measure = ",
                data_measure
            )

            println(
                "PDE penalty = ",
                model_measure
            )

            println(
                "Weights = ",
                weights
            )
        end
    end


    # Every required stage converged successfully
    return θnew, h, true
end

# ------------------------------------------------------------
# Two-dimensional Gaussian KDE for PDE parameter uncertainty
# ------------------------------------------------------------

function KDE2D(
    sample;
    bandwidth = nothing,
    bandwidth_scale = 1.0,
    nsim = 20_000,
    rng = Random.default_rng()
)

    d, B = size(sample)

    @assert d == 2

    # --------------------------------------------------------
    # Scott-rule bandwidths
    # --------------------------------------------------------

    if bandwidth === nothing

        s =
            vec(std(sample, dims = 2))

        Scott =
            B^(-1.0 / (d + 4.0))

        h =
            bandwidth_scale .* Scott .* s

    else

        h =
            Float64.(collect(bandwidth))

    end

    # Protect against zero bandwidth
    h =
        max.(h, sqrt(eps(Float64)))


    # --------------------------------------------------------
    # Multivariate Gaussian KDE
    # --------------------------------------------------------

    function density(x)

        val =
            0.0

        for bb in 1:B

            z =
                (x .- sample[:, bb]) ./ h

            val +=
                exp(
                    -0.5 *
                    sum(z.^2)
                )
        end

        normconst =
            B *
            (2.0 * π)^(d / 2) *
            prod(h)

        return val / normconst
    end


    # --------------------------------------------------------
    # Monte Carlo samples from fitted KDE
    # --------------------------------------------------------

    sim =
        zeros(d, nsim)

    simdensity =
        zeros(nsim)

    for mm in 1:nsim

        # Select one Gaussian kernel component
        bb =
            rand(rng, 1:B)

        # Draw from that component
        sim[:, mm] =
            sample[:, bb] .+
            h .* randn(rng, d)

        # Evaluate KDE density at simulated point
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


# ------------------------------------------------------------
# Density thresholds for requested highest-density probabilities
# ------------------------------------------------------------

function KDEthresholds2D(kd, qvalues)

    return [
        quantile(
            kd.simdensity,
            1.0 - q
        )
        for q in qvalues
    ]

end


# ------------------------------------------------------------
# Test whether a parameter vector lies inside a KDE region
# ------------------------------------------------------------

function insideKDE2D(x, kd, cq)

    return kd.density(x) >= cq

end

# ------------------------------------------------------------
# Parametric bootstrap for the advection-diffusion PDE
# Robust version with automatic IRLS retry and redraw
# ------------------------------------------------------------

function GPbootstrap_PDE(
    θhat,
    Bboot,
    x_data,
    t_data,
    U,
    ℓ;
    rng = Random.default_rng(),
    niter = 5,
    weight_damping = 1.0,
    nIRLS = 1000,
    IRLStol = 1.0e-4,
    IRLS_step_initial = 0.1,
    IRLS_steps = (0.2, 0.15, 0.10, 0.075, 0.05),
    progress_every = 5,
    max_failed = 100
)

    θboot =
        zeros(
            length(θhat),
            Bboot
        )

    retry_level =
        zeros(
            Int,
            Bboot
        )

    # Exact PDE solution at fitted parameters
    mu_boot = [
        advection_diffusion_solution(
            x_data[ii],
            t_data[ii],
            θhat,
            U,
            ℓ
        )
        for ii in eachindex(x_data)
    ]

    # --------------------------------------------------------
    # Successful bootstrap replicate counter
    # --------------------------------------------------------

    bb =
        1

    nfailed =
        0

    nattempt =
        0


    while bb <= Bboot

        nattempt +=
            1


        # ----------------------------------------------------
        # Generate one bootstrap dataset
        # ----------------------------------------------------

        data_boot = [
            rand(
                rng,
                Poisson(mu)
            )
            for mu in mu_boot
        ]


        converged =
            false

        θtmp =
            fill(
                NaN,
                length(θhat)
            )

        htmp =
            nothing


        # ----------------------------------------------------
        # Retry SAME dataset with progressively smaller steps
        # ----------------------------------------------------

        for (jj, step) in enumerate(IRLS_steps)

            try

                θtmp, htmp, converged =
                    GPfit(
                        data_boot;
                        niter = niter,
                        weight_damping = weight_damping,
                        nIRLS = nIRLS,
                        IRLStol = IRLStol,
                        IRLS_step_initial = IRLS_step_initial,
                        IRLS_step = step,
                        verbose = false
                    )

                converged =
                    converged &&
                    all(isfinite, θtmp) &&
                    θtmp[1] > 0.0 &&
                    htmp !== nothing &&
                    all(isfinite, htmp)

            catch

                converged =
                    false

            end


            if converged

                retry_level[bb] =
                    jj - 1

                break

            end
        end


        # ----------------------------------------------------
        # If this dataset fails every attempt, discard it
        # and generate a new bootstrap dataset.
        # ----------------------------------------------------

        if !converged

            nfailed +=
                1

            @warn(
                "Discarding bootstrap dataset after all IRLS steps failed",
                successful_replicates = bb - 1,
                failed_datasets = nfailed,
                total_attempts = nattempt
            )

            if nfailed >= max_failed

                error(
                    "Too many bootstrap datasets failed: " *
                    "$nfailed failures in $nattempt attempts."
                )

            end

            continue
        end


        # ----------------------------------------------------
        # Store successful bootstrap estimate
        # ----------------------------------------------------

        θboot[:, bb] .=
            θtmp


        if progress_every > 0 &&
           (bb == 1 || mod(bb, progress_every) == 0)

            println(
                "Bootstrap replicate ",
                bb,
                " of ",
                Bboot,
                " completed",
                "   failed datasets = ",
                nfailed
            )

            flush(stdout)
        end


        bb +=
            1

    end


    # --------------------------------------------------------
    # Numerical diagnostic
    # --------------------------------------------------------

    println()

    println(
        "Bootstrap complete: ",
        Bboot,
        " successful fits from ",
        nattempt,
        " generated datasets."
    )

    println(
        "Discarded datasets = ",
        nfailed,
        " (",
        round(
            100 * nfailed / nattempt,
            digits = 3
        ),
        "%)"
    )


    return θboot, retry_level
end

# ============================================================
# Robust retry helper for each OUTER GP fit
# ============================================================

function GPfit_retry_outer(
    data_outer;
    steps = gp_IRLS_steps
)

    for (jj, step) in enumerate(steps)

        θtmp, htmp, ok =
            GPfit(
                data_outer;
                niter = gp_niter,
                weight_damping = gp_weight_damping,
                nIRLS = gp_nIRLS,
                IRLStol = gp_IRLStol,
                IRLS_step_initial = gp_IRLS_step_initial,
                IRLS_step = step,
                verbose = false
            )

        ok =
            ok &&
            all(isfinite, θtmp) &&
            θtmp[1] > 0.0 &&
            htmp !== nothing &&
            all(isfinite, htmp)

        if ok
            return θtmp, htmp, true, jj - 1
        end
    end

    return fill(NaN, 2), nothing, false, length(steps)
end


# ============================================================
# Allocate coverage storage
# ============================================================

covered_q = falses(nq, M)
data_outer_all = zeros(Int, length(x_data), M)
θhat_outer_all = zeros(2, M)
θboot_outer_all = zeros(2, Bboot_cov, M)
ψhat_outer_all = zeros(2, M)
ψboot_outer_all = zeros(2, Bboot_cov, M)
bandwidth_outer_all = zeros(2, M)
cq_outer_all = zeros(nq, M)
retry_outer_all = zeros(Int, Bboot_cov, M)
outer_retry_level = zeros(Int, M)

completed = 0
outer_attempts = 0
outer_failed = 0


# ============================================================
# Resume from checkpoint when available
# ============================================================

if resume_from_checkpoint && isfile(checkpoint_file)

    println("Loading checkpoint: ", checkpoint_file)
    state = load(checkpoint_file)

    @assert state["M"] == M
    @assert state["Bboot_cov"] == Bboot_cov
    @assert state["nsim_cov"] == nsim_cov
    @assert state["master_seed"] == master_seed
    @assert state["transform"] == "psi = (log D, v)"
    if haskey(state, "part_id")
        @assert state["part_id"] == part_id
    end

    completed = state["completed"]
    outer_attempts = state["outer_attempts"]
    outer_failed = state["outer_failed"]

    covered_q = state["covered_q"]
    data_outer_all = state["data_outer_all"]
    θhat_outer_all = state["θhat_outer_all"]
    θboot_outer_all = state["θboot_outer_all"]
    ψhat_outer_all = state["ψhat_outer_all"]
    ψboot_outer_all = state["ψboot_outer_all"]
    bandwidth_outer_all = state["bandwidth_outer_all"]
    cq_outer_all = state["cq_outer_all"]
    retry_outer_all = state["retry_outer_all"]
    outer_retry_level = state["outer_retry_level"]

    println("Restarting after ", completed, " successful outer datasets.")
end


# ============================================================
# True Poisson means for outer simulation
# ============================================================

mu_outer_true = [
    advection_diffusion_solution(
        x_data[ii],
        t_data[ii],
        θtrue,
        Ut,
        ℓt
    )
    for ii in eachindex(x_data)
]


# ============================================================
# Outer coverage simulation
# M counts SUCCESSFUL outer datasets.
# A pathological outer dataset is discarded and redrawn.
# ============================================================

mm = completed + 1

while mm <= M

    global outer_attempts = outer_attempts + 1

    println()
    global_mm = global_outer_start + mm - 1

    println(
        "Part ", part_id, ": outer dataset ", mm, " of ", M,
        "   [global ", global_mm, " of ", M_total, "]",
        "   (attempt ", outer_attempts,
        ", failed outer datasets = ", outer_failed, ")"
    )
    flush(stdout)

    rng_outer =
        MersenneTwister(base_seed + outer_attempts)

    rng_boot =
        MersenneTwister(base_seed + 1_000_000 + outer_attempts)

    rng_kde =
        MersenneTwister(base_seed + 2_000_000 + outer_attempts)

    # Generate one outer Poisson dataset at the true parameter
    data_outer = [
        rand(rng_outer, Poisson(mu))
        for mu in mu_outer_true
    ]

    # Robust outer GP fit
    θhat_outer, _, converged_outer, outer_retry =
        GPfit_retry_outer(data_outer)

    if !converged_outer

        global outer_failed = outer_failed + 1

        @warn(
            "Discarding outer dataset after all IRLS steps failed",
            successful_outer = mm - 1,
            outer_attempts = outer_attempts,
            outer_failed = outer_failed
        )

        continue
    end

    # Parametric bootstrap for this successful outer fit.
    # A very rare failure of the complete inner bootstrap causes this
    # outer dataset to be discarded rather than terminating the HPC job.
    θboot_outer = nothing
    retry_level = nothing

    try

        θboot_outer, retry_level =
            GPbootstrap_PDE(
                θhat_outer,
                Bboot_cov,
                x_data,
                t_data,
                Ut,
                ℓt;
                rng = rng_boot,
                niter = gp_niter,
                weight_damping = gp_weight_damping,
                nIRLS = gp_nIRLS,
                IRLStol = gp_IRLStol,
                IRLS_step_initial = gp_IRLS_step_initial,
                IRLS_steps = gp_IRLS_steps,
                progress_every = 0
            )

    catch err

        msg = sprint(showerror, err)

        if occursin("Too many bootstrap datasets failed", msg)

            global outer_failed = outer_failed + 1

            @warn(
                "Discarding outer dataset because its inner bootstrap failed repeatedly",
                successful_outer = mm - 1,
                outer_attempts = outer_attempts,
                outer_failed = outer_failed
            )

            continue

        else
            rethrow(err)
        end
    end

    # ------------------------------------------------------------
    # Transform fitted and bootstrap estimates to hybrid parameter space (log D, v)
    # ------------------------------------------------------------

    @assert θhat_outer[1] > 0.0
    @assert all(θboot_outer[1, :] .> 0.0)

    ψhat_outer =
        [log(θhat_outer[1]), θhat_outer[2]]

    ψboot_outer =
        similar(θboot_outer, Float64)

    ψboot_outer[1, :] .=
        log.(θboot_outer[1, :])

    ψboot_outer[2, :] .=
        θboot_outer[2, :]

    # ------------------------------------------------------------
    # Reflected/basic bootstrap sample in hybrid parameter space ψ = (log D, v)
    # ------------------------------------------------------------

    ψconf_outer =
        2.0 .* reshape(ψhat_outer, 2, 1) .-
        ψboot_outer

    # ------------------------------------------------------------
    # KDE and thresholds in hybrid parameter space ψ = (log D, v)
    # ------------------------------------------------------------

    kd_outer =
        KDE2D(
            ψconf_outer;
            bandwidth_scale = kde_bandwidth_scale,
            nsim = nsim_cov,
            rng = rng_kde
        )

    cq =
        KDEthresholds2D(
            kd_outer,
            qvalues
        )

    # Store only after the complete outer calculation succeeds
    data_outer_all[:, mm] .= data_outer
    θhat_outer_all[:, mm] .= θhat_outer
    θboot_outer_all[:, :, mm] .= θboot_outer
    ψhat_outer_all[:, mm] .= ψhat_outer
    ψboot_outer_all[:, :, mm] .= ψboot_outer
    bandwidth_outer_all[:, mm] .= kd_outer.bandwidth
    cq_outer_all[:, mm] .= cq
    retry_outer_all[:, mm] .= retry_level
    outer_retry_level[mm] = outer_retry

    for ii in eachindex(qvalues)
        covered_q[ii, mm] =
            insideKDE2D(
                ψtrue,
                kd_outer,
                cq[ii]
            )
    end

    println("Outer estimate = ", θhat_outer)
    println("Bootstrap retries = ", count(>(0), retry_level))
    println("True parameter inside 95% region = ", covered_q[1, mm])

    global completed = mm

    # Checkpoint after successful outer datasets
    if mod(completed, checkpoint_every) == 0 || completed == M

        println("Saving checkpoint after outer dataset ", completed)
        flush(stdout)

        jldsave(
            checkpoint_tmp;
            completed = completed,
            outer_attempts = outer_attempts,
            outer_failed = outer_failed,
            M = M,
            M_total = M_total,
            n_parts = n_parts,
            part_id = part_id,
            global_outer_start = global_outer_start,
            global_outer_stop = global_outer_stop,
            global_outer_indices = global_outer_indices,
            master_seed = master_seed,
            transform = "psi = (log D, v)",
            Bboot_cov = Bboot_cov,
            nsim_cov = nsim_cov,
            qvalues = qvalues,
            gp_niter = gp_niter,
            gp_weight_damping = gp_weight_damping,
            gp_nIRLS = gp_nIRLS,
            gp_IRLStol = gp_IRLStol,
            gp_IRLS_step_initial = gp_IRLS_step_initial,
            gp_IRLS_steps = collect(gp_IRLS_steps),
            kde_bandwidth_scale = kde_bandwidth_scale,
            base_seed = base_seed,
            θtrue = θtrue,
            ψtrue = ψtrue,
            Ut = Ut,
            ℓt = ℓt,
            x = x,
            t = t,
            x_data = x_data,
            t_data = t_data,
            covered_q = covered_q,
            data_outer_all = data_outer_all,
            θhat_outer_all = θhat_outer_all,
            θboot_outer_all = θboot_outer_all,
            ψhat_outer_all = ψhat_outer_all,
            ψboot_outer_all = ψboot_outer_all,
            bandwidth_outer_all = bandwidth_outer_all,
            cq_outer_all = cq_outer_all,
            retry_outer_all = retry_outer_all,
            outer_retry_level = outer_retry_level,
            julia_version = string(VERSION)
        )

        mv(checkpoint_tmp, checkpoint_file; force = true)
    end

    global mm = mm + 1
end


# ============================================================
# Coverage summaries
# ============================================================

coverage_q =
    vec(sum(covered_q, dims = 2)) ./ M

MCSE_q =
    sqrt.(coverage_q .* (1.0 .- coverage_q) ./ M)

θmean_outer =
    vec(mean(θhat_outer_all, dims = 2))

θbias_outer =
    θmean_outer .- θtrue

θsd_outer =
    vec(std(θhat_outer_all, dims = 2))

boot_sd = zeros(2)

for jj in 1:M
    boot_sd .+=
        vec(std(θboot_outer_all[:, :, jj], dims = 2)) ./ M
end

ψmean_outer =
    vec(mean(ψhat_outer_all, dims = 2))

ψbias_outer =
    ψmean_outer .- ψtrue

ψsd_outer =
    vec(std(ψhat_outer_all, dims = 2))

boot_sd_hybrid = zeros(2)

for jj in 1:M
    boot_sd_hybrid .+=
        vec(std(ψboot_outer_all[:, :, jj], dims = 2)) ./ M
end

nretry = count(>(0), retry_outer_all)
retry_fraction = nretry / length(retry_outer_all)

println()
println("--------------------------------------------")
println("PDE coverage summary")
println("--------------------------------------------")
println("Part                     = ", part_id, " of ", n_parts)
println("Global outer datasets    = ", global_outer_start, ":", global_outer_stop)
println("Successful outer datasets = ", M)
println("Total outer attempts      = ", outer_attempts)
println("Discarded outer datasets  = ", outer_failed)
println("True parameter            = ", θtrue)
println("Mean outer estimate       = ", θmean_outer)
println("Outer bias                = ", θbias_outer)
println("Outer SD                  = ", θsd_outer)
println("Mean bootstrap SD         = ", boot_sd)
println("Bootstrap SD / outer SD   = ", boot_sd ./ θsd_outer)
println("Bootstrap retry fraction  = ", retry_fraction)

println()
println("Hybrid parameter scale (log D, v):")
println("True transformed parameter = ", ψtrue)
println("Mean transformed estimate  = ", ψmean_outer)
println("Transformed-scale bias     = ", ψbias_outer)
println("Transformed-scale SD       = ", ψsd_outer)
println("Mean bootstrap transformed SD = ", boot_sd_hybrid)
println("Bootstrap / outer transformed SD = ", boot_sd_hybrid ./ ψsd_outer)

println()
println("Internal KDE mass     Empirical coverage")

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


# ============================================================
# Final output for transfer back to the local machine
# ============================================================

jldsave(
    final_file;
    completed = M,
    outer_attempts = outer_attempts,
    outer_failed = outer_failed,
    M = M,
    M_total = M_total,
    n_parts = n_parts,
    part_id = part_id,
    global_outer_start = global_outer_start,
    global_outer_stop = global_outer_stop,
    global_outer_indices = global_outer_indices,
    master_seed = master_seed,
    transform = "psi = (log D, v)",
    Bboot_cov = Bboot_cov,
    nsim_cov = nsim_cov,
    qvalues = qvalues,
    gp_niter = gp_niter,
    gp_weight_damping = gp_weight_damping,
    gp_nIRLS = gp_nIRLS,
    gp_IRLStol = gp_IRLStol,
    gp_IRLS_step_initial = gp_IRLS_step_initial,
    gp_IRLS_steps = collect(gp_IRLS_steps),
    kde_bandwidth_scale = kde_bandwidth_scale,
    base_seed = base_seed,
    θtrue = θtrue,
    ψtrue = ψtrue,
    Ut = Ut,
    ℓt = ℓt,
    x = x,
    t = t,
    x_data = x_data,
    t_data = t_data,
    covered_q = covered_q,
    data_outer_all = data_outer_all,
    θhat_outer_all = θhat_outer_all,
    θboot_outer_all = θboot_outer_all,
    ψhat_outer_all = ψhat_outer_all,
    ψboot_outer_all = ψboot_outer_all,
    bandwidth_outer_all = bandwidth_outer_all,
    cq_outer_all = cq_outer_all,
    retry_outer_all = retry_outer_all,
    outer_retry_level = outer_retry_level,
    coverage_q = coverage_q,
    MCSE_q = MCSE_q,
    θmean_outer = θmean_outer,
    θbias_outer = θbias_outer,
    θsd_outer = θsd_outer,
    boot_sd = boot_sd,
    ψmean_outer = ψmean_outer,
    ψbias_outer = ψbias_outer,
    ψsd_outer = ψsd_outer,
    boot_sd_hybrid = boot_sd_hybrid,
    retry_fraction = retry_fraction,
    julia_version = string(VERSION)
)

println()
println("Final results saved to: ", final_file)
