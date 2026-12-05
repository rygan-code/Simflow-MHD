"""Concrete typed per-block workspaces allocated only for active `SolverModule`s."""

mutable struct ElectromagneticsCTWorkspace{A3,A4}
    Bx_face::Union{A3,Nothing}
    By_face::Union{A3,Nothing}
    Bz_face::Union{A3,Nothing}
    Bx_face_n::Union{A3,Nothing}
    By_face_n::Union{A3,Nothing}
    Bz_face_n::Union{A3,Nothing}
    B0x_face::Union{A3,Nothing}
    B0y_face::Union{A3,Nothing}
    B0z_face::Union{A3,Nothing}
    B0_cell::Union{A4,Nothing}
    E_pert::Union{A3,Nothing}
    E_pert_n::Union{A3,Nothing}
    rho_e_aux::Union{A3,Nothing}
    rho_e_aux_n::Union{A3,Nothing}
    rho_e_aux_stage::Union{A3,Nothing}
    Ex_edge::Union{A3,Nothing}
    Ey_edge::Union{A3,Nothing}
    Ez_edge::Union{A3,Nothing}
    fofc_flag::Union{A4,Nothing}
end

mutable struct ImplicitBlockWorkspace{A4,A3,A5,G}
    dU_rhs::Union{A4,Nothing}
    ΔU::Union{A4,Nothing}
    D_inv::Union{A3,Nothing}
    σ_i::Union{A3,Nothing}
    σ_j::Union{A3,Nothing}
    σ_k::Union{A3,Nothing}
    U_nm1::Union{A4,Nothing}
    V_krylov::Union{A5,Nothing}
    R_base::Union{A4,Nothing}
    gmres_workspace::G
end

mutable struct FlowControlWorkspace{A3,A4}
    fringe_lambda::Union{A3,Nothing}
    U_target_fringe::Union{A4,Nothing}
    sponge_sigma::Union{A3,Nothing}
    sponge_U_target::Union{A4,Nothing}
end

mutable struct DiagnosticsBlockWorkspace{A4}
    Q_avg::Union{A4,Nothing}
end

const _EM_WORKSPACE_FIELDS = (
    :Bx_face, :By_face, :Bz_face, :Bx_face_n, :By_face_n, :Bz_face_n,
    :B0x_face, :B0y_face, :B0z_face, :B0_cell, :E_pert, :E_pert_n,
    :rho_e_aux, :rho_e_aux_n, :rho_e_aux_stage,
    :Ex_edge, :Ey_edge, :Ez_edge, :fofc_flag,
)

const _IMPLICIT_WORKSPACE_FIELDS = (
    :dU_rhs, :ΔU, :D_inv, :σ_i, :σ_j, :σ_k,
    :U_nm1, :V_krylov, :R_base, :gmres_workspace,
)

const _FLOW_CONTROL_WORKSPACE_FIELDS = (
    :fringe_lambda, :U_target_fringe, :sponge_sigma, :sponge_U_target,
)

const _DIAGNOSTICS_WORKSPACE_FIELDS = (:Q_avg,)

@inline function _concrete_gpu_array_type(::Val{D}, args...) where {D}
    for item in args
        item isa AbstractArray && ndims(item) == D && return typeof(item)
    end
    return GPUArray{FT,D}
end

@inline function _build_electromagnetics_workspace(args...)
    all(isnothing, args) && return nothing
    A3 = _concrete_gpu_array_type(Val(3), args...)
    A4 = _concrete_gpu_array_type(Val(4), args...)
    return ElectromagneticsCTWorkspace{A3,A4}(args...)
end

@inline function _build_implicit_workspace(args...)
    all(isnothing, args) && return nothing
    A4 = _concrete_gpu_array_type(Val(4), args...)
    A3 = _concrete_gpu_array_type(Val(3), args...)
    A5 = _concrete_gpu_array_type(Val(5), args...)
    gmres = args[end]
    return ImplicitBlockWorkspace{A4,A3,A5,typeof(gmres)}(args...)
end

@inline function _build_flow_control_workspace(args...)
    all(isnothing, args) && return nothing
    A3 = _concrete_gpu_array_type(Val(3), args...)
    A4 = _concrete_gpu_array_type(Val(4), args...)
    return FlowControlWorkspace{A3,A4}(args...)
end

@inline function _build_diagnostics_workspace(q_avg)
    q_avg === nothing && return nothing
    return DiagnosticsBlockWorkspace{typeof(q_avg)}(q_avg)
end

@inline function _block_addons_tuple(em, imp, fc, diag)
    pairs = Pair{Symbol,Any}[]
    em !== nothing && push!(pairs, :electromagnetics => em)
    imp !== nothing && push!(pairs, :implicit_solver => imp)
    fc !== nothing && push!(pairs, :flow_control => fc)
    diag !== nothing && push!(pairs, :diagnostics => diag)
    return NamedTuple{Tuple(first.(pairs))}(Tuple(last.(pairs)))
end
