# Storage layout for a structured solver block.
# Core block geometry and fluid/MPI buffers stay on `Block` directly; optional
# capability buffers live in parametric typed module workspaces (Nothing = 0 bytes
# when inactive) with zero-overhead property forwarding.

if !@isdefined(ElectromagneticsCTWorkspace)
    include(joinpath(@__DIR__, "structured_module_workspaces.jl"))
end

const _BLOCK_SUPER = isdefined(@__MODULE__, :Simflow) ? Simflow.AbstractStructuredBlock : Any

mutable struct Block{EM,IMP,FC,DIAG} <: _BLOCK_SUPER
    id::Int
    Nx::Int
    Ny::Int
    Nz::Int
    rx::Int
    ry::Int
    rz::Int
    ox::Int  # global x-offset (0-indexed, in real cells)
    oy::Int  # global y-offset
    oz::Int  # global z-offset
    Q::GPUArray{FT, 4}
    U::GPUArray{FT, 4}
    ϕ::GPUArray{FT, 3}
    Areai::GPUArray{FT, 3}
    Areaj::GPUArray{FT, 3}
    Areak::GPUArray{FT, 3}
    nxi::GPUArray{FT, 3}
    nyi::GPUArray{FT, 3}
    nzi::GPUArray{FT, 3}
    nxj::GPUArray{FT, 3}
    nyj::GPUArray{FT, 3}
    nzj::GPUArray{FT, 3}
    nxk::GPUArray{FT, 3}
    nyk::GPUArray{FT, 3}
    nzk::GPUArray{FT, 3}
    Vol::GPUArray{FT, 3}
    x::GPUArray{FT, 3}
    y::GPUArray{FT, 3}
    z::GPUArray{FT, 3}
    LTS_dt::GPUArray{FT, 3}
    Un::GPUArray{FT, 4}
    # MPI Buffers
    sbuf_hx::Array{FT, 4}
    sbuf_dx::GPUArray{FT, 4}
    rbuf_hx::Array{FT, 4}
    rbuf_dx::GPUArray{FT, 4}
    sbuf_hx2::Array{FT, 4}
    sbuf_dx2::GPUArray{FT, 4}
    rbuf_hx2::Array{FT, 4}
    rbuf_dx2::GPUArray{FT, 4}
    sbuf_hy::Array{FT, 4}
    sbuf_dy::GPUArray{FT, 4}
    rbuf_hy::Array{FT, 4}
    rbuf_dy::GPUArray{FT, 4}
    sbuf_hz::Array{FT, 4}
    sbuf_dz::GPUArray{FT, 4}
    rbuf_hz::Array{FT, 4}
    rbuf_dz::GPUArray{FT, 4}
    sbuf_hy2::Array{FT, 4}
    sbuf_dy2::GPUArray{FT, 4}
    rbuf_hy2::Array{FT, 4}
    rbuf_dy2::GPUArray{FT, 4}
    sbuf_hz2::Array{FT, 4}
    sbuf_dz2::GPUArray{FT, 4}
    rbuf_hz2::Array{FT, 4}
    rbuf_dz2::GPUArray{FT, 4}
    # Grid dimensions for kernels
    nb::Tuple{Int, Int, Int}
    # Spectral warmup: per-direction-layer stencil coefficients
    stencil_i::GPUArray{FT, 2}
    Δstencil_i::GPUArray{FT, 2}
    lin_phi_i::GPUArray{FT, 1}
    stencil_j::GPUArray{FT, 3}
    Δstencil_j::GPUArray{FT, 3}
    lin_phi_j::GPUArray{FT, 2}
    stencil_k::GPUArray{FT, 3}
    Δstencil_k::GPUArray{FT, 3}
    lin_phi_k::GPUArray{FT, 2}
    stencil_R_i::GPUArray{FT, 2}
    Δstencil_R_i::GPUArray{FT, 2}
    stencil_R_j::GPUArray{FT, 3}
    Δstencil_R_j::GPUArray{FT, 3}
    stencil_R_k::GPUArray{FT, 3}
    Δstencil_R_k::GPUArray{FT, 3}
    intf_filter_i::GPUArray{FT, 1}
    intf_filter_j::GPUArray{FT, 2}
    intf_filter_k::GPUArray{FT, 2}
    filter_σ::NTuple{3, FT}
    # Interblock flags
    is_interblock::NTuple{6, Bool}
    # On-demand typed module workspaces (Nothing when module disabled)
    electromagnetics::EM
    implicit_solver::IMP
    flow_control::FC
    diagnostics::DIAG
end

const _BLOCK_LEGACY_PROPERTY_NAMES = (
    :id, :Nx, :Ny, :Nz, :rx, :ry, :rz, :ox, :oy, :oz,
    :Q, :U, :ϕ, :Areai, :Areaj, :Areak, :nxi, :nyi, :nzi,
    :nxj, :nyj, :nzj, :nxk, :nyk, :nzk, :Vol, :x, :y, :z, :LTS_dt, :Un,
    _EM_WORKSPACE_FIELDS...,
    :sbuf_hx, :sbuf_dx, :rbuf_hx, :rbuf_dx, :sbuf_hx2, :sbuf_dx2, :rbuf_hx2, :rbuf_dx2,
    :sbuf_hy, :sbuf_dy, :rbuf_hy, :rbuf_dy, :sbuf_hz, :sbuf_dz, :rbuf_hz, :rbuf_dz,
    :sbuf_hy2, :sbuf_dy2, :rbuf_hy2, :rbuf_dy2, :sbuf_hz2, :sbuf_dz2, :rbuf_hz2, :rbuf_dz2,
    :nb,
    _IMPLICIT_WORKSPACE_FIELDS...,
    :stencil_i, :Δstencil_i, :lin_phi_i,
    :stencil_j, :Δstencil_j, :lin_phi_j,
    :stencil_k, :Δstencil_k, :lin_phi_k,
    :stencil_R_i, :Δstencil_R_i, :stencil_R_j, :Δstencil_R_j, :stencil_R_k, :Δstencil_R_k,
    :intf_filter_i, :intf_filter_j, :intf_filter_k,
    :filter_σ,
    _DIAGNOSTICS_WORKSPACE_FIELDS...,
    :is_interblock,
    _FLOW_CONTROL_WORKSPACE_FIELDS...,
)

if !isdefined(@__MODULE__, :Simflow)
    Base.propertynames(::Block) = _BLOCK_LEGACY_PROPERTY_NAMES

    @inline function Base.getproperty(b::Block, s::Symbol)
        if s === :addons
            return _block_addons_tuple(
                getfield(b, :electromagnetics),
                getfield(b, :implicit_solver),
                getfield(b, :flow_control),
                getfield(b, :diagnostics),
            )
        elseif s === :Bx_face || s === :By_face || s === :Bz_face ||
               s === :Bx_face_n || s === :By_face_n || s === :Bz_face_n ||
               s === :B0x_face || s === :B0y_face || s === :B0z_face ||
               s === :B0_cell || s === :E_pert || s === :E_pert_n ||
               s === :rho_e_aux || s === :rho_e_aux_n || s === :rho_e_aux_stage ||
               s === :Ex_edge || s === :Ey_edge || s === :Ez_edge || s === :fofc_flag
            ws = getfield(b, :electromagnetics)
            return ws === nothing ? nothing : getfield(ws, s)
        elseif s === :dU_rhs || s === :ΔU || s === :D_inv ||
               s === :σ_i || s === :σ_j || s === :σ_k ||
               s === :U_nm1 || s === :V_krylov || s === :R_base || s === :gmres_workspace
            ws = getfield(b, :implicit_solver)
            return ws === nothing ? nothing : getfield(ws, s)
        elseif s === :fringe_lambda || s === :U_target_fringe ||
               s === :sponge_sigma || s === :sponge_U_target
            ws = getfield(b, :flow_control)
            return ws === nothing ? nothing : getfield(ws, s)
        elseif s === :Q_avg
            ws = getfield(b, :diagnostics)
            return ws === nothing ? nothing : getfield(ws, :Q_avg)
        else
            return getfield(b, s)
        end
    end

    @inline function Base.setproperty!(b::Block, s::Symbol, v)
        if s === :Bx_face || s === :By_face || s === :Bz_face ||
           s === :Bx_face_n || s === :By_face_n || s === :Bz_face_n ||
           s === :B0x_face || s === :B0y_face || s === :B0z_face ||
           s === :B0_cell || s === :E_pert || s === :E_pert_n ||
           s === :rho_e_aux || s === :rho_e_aux_n || s === :rho_e_aux_stage ||
           s === :Ex_edge || s === :Ey_edge || s === :Ez_edge || s === :fofc_flag
            ws = getfield(b, :electromagnetics)
            ws === nothing && throw(ArgumentError("cannot assign Block.$s when electromagnetics workspace is disabled"))
            return setfield!(ws, s, v)
        elseif s === :dU_rhs || s === :ΔU || s === :D_inv ||
               s === :σ_i || s === :σ_j || s === :σ_k ||
               s === :U_nm1 || s === :V_krylov || s === :R_base || s === :gmres_workspace
            ws = getfield(b, :implicit_solver)
            ws === nothing && throw(ArgumentError("cannot assign Block.$s when implicit_solver workspace is disabled"))
            return setfield!(ws, s, v)
        elseif s === :fringe_lambda || s === :U_target_fringe ||
               s === :sponge_sigma || s === :sponge_U_target
            ws = getfield(b, :flow_control)
            ws === nothing && throw(ArgumentError("cannot assign Block.$s when flow_control workspace is disabled"))
            return setfield!(ws, s, v)
        elseif s === :Q_avg
            ws = getfield(b, :diagnostics)
            ws === nothing && throw(ArgumentError("cannot assign Block.$s when diagnostics workspace is disabled"))
            return setfield!(ws, :Q_avg, v)
        else
            return setfield!(b, s, v)
        end
    end
end

# Positional 107-argument constructor preserving exact call compatibility while
# allocating module workspaces only when at least one field in that group is non-nothing.
function Block(
    id, Nx, Ny, Nz, rx, ry, rz, ox, oy, oz,
    Q, U, ϕ, Areai, Areaj, Areak, nxi, nyi, nzi, nxj, nyj, nzj, nxk, nyk, nzk,
    Vol, x, y, z, LTS_dt, Un,
    Bx_face, By_face, Bz_face, Bx_face_n, By_face_n, Bz_face_n,
    B0x_face, B0y_face, B0z_face, B0_cell,
    E_pert, E_pert_n, rho_e_aux, rho_e_aux_n, rho_e_aux_stage,
    Ex_edge, Ey_edge, Ez_edge, fofc_flag,
    sbuf_hx, sbuf_dx, rbuf_hx, rbuf_dx, sbuf_hx2, sbuf_dx2, rbuf_hx2, rbuf_dx2,
    sbuf_hy, sbuf_dy, rbuf_hy, rbuf_dy, sbuf_hz, sbuf_dz, rbuf_hz, rbuf_dz,
    sbuf_hy2, sbuf_dy2, rbuf_hy2, rbuf_dy2, sbuf_hz2, sbuf_dz2, rbuf_hz2, rbuf_dz2,
    nb,
    dU_rhs, ΔU, D_inv, σ_i, σ_j, σ_k, U_nm1, V_krylov, R_base, gmres_workspace,
    stencil_i, Δstencil_i, lin_phi_i, stencil_j, Δstencil_j, lin_phi_j,
    stencil_k, Δstencil_k, lin_phi_k, stencil_R_i, Δstencil_R_i,
    stencil_R_j, Δstencil_R_j, stencil_R_k, Δstencil_R_k,
    filter_σ, Q_avg, is_interblock,
    fringe_lambda, U_target_fringe, sponge_sigma, sponge_U_target,
)
    em_ws = _build_electromagnetics_workspace(
        Bx_face, By_face, Bz_face, Bx_face_n, By_face_n, Bz_face_n,
        B0x_face, B0y_face, B0z_face, B0_cell,
        E_pert, E_pert_n, rho_e_aux, rho_e_aux_n, rho_e_aux_stage,
        Ex_edge, Ey_edge, Ez_edge, fofc_flag,
    )
    imp_ws = _build_implicit_workspace(
        dU_rhs, ΔU, D_inv, σ_i, σ_j, σ_k, U_nm1, V_krylov, R_base, gmres_workspace,
    )
    fc_ws = _build_flow_control_workspace(
        fringe_lambda, U_target_fringe, sponge_sigma, sponge_U_target,
    )
    diag_ws = _build_diagnostics_workspace(Q_avg)
    intf_filter_i = gpu_zeros(FT, length(lin_phi_i))
    intf_filter_j = gpu_zeros(FT, size(lin_phi_j)...)
    intf_filter_k = gpu_zeros(FT, size(lin_phi_k)...)
    return Block(
        id, Nx, Ny, Nz, rx, ry, rz, ox, oy, oz,
        Q, U, ϕ, Areai, Areaj, Areak, nxi, nyi, nzi, nxj, nyj, nzj, nxk, nyk, nzk,
        Vol, x, y, z, LTS_dt, Un,
        sbuf_hx, sbuf_dx, rbuf_hx, rbuf_dx, sbuf_hx2, sbuf_dx2, rbuf_hx2, rbuf_dx2,
        sbuf_hy, sbuf_dy, rbuf_hy, rbuf_dy, sbuf_hz, sbuf_dz, rbuf_hz, rbuf_dz,
        sbuf_hy2, sbuf_dy2, rbuf_hy2, rbuf_dy2, sbuf_hz2, sbuf_dz2, rbuf_hz2, rbuf_dz2,
        nb,
        stencil_i, Δstencil_i, lin_phi_i, stencil_j, Δstencil_j, lin_phi_j,
        stencil_k, Δstencil_k, lin_phi_k, stencil_R_i, Δstencil_R_i,
        stencil_R_j, Δstencil_R_j, stencil_R_k, Δstencil_R_k,
        intf_filter_i, intf_filter_j, intf_filter_k,
        filter_σ, is_interblock,
        em_ws, imp_ws, fc_ws, diag_ws,
    )
end
