# Lightweight configuration; capture records and reference operators load only on demand.
if !@isdefined(CT_ENERGY_AUDIT_ALGEBRA_LOADED)
    include(joinpath(@__DIR__, "..", "reference", "ct_energy_audit_algebra.jl"))
end
if !@isdefined(CT_DIAGNOSTIC_FLAGS_LOADED)
    include(joinpath(@__DIR__, "..", "..", "..", "core", "config", "ct_diagnostic_flags.jl"))
end

"""Resolve the EM production-capture configuration from the environment.

Same cell/block/file convention as the PRODUCER_FLUX local-energy audit.
The enable flag is fixed when the solver is loaded, matching its include gate.
"""
function ct_em_production_capture_config(blocks; default_cell="1,10,1")
    (;enabled,block,cell,path,step) = ct_em_production_capture_options(;default_cell)
    # resolve the local cell on this rank
    lcell = (0, 0, 0)
    if haskey(blocks, block)
        b = blocks[block]
        owns, li, lj, lk = ct_audit_global_to_local(
            cell, b.ox, b.oy, b.oz, b.Nx, b.Ny, b.Nz,
        )
        owns && (lcell = (li, lj, lk))
    end
    return (enabled=enabled, block=block, cell=cell, lcell=lcell,
            path=path, step=step)
end

