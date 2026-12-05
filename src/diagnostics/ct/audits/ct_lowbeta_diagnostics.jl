# This opt-in diagnostic runs on a bulk host snapshot. Each array is copied at
# most once, and no CuArray/ROCArray element is accessed from the host loop.
function ct_lowbeta_diagnostic_snapshot(block)
    fields = (:U, :Q, :E_pert, :rho_e_aux, :B0_cell, :Vol,
        :Bx_face, :By_face, :Bz_face,
        :Areai, :nxi, :nyi, :nzi, :Areaj, :nxj, :nyj, :nzj,
        :Areak, :nxk, :nyk, :nzk)
    arrays = map(fields) do field
        array = getproperty(block, field)
        array === nothing || array isa Array ? array : Array(array)
    end
    return merge((; Nx=block.Nx, Ny=block.Ny, Nz=block.Nz), NamedTuple{fields}(arrays))
end

function ct_lowbeta_diagnostic_report(block;
    sample_cells=((1, 10, 1, "target"), (50, 50, 1, "interior")),
)
    h = ct_lowbeta_diagnostic_snapshot(block)
    count = 0
    volume_gap = 0.0
    indices = NTuple{3,Int}[]
    samples = NamedTuple[]
    for k in 1:h.Nz, j in 1:h.Ny, i in 1:h.Nx
        ii, jj, kk = i + NG, j + NG, k + NG
        rho = h.U[ii,jj,kk,1]
        rho > zero(FT) || continue
        kinetic = FT(0.5) * (h.U[ii,jj,kk,2]^2 + h.U[ii,jj,kk,3]^2 +
            h.U[ii,jj,kk,4]^2) / rho
        magnetic = FT(0.5) * INV_MU0_SI * (h.Q[ii,jj,kk,QBX]^2 +
            h.Q[ii,jj,kk,QBY]^2 + h.Q[ii,jj,kk,QBZ]^2)
        internal = h.U[ii,jj,kk,5] - kinetic - magnetic
        if internal < CT_DUAL_E_CONDITION_ENTER * max(kinetic + magnetic, eps(FT))
            count += 1
            # Block.Vol is inverse cell volume, as in the divergence update.
            volume_gap += Float64((ct_carrier_internal_energy(
                h.rho_e_aux[ii,jj,kk], rho, γ) - internal) / h.Vol[ii,jj,kk])
            length(indices) < 12 && push!(indices, (i,j,k))
        end
    end
    for (i, j, k, tag) in sample_cells
        1 <= i <= h.Nx && 1 <= j <= h.Ny && 1 <= k <= h.Nz || continue
        ii, jj, kk = i + NG, j + NG, k + NG
        rho = h.U[ii,jj,kk,1]
        rho > zero(FT) || continue
        _, _, pressure, _, _, magnetic = _structured_raw_thermodynamics(
            h.U, h.Q, ii, jj, kk;
            background_cell=h.B0_cell,
            ind_faces=(h.Bx_face, h.By_face, h.Bz_face),
            metrics=(h.Areai, h.nxi, h.nyi, h.nzi,
                h.Areaj, h.nxj, h.nyj, h.nzj, h.Areak, h.nxk, h.nyk, h.nzk),
            E_pert=h.E_pert, rho_e_aux=h.rho_e_aux,
        )
        kinetic = FT(0.5) * sum(abs2, h.U[ii,jj,kk,2:4]) / rho
        perturbation_internal = nothing
        if h.E_pert !== nothing
            b = ct_recover_cell_b_lsq2_at(
                h.Bx_face, h.By_face, h.Bz_face,
                h.Areai, h.nxi, h.nyi, h.nzi,
                h.Areaj, h.nxj, h.nyj, h.nzj, h.Areak, h.nxk, h.nyk, h.nzk,
                ii, jj, kk,
            )
            cross = sum(h.B0_cell[ii,jj,kk,d] * b[d] for d in 1:3)
            perturbation_internal = h.E_pert[ii,jj,kk] - kinetic -
                INV_MU0_SI * (cross + FT(0.5) * sum(abs2,b))
        end
        push!(samples, (cell=(i,j,k), tag=tag, energy=h.U[ii,jj,kk,5],
            kinetic=kinetic, magnetic=magnetic,
            raw_internal=h.U[ii,jj,kk,5] - kinetic - magnetic,
            auxiliary_internal=ct_carrier_internal_energy(
                h.rho_e_aux[ii,jj,kk], rho, γ),
            recovered_internal=pressure / (γ - one(FT)),
            perturbation_internal=perturbation_internal))
    end
    return (; count, volume_gap, indices, samples)
end

function print_ct_lowbeta_diagnostics(io, block, step)
    block.rho_e_aux === nothing && return nothing
    report = ct_lowbeta_diagnostic_report(block)
    for sample in report.samples
        println(io, ">>> CT-DUAL-ENERGY cell=", sample.cell, " tag=", sample.tag,
            " step=", step, " U5=", sample.energy, " K=", sample.kinetic,
            " M=", sample.magnetic, " raw_ei=", sample.raw_internal,
            " rho_e_aux(s)=", sample.auxiliary_internal,
            " eint_prod(s)=", sample.recovered_internal)
        if sample.perturbation_internal !== nothing
            println(io, ">>> CT-PERTURBATION-ENERGY cell=", sample.cell, " tag=", sample.tag,
                " step=", step, " eint_s2=", sample.perturbation_internal)
        end
    end
    if report.count > 0
        println(io, ">>> CT-LOWBETA step=", step, " block=", block.id,
            " count=", report.count, "/", block.Nx*block.Ny*block.Nz,
            " sumVol_gap=", report.volume_gap, " at", report.indices)
    end
    return nothing
end
