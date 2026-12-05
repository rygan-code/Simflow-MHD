
# EM production emission hook (default OFF).
#
# Regenerates the EM three-snapshot target/control `.dat` captures from the
# REAL production run, mirroring the PRODUCER_FLUX `ct_rusanov_face_build` host-side
# emission pattern.  When `OPENCFD_CT_EM_PRODUCTION_CAPTURE=on`, the solver reads the
# EM capture buffers (shared_em_x/y/z, CTFullCapture) and the PRODUCER_FLUX full
# decomposition at the six faces of the configured target cell after the stage
# flux chain has completed (producer -> p2a -> FOFC replace -> FOFC scale) and
# writes one `.dat` per (step, stage).
#
# Purely observational: no correction, no U5 injection, no task-graph change.
# Default off: no scratch, no kernel, no file.

if !@isdefined(CTEMFaceRecord)
    include(joinpath(@__DIR__, "ct_em_readback.jl"))
end

using Printf

if !@isdefined(ct_em_production_capture_config)
    include(joinpath(@__DIR__, "ct_diagnostic_config.jl"))
end

"""Read the six-face EM three-snapshot + PRODUCER_FLUX decomposition records of `lcell`.

`off` is STRUCTURED_FLUX_TANGENTIAL_HALO (==1 on the production SG07 path).
Uses the same FLUX-space face indices as `ct_rusanov_face_build`
(fidx = (li, lj+off, lk+off) etc.).
"""
function _ct_em_host_value(buffer, indices::Vararg{Int})
    return Float64(only(Array(view(buffer, map(index -> index:index, indices)...))))
end

function ct_em_production_face_records(
    b, lcell, shared_Fx, shared_Fy, shared_Fz,
    shared_em_x, shared_em_y, shared_em_z,
    shared_producer_flux_x, shared_producer_flux_y, shared_producer_flux_z,
    off::Int, stage::Int, step::Int,
)
    li, lj, lk = lcell
    h = off
    recs = CTEMFaceRecord{Float64}[]
    writ5 = Float64[]
    cap5 = Float64[]
    hFs = (shared_Fx, shared_Fy, shared_Fz)
    ems = (shared_em_x, shared_em_y, shared_em_z)
    producer_fluxs = (shared_producer_flux_x, shared_producer_flux_y, shared_producer_flux_z)
    dirs = (:x, :y, :z)
    face_specs = (
        (1, 1, :lo, -1), (2, 1, :hi, +1),
        (3, 2, :lo, -1), (4, 2, :hi, +1),
        (5, 3, :lo, -1), (6, 3, :hi, +1),
    )
    for (face_label, dir_i, side, orient) in face_specs
        if dir_i == 1
            fi, fj, fk = (side == :lo ? li : li + 1), lj + h, lk + h
        elseif dir_i == 2
            fi, fj, fk = li + h, (side == :lo ? lj : lj + 1), lk + h
        else
            fi, fj, fk = li + h, lj + h, (side == :lo ? lk : lk + 1)
        end
        em = ems[dir_i]
        producer_flux = producer_fluxs[dir_i]
        hF = hFs[dir_i]
        before = map(ct_capture_arrays(ct_capture_before(em))) do buffer
            _ct_em_host_value(buffer, fi, fj, fk)
        end
        after = map(ct_capture_arrays(ct_capture_after(em))) do buffer
            _ct_em_host_value(buffer, fi, fj, fk)
        end
        final = map(ct_capture_arrays(ct_capture_final(em))) do buffer
            _ct_em_host_value(buffer, fi, fj, fk)
        end
        area = dir_i == 1 ? _ct_em_host_value(b.Areai, fi + NG, lj + NG, lk + NG) :
               dir_i == 2 ? _ct_em_host_value(b.Areaj, li + NG, fj + NG, lk + NG) :
                            _ct_em_host_value(b.Areak, li + NG, lj + NG, fk + NG)
        push!(recs, CTEMFaceRecord(
            Int(stage), dirs[dir_i], face_label, 1, 0,
            (li, lj, lk), (fi, fj, fk), area, Int8(orient),
            before, after, final,
        ))
        push!(writ5, _ct_em_host_value(hF, fi, fj, fk, 5))
        push!(cap5, _ct_em_host_value(producer_flux[1], fi, fj, fk, 5))
    end
    return (records=recs, written5=writ5, captured5=cap5, step=step, stage=stage)
end

"""Write one (step, stage) EM production capture row-set to the log."""
function ct_em_production_emit(io, six; case_label="mishra2025_magnetic_nozzle",
                                cell_label="")
    println(io, "# --- step=$(six.step) stage=$(six.stage) ---")
    for (i, r) in enumerate(six.records)
        @printf(
            io, "%6d  %1s  %7d  %6d  %d  %s  %s  %.9e  %+d  ",
            r.stage, string(r.direction), r.face_id, r.owner, r.neighbor,
            "($(r.cell[1]),$(r.cell[2]),$(r.cell[3]))",
            "($(r.face_index[1]),$(r.face_index[2]),$(r.face_index[3]))",
            r.area, r.orientation,
        )
        @printf(
            io, "%.9e  %.9e  %.9e  %.9e  %.9e  %.9e  %.9e  %.9e  %.9e  %.9e  %.9e\n",
            r.before[1], r.before[2], r.before[3],
            r.after[1], r.after[2], r.after[3],
            r.final[1], r.final[2], r.final[3],
            six.written5[i], six.captured5[i],
        )
    end
    return nothing
end
