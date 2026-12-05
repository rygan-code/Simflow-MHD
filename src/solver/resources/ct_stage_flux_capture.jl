include(joinpath(@__DIR__, "structured_capture_requirements.jl"))

# Preserve the applied face flux until every block has completed its CT update.
# Shared producer buffers can be reused immediately after rk_divergence. Only
# the CTBasicCapture final decomposition and Maxwell flux are retained;
# diagnostic before/after snapshots are not stage inputs.

# Check presence at the physical-step boundary, before any source/CT update.
# Full diagnostic snapshots are optional. Only the actual final EM components
# and optional enabled producer leg are numerical inputs.
function validate_ct_stage_inputs(blocks, workspace;
                                  split_closure::Bool, producer::Bool)
    split_closure || return nothing
    for (bid, block) in blocks
        split_closure && !producer && throw(ArgumentError(
            "CT split-energy closure requires enabled producer capture for local block=$bid"))
        captures = workspace.ct_stage_flux_captures
        capture = captures === nothing ? nothing : get(captures, bid, nothing)
        capture === nothing && throw(ArgumentError(
            "required CT stage flux capture missing for local block=$bid"))
        for direction in 1:3
            em = capture.em[direction]
            (em === nothing || em isa CTDisabledCapture) && throw(ArgumentError(
                "required final CT EM capture disabled for block=$bid direction=$direction"))
            final = ct_capture_final(em)
            final === nothing && throw(ArgumentError(
                "required final CT EM capture disabled for block=$bid direction=$direction"))
            all(value -> value !== nothing, ct_capture_arrays(final)) ||
                throw(ArgumentError("required final CT EM component missing for block=$bid direction=$direction"))
            if producer
                all(component -> capture.producer[direction][component] !== nothing, 3:4) ||
                    throw(ArgumentError("required CT producer component missing for block=$bid direction=$direction"))
            end
        end
        if split_closure
            for name in (:split_energy_rhs5, :split_face_before)
                mapping = getproperty(workspace, name)
                (mapping === nothing || get(mapping, bid, nothing) === nothing) &&
                    throw(ArgumentError("required $name missing for local block=$bid"))
            end
        end
    end
    return nothing
end

function allocate_ct_stage_flux_captures(blocks, em, producer; enabled::Bool)
    captures = Dict{Int,Any}()
    enabled || return captures
    shared = length(blocks) == 1
    g = Int(STRUCTURED_FLUX_TANGENTIAL_HALO)
    for (bid, b) in blocks
        shapes = ((b.Nx+1,b.Ny+2g,b.Nz+2g),
                  (b.Nx+2g,b.Ny+1,b.Nz+2g),
                  (b.Nx+2g,b.Ny+2g,b.Nz+1))
        own_em = shared ? em : ntuple(3) do d
            CTBasicCapture(CTFluxParts(map(a -> similar(a, shapes[d]), ct_capture_arrays(ct_capture_final(em[d])))...))
        end
        own_producer = shared || !CT_PRODUCER_FLUX_CAPTURE ? producer : ntuple(3) do d
            # The first two producer components are never consumed by closure.
            (nothing, nothing, similar(producer[d][3], (shapes[d]...,Ncons)),
             similar(producer[d][4], (shapes[d]...,Ncons)))
        end
        captures[bid] = (; em=own_em, producer=own_producer, shared)
    end
    return captures
end

function save_ct_stage_flux_capture!(capture, em, producer)
    capture.shared && return nothing
    for d in 1:3
        for c in 1:3
            destination = ct_capture_arrays(ct_capture_final(capture.em[d]))[c]
            copyto!(destination, view(ct_capture_arrays(ct_capture_final(em[d]))[c], axes(destination)...))
        end
        if CT_PRODUCER_FLUX_CAPTURE
            for c in 3:4
                destination = capture.producer[d][c]
                copyto!(destination, view(producer[d][c], axes(destination)...))
            end
        end
    end
    return nothing
end
