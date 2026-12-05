# Numerical roles follow the selected closure, not a diagnostic label.
function structured_capture_requirements(; split_closure::Bool, producer::Bool)
    return (; stage_capture_required=split_closure, final_em_required=split_closure,
            producer_required=split_closure,
            stage_producer_selected=split_closure && producer)
end

# Reject unavailable numerical inputs before acquiring buffers or publishing
# dimensions. Explicit false stays false; no diagnostic default overrides it.
function validate_structured_capture_configuration(;
        split_closure::Bool, em::Bool, producer::Bool)
    required = structured_capture_requirements(; split_closure, producer)
    required.final_em_required && !em && throw(ArgumentError(
        "selected CT split-energy closure requires final EM capture " *
        "(CT_EM_FLUX_CAPTURE=true); before/after diagnostic snapshots are optional"))
    required.producer_required && !producer && throw(ArgumentError(
        "CT split-energy closure requires producer capture " *
        "(CT_PRODUCER_FLUX_CAPTURE=true)"))
    return nothing
end

# Both forms retain the same final total/central/dissipative arrays. Full adds
# only the before/after snapshots, in the original allocation order and layout.
function allocate_structured_em_capture(allocate; full_snapshots::Bool)
    return full_snapshots ? ct_full_capture(allocate) :
        CTBasicCapture(CTFluxParts(ntuple(_ -> allocate(), 3)...))
end
