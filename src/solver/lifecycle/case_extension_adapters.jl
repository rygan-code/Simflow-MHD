# Preparation is host-local and agrees declarations before setup/I/O or graphs.
function _prepare_structured_case_extensions!(state, mpi, world)
    runtime = state.runtime
    domain = MPIFailureDomain(world; adapter=MPIFailureAdapter(mpi),
        terminate_handler=_mpi_abort_handler(mpi, world, 99))
    try
        _mpi_local_agreement!(domain; context=(operation=:case_extension_entry,), validate_boundary=false) do
            legacy_ok = get(_runtime_get(runtime,:ENV,Base.ENV),"SIMFLOWPP_LEGACY_CASE_SOLVER_HOOK","0") == "1"
            !legacy_ok && _runtime_isdefined(runtime,:configure_case_solver!) && throw(ArgumentError(
                "configure_case_solver!(run_state) is closed; use configure_case_extensions!(builder) and registered source/BC/post/observer slots"))
            nothing
        end
        contract = _case_hook_contract!(runtime,:configure_case_extensions!,domain)
        prepared = _mpi_local_agreement!(domain;
                context=(operation=:prepare_case_extensions,), validate_boundary=false) do
            declarations = _runtime_get(runtime,:CASE_HOOK_CONTRACTS,Dict{Symbol,Symbol}())
            (contract === :collective ||
             get(declarations,:configure_case_extensions!,:purelocal) !== :purelocal) &&
                throw(ArgumentError("configure_case_extensions! must be :purelocal"))
            builder = CaseExtensionBuilder()
            contract === :absent || _runtime_call(runtime,:configure_case_extensions!,builder)
            selection = freeze_case_extensions!(builder)
            _runtime_call(runtime,:validate_structured_case_extensions!,selection)
            selection
        end
        manifest = case_extension_manifest(prepared)
        expected = try
            domain.adapter.broadcast(manifest,0,world)
        catch error
            _mark_mpi_unusable!(domain,error,catch_backtrace(); context=(operation=:case_extension_manifest,))
            rethrow()
        end
        _mpi_local_agreement!(domain;
                context=(operation=:bind_case_extensions,), validate_boundary=false) do
            manifest == expected || throw(ArgumentError("case extension registration differs across case ranks"))
            _case_constant!(runtime,:CASE_EXTENSIONS,prepared)
            nothing
        end
    catch error
        if domain.failure !== nothing && state.lifecycle.primary_error === nothing
            state.lifecycle.primary_error = error
            state.lifecycle.failure = domain.failure
        end
        rethrow()
    end
    return nothing
end

case_extension_manifest(prepared::PreparedCaseExtensions) = (
    entries=Tuple((entry.slot,entry.name,entry.contract,entry.version) for entry in prepared.entries),
    boundary=prepared.boundary === nothing ? nothing : (
        prepared.boundary.name,prepared.boundary.contract,prepared.boundary.fluid_transactions,
        prepared.boundary.bootstrap_q_exchange,
        Tuple(getproperty(prepared.boundary,name) !== nothing for name in
            (:fluid_after,:ct_physical_before,:face_b_after))),
)
