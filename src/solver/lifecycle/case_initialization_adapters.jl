# P4-A.1: adapters own only primitive initialization. Conversion, ghosts,
# restart, CT bootstrap and publication remain with their numerical owners.
function _initialization_builder()
    builder = InitializationRegistry()
    for scope in (:owned, :ghost, :all_local)
        register_region!(builder, CellRegion(scope; scope))
    end
    return builder
end

function prepared_initialization(state)
    if hasproperty(state, :adopted) && state.adopted !== nothing &&
       hasproperty(state.adopted, :initialization)
        return state.adopted.initialization
    end
    runtime = hasproperty(state, :runtime) ? state.runtime : parentmodule(typeof(state))
    runtime !== nothing && _case_isdefined(runtime, :CASE_INITIALIZATION) ||
        throw(ArgumentError("this prepared path has no cell initialization registry"))
    return _case_binding(runtime, :CASE_INITIALIZATION)
end

_initialization_record(value::NamedTuple) = Dict(String(k) => _initialization_record(v) for (k,v) in pairs(value))
_initialization_record(value::Tuple) = [_initialization_record(v) for v in value]
_initialization_record(value::Symbol) = String(value)
_initialization_record(value) = value
initialization_record(prepared::PreparedInitializationRegistry) =
    _initialization_record(initialization_manifest(prepared))

function write_initialization_record(path, prepared)
    open(path, "w") do output
        TOML.print(output, initialization_record(prepared); sorted=true)
    end
    return path
end

function _prepare_structured_initialization!(state, mpi, world)
    runtime = state.runtime
    domain = MPIFailureDomain(world; adapter=MPIFailureAdapter(mpi),
        terminate_handler=_mpi_abort_handler(mpi, world, 99))
    try
        contract = _case_hook_contract!(runtime, :configure_case_initialization!, domain)
        prepared = _mpi_local_agreement!(domain;
                context=(operation=:prepare_cell_initialization,), validate_boundary=false) do
            declarations = _runtime_get(runtime, :CASE_HOOK_CONTRACTS, Dict{Symbol,Symbol}())
            (contract === :collective ||
             get(declarations,:configure_case_initialization!,:purelocal) !== :purelocal) && throw(ArgumentError(
                "configure_case_initialization! must be :purelocal"))
            builder = _initialization_builder()
            contract === :absent || _runtime_call(runtime, :configure_case_initialization!, builder)
            mode = _case_binding(runtime, :initial_state_mode)
            representation = mode === :legacy_point ? :primitive_point : mode
            if builder.initializer === nothing
                callback = context -> begin
                    g = context.geometry
                    offsets = hasproperty(g, :offsets) ? g.offsets : (0, 0, 0)
                    global_dims = hasproperty(g, :global_dims) ? g.global_dims : g.dimensions
                    _invoke_structured_initialize(
                        _case_binding(runtime, :initialize), context.primitive,
                        g.x, g.y, g.z, g.rankx, g.ranky, g.Nprocs, g.dimensions..., g.bid,
                        offsets, global_dims,
                    )
                end
                register_initializer!(builder, CellInitializer(
                    Symbol("LegacyStructured_", state.config.initializer), callback;
                    origin=:legacy, representation,
                    devices=(:cpu,:cuda,:rocm)))
            else
                state.config.initializer == "Custom" || throw(ArgumentError(
                    "registered cell initializer requires initializer=Custom; builtin magnetic defaults remain separate"))
                builder.initializer.origin === :registered || throw(ArgumentError(
                    "extensions cannot claim the legacy initialization adapter"))
                representation === :primitive_point || throw(ArgumentError(
                    "registered primitive initializer requires initial_state_mode=legacy_point"))
                _case_binding(runtime,:EFFECTIVE_DEVICE) === :cpu || throw(ArgumentError(
                    "registered cell initialization currently supports CPU only"))
            end
            freeze_initialization_registry!(builder; mesh_type=:structured,
                equations=(_case_binding(runtime,:equation_type) === :compressible ? :NS :
                    _case_binding(runtime,:equation_type)),
                device=_case_binding(runtime,:EFFECTIVE_DEVICE), representation)
        end
        manifest = initialization_manifest(prepared)
        expected = try
            domain.adapter.broadcast(manifest, 0, world)
        catch error
            _mark_mpi_unusable!(domain, error, catch_backtrace();
                context=(operation=:cell_initialization_manifest,))
            rethrow()
        end
        _mpi_local_agreement!(domain;
                context=(operation=:publish_cell_initialization,), validate_boundary=false) do
            manifest == expected || throw(ArgumentError(
                "cell initialization registration differs across case ranks"))
            nothing
        end
        _mpi_local_agreement!(domain;
                context=(operation=:bind_cell_initialization,), validate_boundary=false) do
            _case_constant!(runtime, :CASE_INITIALIZATION, prepared)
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

_structured_init_types_tuple(arg_types::Tuple) = arg_types
_structured_init_types_tuple(arg_types::Type{<:Tuple}) = Tuple(arg_types.parameters)

function _structured_initialize_accepts_offsets(init_fn, arg_types)
    type_tuple = _structured_init_types_tuple(arg_types)
    method = _runtime_invoke(which, init_fn, Tuple{type_tuple...})
    kw_types = Tuple{NamedTuple, typeof(init_fn), type_tuple...}
    _runtime_invoke(hasmethod, Core.kwcall, kw_types) || return false
    kw_method = _runtime_invoke(which, Core.kwcall, kw_types)
    kw_method.file == method.file && kw_method.line == method.line || return false
    return :offsets in Base.kwarg_decl(method)
end

function _invoke_structured_initialize(
    init_fn, Q, x, y, z, rx, ry, Nprocs, nx, ny, nz, bid,
    offsets::NTuple{3,Int}=(0, 0, 0),
    global_dims::NTuple{3,Int}=(nx, ny, nz),
)
    arg_types = (
        typeof(Q), typeof(x), typeof(y), typeof(z),
        typeof(rx), typeof(ry), typeof(Nprocs),
        typeof(nx), typeof(ny), typeof(nz), typeof(bid),
    )
    if _structured_initialize_accepts_offsets(init_fn, arg_types)
        return _runtime_invoke(
            init_fn, Q, x, y, z, rx, ry, Nprocs, nx, ny, nz, bid;
            offsets=offsets, global_dims=global_dims,
        )
    end
    return _runtime_invoke(
        init_fn, Q, x, y, z, rx, ry, Nprocs, nx, ny, nz, bid,
    )
end

function initialize_structured_cells!(runtime::Module, Q, x, y, z,
                                      rankx, ranky, Nprocs, nx, ny, nz, bid::Int=0;
                                      offsets::NTuple{3,Int}=(0, 0, 0),
                                      global_dims::NTuple{3,Int}=(nx, ny, nz))
    if !_case_isdefined(runtime, :CASE_INITIALIZATION)
        return _invoke_structured_initialize(
            _case_binding(runtime, :initialize),
            Q, x, y, z, rankx, ranky, Nprocs, nx, ny, nz, bid,
            offsets, global_dims,
        )
    end
    prepared = _case_binding(runtime,:CASE_INITIALIZATION)
    ng = Int(_case_binding(runtime,:NG))
    owned = CartesianIndices((ng+1:ng+nx, ng+1:ng+ny, ng+1:ng+nz))
    all_local = CartesianIndices((1:nx+2ng, 1:ny+2ng, 1:nz+2ng))
    coordinate = index -> Tuple(_runtime_call(
        runtime,:structured_cell_center_coordinates, x,y,z,Tuple(index)...))
    geometry = (;x,y,z,rankx,ranky,Nprocs,dimensions=(nx,ny,nz),bid,offsets,global_dims)
    context = InitializerContext(;primitive=Q, geometry, owned, all_local, coordinate,
        topology=(block_id=bid, partition=(rankx,ranky), process_counts=Nprocs), registry=prepared)
    return invoke_cell_initializer!(prepared, context)
end

function _prepare_unstructured_initialization!(runtime::Module, config, block)
    builder = _initialization_builder()
    callback = context -> _runtime_call(
        runtime,:_initialize_unstructured_primitives!, block,
        config.initializer)
    register_initializer!(builder, CellInitializer(Symbol("LegacyUnstructured_",config.initializer),
        callback; origin=:legacy, mesh_types=(:unstructured,),
        equations=(:NS,:compressible,:MHD), devices=(:cpu,:cuda,:rocm)))
    prepared = freeze_initialization_registry!(builder; mesh_type=:unstructured,
        equations=_case_binding(runtime,:equation_type),
        device=_case_binding(runtime,:EFFECTIVE_DEVICE), representation=:primitive_point)
    return prepared
end

function initialize_unstructured_cells!(runtime::Module, block, test_case::String, prepared)
    if prepared === nothing
        return _runtime_call(runtime,:_initialize_unstructured_primitives!,block,test_case)
    end
    prepared.initializer.name === Symbol("LegacyUnstructured_",test_case) ||
        throw(ArgumentError("prepared initializer differs from requested initializer"))
    coordinate = cell -> (block.cell_cx[cell],block.cell_cy[cell],block.cell_cz[cell])
    context = InitializerContext(;primitive=block.Q, geometry=(cell_cx=block.cell_cx,cell_cy=block.cell_cy,cell_cz=block.cell_cz),
        owned=1:block.ncell, all_local=1:block.ncell_tot, coordinate,
        topology=(mesh_type=:unstructured,), registry=prepared)
    return invoke_cell_initializer!(prepared,context)
end
