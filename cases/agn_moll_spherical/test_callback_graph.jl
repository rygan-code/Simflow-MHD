# Actual case registration and real ghost graph. Numerical/transport/completion
# services are CPU record mocks; no MPI/GPU imports or initialization.
using Test, Printf
import Simflow
const ROOT = abspath(joinpath(@__DIR__, "..", ".."))
include(joinpath(ROOT,"src","solver","taskgraph","structured_task_graph.jl"))
include(joinpath(ROOT,"src","solver","taskgraph","structured_task_context.jl"))
include(joinpath(ROOT,"src","solver","taskgraph","structured_task_catalog.jl"))
const BC_INTERBLOCK=Int32(0)
const BC_PERIODIC=Int32(1)
const BC_ZERO_GRADIENT=Int32(11)
const FT=Float64
const NG=1
const Nprim=9
const nthreads=(2,2,2)
const LTS=false
const CASE_CONFIG=(physics=(ct=true,),)
const MOLL=Dict("tau_k_paper"=>2.0)
const MOLL_CARRIER_CLIP_RECORD=false
const CT_CARRIER_FACE_DIAG=false
const default_dsrfg_params=nothing
include(joinpath(@__DIR__,"parallel_boundary.jl"))
include(joinpath(ROOT,"src","solver","runtime","structured_boundary_runtime.jl"))
include(joinpath(ROOT,"src","time","explicit","rk_source_candidate.jl"))
const ACTIVE=Ref{Any}(nothing)
const LAST_CONTEXT=Ref{Any}(nothing)
record!(name)=(push!(ACTIVE[].events,name);nothing)
macro gpu_launch(args...); esc(args[end]); end
# Device completion is a local record service, not a GPU operation.
gpu_sync()=record!(:local_completion)
_structured_case_local!(operation,run,name::Symbol)=operation() # explicit serial failure-vote mock
moll_cell_view(b)=b
moll_configure_verification!(builder)=nothing # optional verification is disabled in this fixture
structured_rk_step_parameters(state)=(time=state[:active_time],dt=state[:current_dt])
structured_rk_source_time(parameters,stage)=parameters.time +
    (stage==1 ? zero(parameters.dt) : stage==2 ? parameters.dt : parameters.dt/2)
structured_rk_weight(::Type{T},stage) where {T}=(one(T),T(0.25),T(2)/T(3))[stage]
function _structured_face_boundary_data(types,parameters,bid)
    ntuple(f->Int32(get(types,(bid,f),BC_INTERBLOCK)),6),
        ntuple(f->get(parameters,(bid,f),()),6)
end
function moll_hydro!(b,physical)
    state=ACTIVE[]
    @test b.U===state.block.U && b.Q===state.block.Q
    @test physical==state.expected_physical
    state.hydro_calls[]+=1
    state.hydro[]=:moll
    state.hydro_epoch[]=state.donor_epoch[]
    record!(:moll_hydro)
    state.fail_hydro==state.hydro_calls[] && throw(state.first_error)
    nothing
end
function moll_faces!(b,physical)
    @test b.Bx_face===ACTIVE[].block.Bx_face
    @test physical==ACTIVE[].expected_physical
    record!(:moll_face)
    ACTIVE[].fail_face && throw(ACTIVE[].first_error)
    nothing
end
function fill_structured_ghost_cells!(Q,U,arguments...)
    @test Q===ACTIVE[].block.Q && U===ACTIVE[].block.U
    ACTIVE[].hydro[]=:native
    record!(:native_fluid)
end
_ct_is_physical_boundary_type(kind)=kind!=BC_INTERBLOCK && kind!=BC_PERIODIC
function _structured_face_ownership_masks(bid, b, Block_Nprocs, face_bc)
    coords = (Int(b.rx), Int(b.ry), Int(b.rz))
    dims = Tuple(Int.(Block_Nprocs[bid + 1]))
    physical_faces = ntuple(Val(6)) do face_id
        axis = fld(face_id + 1, 2)
        owns_side = isodd(face_id) ? coords[axis] == 0 : coords[axis] == dims[axis] - 1
        bc = Int32(get(face_bc, (bid, face_id), BC_INTERBLOCK))
        owns_side && _ct_is_physical_boundary_type(bc)
    end
    local_periodic_faces = ntuple(Val(6)) do face_id
        axis = fld(face_id + 1, 2)
        bc = Int32(get(face_bc, (bid, face_id), BC_INTERBLOCK))
        dims[axis] == 1 && bc == Int32(BC_PERIODIC)
    end
    comm_faces = ntuple(Val(6)) do face_id
        !physical_faces[face_id] && !local_periodic_faces[face_id]
    end
    return physical_faces, comm_faces, local_periodic_faces
end
ct_recover_cell_b_production!(arguments...) = record!(:ct_cell_b)
function ct_recover_physical_ghost_b!(b,arguments...;physical_faces)
    if :ct_direct in ACTIVE[].events
        @test ACTIVE[].hydro[]===:moll
        @test ACTIVE[].hydro_epoch[]==ACTIVE[].donor_epoch[]
    end
    @test physical_faces==ACTIVE[].expected_physical
    record!(:ct_recover)
end
finalize_structured_ct_wall_ghost_magnetic!(arguments...)=record!(:ct_wall)
ct_local_periodic_directions(arguments...)=(false,false,false)
ct_fill_periodic_cell_state!(arguments...)=record!(:ct_cell_periodic)
finalize_structured_ct_physical_ghost_energy!(arguments...;keywords...)=record!(:ct_energy)
ct_fill_zerograd_face_b!(arguments...)=record!(:face_zerograd)
ct_fill_periodic_face_b!(arguments...)=record!(:face_periodic)
ct_sync_rank_face_halos!(arguments...;keywords...)=record!(:face_rank)
ct_sync_interface_face_halos!(arguments...)=record!(:face_interface)
apply_reflecting_ct_face_b_boundaries!(;metadata)=record!(:face_reflecting)
_ct_needs_followup_rank_face_sync(run_state;include_face_b_after::Bool=false)=
    any(p->prod(p)>1,run_state.Block_Nprocs)
_reapply_local_periodic_face_b!(;metadata=nothing)=nothing
function moll_gravity_kernel!(b,candidate,dt)
    @test b.U===ACTIVE[].block.U && b.Q===ACTIVE[].block.Q
    @test candidate===ACTIVE[].source_candidate && candidate!==b.U
    @test dt===ACTIVE[].source_dt
    record!(:gravity)
    candidate[1]+=dt
    nothing
end
function moll_cooling_kernel!(b,dt,tau,auxiliary,clip)
    @test b.U===ACTIVE[].block.U && b.Q===ACTIVE[].block.Q
    @test auxiliary===ACTIVE[].block.rho_e_aux
    @test dt===ACTIVE[].post_dt && tau==MOLL["tau_k_paper"]/sqrt(5/3)
    @test clip===nothing
    record!(:cooling)
    auxiliary[1]-=dt
    nothing
end
Base.@kwdef mutable struct CallbackFixture
    blocks::Any
    Block_Nprocs::Any
    face_bc::Any
    bc_params::Any
    structured_rk_source_active::Any
    structured_rk_task_callbacks::Any
    structured_task_callbacks::Any
    structured_post_task_callbacks::Any
    ct_face_state_ready::Any
    sync_ct_face_b_halos!::Any=nothing
    case_extensions::Any=nothing
    structured_task_context::Any=nothing
    boundary_provider::Any=BUILTIN_STRUCTURED_BOUNDARY_PROVIDER
    structured_rk_source_buffers::Any
    sync_blocks!::Any
    block_comms::Any=:mock_communicators
    ct_sync_plan::Any=:mock_face_plan
    apply_insulating_ct_face_b_boundaries!::Any
    apply_external_ct_face_b_boundaries!::Any
    ct_background_split_enabled::Bool=false
    ct_background_ready::Any=Ref(false)
    structured_task_ct_active::Bool=true
    tt::Int=1
    activeTime::Float64=0.25
    current_dt::Float64=0.01
    world_rank::Int=0
    ct_carrier_face_diag::Any=Dict{Int,Any}()
    shared_Fx::Any=nothing
    shared_Fy::Any=nothing
    shared_Fz::Any=nothing
    shared_em_x::Any=nothing
    shared_em_y::Any=nothing
    shared_em_z::Any=nothing
end
# Complete actual registration: source/gravity/post branches remain compiled
# and exercised rather than stripping work to make the BC fixture pass.
source=isempty(ARGS) ? joinpath(@__DIR__,"extension.jl") : only(ARGS)
tree=Meta.parseall(read(source,String))
definition=only(filter(tree.args) do ex
    ex isa Expr && ex.head==:function && ex.args[1] isa Expr &&
        ex.args[1].head==:call && ex.args[1].args[1]==:configure_case_extensions!
end)
Core.eval(@__MODULE__,definition)
# Exact production RHS; the face closure captures its original lexical owner.
function actual_assignment(path,lhs)
    text=read(path,String)
    escaped=replace(lhs,"."=>"\\.","["=>"\\[","]"=>"\\]")
    matches=collect(eachmatch(Regex(escaped*"\\s*="),text))
    length(matches)==1 || error("expected one actual assignment for $lhs")
    parsed,_=Meta.parse(text,only(matches).offset;greedy=true,raise=true)
    parsed isa Expr && parsed.head==:(=) && parsed.args[1]==Meta.parse(lhs) ||
        error("actual assignment changed for $lhs")
    parsed.args[2]
end
const GHOST_SOURCE=joinpath(ROOT,"src","solver","runtime","structured_ghost_runtime.jl")
const CT_SOURCE=joinpath(ROOT,"src","solver","runtime","structured_ct_state.jl")
const ACTUAL_FLUID=Core.eval(@__MODULE__,actual_assignment(GHOST_SOURCE,
    "run_state.structured_task_callbacks[:u_physical_boundary]"))
const ACTUAL_CT_PHYSICAL=Core.eval(@__MODULE__,actual_assignment(GHOST_SOURCE,
    "run_state.structured_task_callbacks[:ct_physical_state]"))
const ACTUAL_FACE_FACTORY=Core.eval(@__MODULE__,Expr(:->,:run_state,
    actual_assignment(CT_SOURCE,"run_state.sync_ct_face_b_halos!")))
const CASE_EXTENSION_SOURCE=joinpath(ROOT,"src","solver","runtime","structured_case_extensions.jl")
case_extension_tree=Meta.parseall(read(CASE_EXTENSION_SOURCE,String))
Core.eval(@__MODULE__,only(filter(case_extension_tree.args) do expression
    expression isa Expr && expression.head==:const &&
        expression.args[1] isa Expr && expression.args[1].head==:(=) &&
        expression.args[1].args[1]==:_CASE_OBSERVATION_BLOCK_FIELDS
end))
for name in (:_case_block_borrows,:structured_case_observation_context,
        :structured_case_source_context,:_structured_case_entries,
        :_wrap_structured_case_slot!,:_freeze_structured_case_callbacks!)
    Core.eval(@__MODULE__,only(filter(case_extension_tree.args) do expression
        expression isa Expr && expression.head==:function &&
            expression.args[1] isa Expr && expression.args[1].head==:call &&
            expression.args[1].args[1]==name
    end))
end
# Only failure-domain/device services are mocked here. The actual source
# context, same-address block borrows and numerical slot wrapper run above.
# This does not validate collective agreement or actual device completion.
function _invoke_structured_case_extension!(entry,run,borrow;common=false,post_update=false)
    if entry.slot===:rk_source_after
        @test borrow isa SourceContext
        @test borrow.candidate===ACTIVE[].source_candidate
        @test borrow.conservative===ACTIVE[].block.U
        @test borrow.primitive===ACTIVE[].block.Q
        @test borrow.form===:increment && borrow.phase===:rk
        @test borrow.stage==2 && borrow.block==0 && borrow.weight==0.25
        @test borrow.time==0.25+ACTIVE[].source_dt
        @test !common && !post_update
    else
        @test borrow.blocks!==run.blocks
        @test borrow.blocks[0].U===ACTIVE[].block.U
        @test borrow.blocks[0].Q===ACTIVE[].block.Q
        @test borrow.scope===:post && borrow.time==0.5 && borrow.dt==ACTIVE[].post_dt
        @test common && post_update
    end
    entry.callback(borrow)
    post_update && run.sync_blocks!(borrow.time;step=borrow.step,rk_stage=0)
    return nothing
end
function fixture(;bootstrap=false,fail_hydro=0,fail_face=false,fail_source=false)
    shape=(4,4,4)
    block=(;id=0,rx=0,ry=0,rz=0,Nx=2,Ny=2,Nz=2,
        U=zeros(shape...,5),Q=zeros(shape...,9),rho_e_aux=ones(shape...),
        Bx_face=zeros(5,5,5),By_face=zeros(5,5,5),Bz_face=zeros(5,5,5),
        B0_cell=nothing,B0x_face=nothing,B0y_face=nothing,B0z_face=nothing,
        Ex_edge=zeros(2,3,3),Ey_edge=zeros(3,2,3),Ez_edge=zeros(3,3,2),
        x=zeros(shape...),y=zeros(shape...),z=zeros(shape...),Vol=ones(shape...),
        Areai=ones(shape...),Areaj=ones(shape...),Areak=ones(shape...),
        nxi=ones(shape...),nyi=zeros(shape...),nzi=zeros(shape...),
        nxj=zeros(shape...),nyj=ones(shape...),nzj=zeros(shape...),
        nxk=zeros(shape...),nyk=zeros(shape...),nzk=ones(shape...))
    state=(;block,events=Symbol[],source_candidate=zeros(size(block.U)),
        source_dt=0.02,post_dt=0.03,hydro=Ref(:initial),hydro_epoch=Ref(-1),
        donor_epoch=Ref(0),hydro_calls=Ref(0),expected_physical=ntuple(_->true,6),
        fail_hydro,fail_face,fail_source,first_error=ErrorException("Moll local first cause"))
    ACTIVE[]=state
    callbacks=Dict{Symbol,Function}(
        # Empty transport topology is declared explicitly. The complete graph
        # still owns every resource edge; no production catalog is weakened.
        :u_interblock_face_copy=>StructuredTaskNoop(
            "single local block fixture has no interblock face transport"),
        :filtered_u_interblock_face_copy=>StructuredTaskNoop(
            "single local block fixture has no filtered interblock face transport"),
        :u_rank_exchange=>StructuredTaskNoop(
            "single local rank CPU fixture has no rank ghost transport"),
        :filtered_u_rank_exchange=>StructuredTaskNoop(
            "single local rank CPU fixture has no filtered rank ghost transport"),
        # Provisional numerical derivation is a recorded service, not an
        # unexplained no-op or a claim that this fixture computes physical Q.
        :ct_provisional_state=>(ctx,rt,node)->
            (record!(:raw_provisional);StructuredTaskDone),
        :filtered_ct_provisional_state=>(ctx,rt,node)->
            (record!(:filtered_provisional);StructuredTaskDone),
        :u_physical_boundary=>ACTUAL_FLUID,:filtered_u_physical_boundary=>ACTUAL_FLUID,
        :u_interblock_full_copy=>(ctx,rt,node)->begin
            state.donor_epoch[]+=1;record!(:raw_full_copy);StructuredTaskDone
        end,
        :filtered_u_interblock_full_copy=>(ctx,rt,node)->begin
            state.donor_epoch[]+=1;record!(:filtered_full_copy);StructuredTaskDone
        end,
        :interface_filter=>(ctx,rt,node)->begin
            state.donor_epoch[]+=1;record!(:interface_filter);StructuredTaskDone
        end,
        :ct_direct_state=>(ctx,rt,node)->begin
            @test state.hydro[]===:moll
            state.donor_epoch[]+=1;record!(:ct_direct);StructuredTaskDone
        end,
        :ct_physical_state=>ACTUAL_CT_PHYSICAL,
        :ct_positivity=>(ctx,rt,node)->(record!(:ct_positivity);StructuredTaskDone))
    native_source=(ctx,rt,node)->begin
        record!(:original_source)
        state.fail_source && throw(state.first_error)
        StructuredTaskDone
    end
    native_post=(ctx,rt,node)->(record!(:original_post);StructuredTaskDone)
    rs=CallbackFixture(;blocks=Dict(0=>block),Block_Nprocs=[(1,1,1)],
        face_bc=Dict((0,f)=>BC_ZERO_GRADIENT for f in 1:6),
        bc_params=Dict{Tuple{Int,Int},Tuple}(),structured_rk_source_active=Dict(0=>false),
        structured_rk_task_callbacks=Dict{Symbol,Function}(:rk_source=>native_source),
        structured_task_callbacks=callbacks,
        structured_post_task_callbacks=Dict{Symbol,Function}(:post_filter_x=>native_post),
        ct_face_state_ready=Ref(!bootstrap),
        structured_rk_source_buffers=Dict(0=>state.source_candidate),
        sync_blocks! = (time;step,rk_stage)->begin
            @test (time,step,rk_stage)==(0.5,1,0)
            record!(:post_sync)
        end,
        apply_insulating_ct_face_b_boundaries! = (;metadata)->record!(:face_insulating),
        apply_external_ct_face_b_boundaries! = (;include_normal_face,metadata,background_splitting)->
            record!(:face_external))
    source_callbacks_before=copy(rs.structured_rk_task_callbacks)
    ghost_callbacks_before=copy(rs.structured_task_callbacks)
    post_callbacks_before=copy(rs.structured_post_task_callbacks)
    builder=Simflow.CaseExtensionBuilder()
    configure_case_extensions!(builder)
    @test isempty(state.events) # registration invokes no numerical service
    @test rs.structured_rk_task_callbacks==source_callbacks_before
    @test rs.structured_task_callbacks==ghost_callbacks_before
    @test rs.structured_post_task_callbacks==post_callbacks_before
    rs.case_extensions=Simflow.freeze_case_extensions!(builder)
    install_structured_boundary_provider!(rs,rs.case_extensions.boundary)
    for bid in keys(rs.blocks);rs.structured_rk_source_active[bid]=true;end
    _wrap_structured_case_slot!(rs,rs.structured_rk_task_callbacks,:rk_source,:rk_source_after,:rk)
    _wrap_structured_case_slot!(rs,rs.structured_post_task_callbacks,:post_filter_x,
        :post_update_before,:post;before=true,post_update=true)
    _freeze_structured_case_callbacks!(rs)
    rs.sync_ct_face_b_halos! = ACTUAL_FACE_FACTORY(rs)
    (;rs,state,builder)
end
function run_graph(f;filter_enabled=false)
    rs,state=f.rs,f.state
    ACTIVE[]=state
    graph=build_structured_ghost_ct_task_graph(ct_mode=true,point6=false,
        interface_filter=filter_enabled,callbacks=rs.structured_task_callbacks)
    context=StructuredTaskContext(graph)
    LAST_CONTEXT[]=context
    execution=StructuredTaskExecution(
        (;step=1,rk_stage=2,tt_val=0.25,current_dt=0.01),
        (;rs.blocks,rs.Block_Nprocs,rs.face_bc,rs.bc_params,multi_block_mode=false,
            rankx=0,ranky=0,rankz=0,world_rank=0),
        (;rs.ct_face_state_ready,external_field_caches=Dict(),
            ct_point6_physical_fluid_refresh_pending=Ref(false),
            ct_point6_initial_energy_closure_pending=Ref(false),
            ct_point6_rkl2_energy_closure_pending=Ref(false)),nothing,
        (;_structured_ghost_stage_nan_report! = (arguments...)->nothing),nothing,
        (;rs.boundary_provider,structured_task_ct_active=true,
            sync_ct_initial_q_ghosts! = ()->begin
                record!(:bootstrap_q);state.donor_epoch[]+=1;nothing
            end,
            couple_cebl! = (arguments...)->record!(:couple),
            fill_ct_energy_physical_halos! = ()->record!(:ct_energy_halo),
            sync_ct_energy_carriers! = ()->record!(:ct_energy_halo)))
    begin_structured_task_stage!(context,StructuredTaskEpoch(1,2);
        seed_resources=(STRUCTURED_TASK_U_ACTIVE,STRUCTURED_TASK_FACE_B_HALO))
    with_structured_task_execution!(context,execution) do
        run_structured_task_graph!(context.runtime)
    end
    context
end
function caught(operation)
    try
        operation();nothing
    catch error
        error
    end
end
function opaque_node(id,metadata)
    builder=StructuredTaskGraphBuilder()
    add_structured_task!(builder,id;metadata)
    return only(builder.nodes)
end
function call_case_callback(f,key,node;post=false)
    callbacks=post ? f.rs.structured_post_task_callbacks : f.rs.structured_rk_task_callbacks
    builder=StructuredTaskGraphBuilder()
    add_structured_task!(builder,node.id;metadata=node.metadata,start! = callbacks[key])
    context=StructuredTaskContext(build_structured_task_graph(builder))
    step=Dict{Symbol,Any}(:tt=>1,:active_time=>0.25,
        :current_dt=>(post ? f.state.post_dt : f.state.source_dt),:committed_time=>0.5)
    workspace=(;f.rs.structured_rk_source_buffers,
        structured_source_energy_increments=Dict{Int,Any}(),
        structured_source_internal_increments=Dict{Int,Any}())
    execution=StructuredTaskExecution(step,(;f.rs.blocks),workspace,
        nothing,nothing,nothing,nothing)
    LAST_CONTEXT[]=context
    return with_structured_task_execution!(context,execution) do
        callbacks[key](context,context.runtime,node)
    end
end
@testset "Moll provider survives ordinary/filtered/final CT graph" begin
    for filter_enabled in (false,true),bootstrap in (false,true)
        f=fixture(;bootstrap);provider=f.rs.boundary_provider
        @test provider.name===:agn_moll_spherical && provider.bootstrap_q_exchange
        @test provider.fluid_transactions===(:ghost,:ghost_filtered)
        @test f.rs.structured_rk_source_active[0]
        @test f.rs.structured_task_callbacks[:u_physical_boundary]===ACTUAL_FLUID
        @test f.rs.structured_task_callbacks[:ct_physical_state]===ACTUAL_CT_PHYSICAL
        context=run_graph(f;filter_enabled)
        @test structured_task_epoch_complete(context)
        @test context.execution===nothing && context.runtime.failure===nothing
        @test f.rs.boundary_provider===provider
        @test f.state.hydro[]===:moll && f.state.hydro_epoch[]==f.state.donor_epoch[]
        @test f.state.hydro_calls[]==(filter_enabled ? 3 : 2)
        selected=filter(event->event in (:bootstrap_q,:native_fluid,:moll_hydro,:ct_direct,
            :ct_recover,:ct_wall,:ct_cell_periodic,:ct_energy,:ct_energy_halo,:ct_positivity),
            f.state.events)
        pass=bootstrap ? [:bootstrap_q,:native_fluid,:moll_hydro,:bootstrap_q] :
            [:ct_recover,:ct_wall,:ct_cell_periodic,:native_fluid,:moll_hydro,:ct_energy,:ct_energy_halo]
        @test selected==vcat(pass,filter_enabled ? pass : Symbol[],
            [:ct_direct,:moll_hydro,:ct_recover,:ct_wall,:ct_cell_periodic,
             :ct_energy,:ct_energy_halo,:ct_positivity])
        @test count(==(:bootstrap_q),f.state.events)==(bootstrap ? 2*(filter_enabled ? 2 : 1) : 0)
    end
end
@testset "Moll magnetic extension follows entire native face chain" begin
    metadata=(;step=4,stage=3,time=0.5,dt=0.01,phase=:ct_face_halo)
    for fail_face in (false,true)
        f=fixture(;fail_face);empty!(f.state.events)
        error=caught(()->f.rs.sync_ct_face_b_halos!(;include_normal_face=false,metadata))
        @test error===(fail_face ? f.state.first_error : nothing)
        @test f.state.events==[:face_zerograd,:face_periodic,:face_rank,:face_interface,
            :face_reflecting,:face_insulating,:face_external,:moll_face]
    end
end
@testset "Moll first hook error stops downstream graph duties" begin
    for (ordinal,task_id) in ((1,:u_physical_boundary),
        (2,:filtered_u_physical_boundary),(3,:ct_physical_state))
        f=fixture(;bootstrap=true,fail_hydro=ordinal)
        @test caught(()->run_graph(f;filter_enabled=true))===f.state.first_error
        context=LAST_CONTEXT[]
        @test context.execution===nothing
        @test context.runtime.failure.error===f.state.first_error
        @test context.runtime.failure.task_id===task_id
        @test f.state.hydro_calls[]==ordinal && last(f.state.events)===:moll_hydro
        @test :ct_recover ∉ f.state.events && :ct_energy_halo ∉ f.state.events
        @test :ct_positivity ∉ f.state.events
        @test f.state.hydro_epoch[]>=0 # Local partial writes were not rolled back.
    end
end
@testset "actual source/gravity and post/cooling registered slots remain active" begin
    f=fixture();empty!(f.state.events)
    source_node=opaque_node(:opaque_source,
        StructuredTaskMetadata(:rk_source;stage=2,block=0,phase=:rk))
    @test call_case_callback(f,:rk_source,source_node)===StructuredTaskDone
    @test LAST_CONTEXT[].execution===nothing
    @test f.state.events==[:original_source,:gravity,:local_completion]
    @test f.state.source_candidate[1]==f.state.source_dt
    @test all(iszero,f.state.block.U) # provider has not published its candidate
    empty!(f.state.events)
    post_node=opaque_node(:opaque_post,
        StructuredTaskMetadata(:post_filter_x;phase=:post))
    @test call_case_callback(f,:post_filter_x,post_node;post=true)===StructuredTaskDone
    @test LAST_CONTEXT[].execution===nothing
    @test f.state.events==[:cooling,:local_completion,:post_sync,:original_post]
    @test f.state.block.rho_e_aux[1]==1-f.state.post_dt
    @test !hasproperty(f.rs,:_moll_carrier_clip) # cache belongs to case closure
end
@testset "case registration and callback bindings are closed before execution" begin
    f=fixture()
    @test length(f.rs.case_extensions.entries)==2
    @test Set(entry.slot for entry in f.rs.case_extensions.entries)==
        Set((:rk_source_after,:post_update_before))
    @test_throws ArgumentError configure_case_extensions!(f.builder)
    @test_throws ArgumentError Simflow.register_case_boundary!(f.rs.case_extensions,
        f.rs.boundary_provider)
    for callbacks in (f.rs.structured_task_callbacks,f.rs.structured_rk_task_callbacks,
            f.rs.structured_post_task_callbacks)
        @test callbacks isa Simflow.FrozenCaseCallbacks
        before=collect(callbacks)
        @test_throws ArgumentError callbacks[:private_case_write]=(ctx,rt,node)->StructuredTaskDone
        @test collect(callbacks)==before
    end
end
@testset "native source failure does not call case gravity" begin
    f=fixture(;fail_source=true)
    source_node=opaque_node(:unparseable_source_label,
        StructuredTaskMetadata(:rk_source;stage=2,block=0,phase=:rk))
    @test caught(()->call_case_callback(f,:rk_source,source_node))===f.state.first_error
    @test f.state.events==[:original_source]
    @test all(iszero,f.state.source_candidate) && all(iszero,f.state.block.U)
    @test LAST_CONTEXT[].execution===nothing
end
