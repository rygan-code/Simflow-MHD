# A plan records existing resolved choices; it grants no scientific/backend qualification.
# Nested selections and requirements contain immutable scalar metadata only.
struct AlgorithmPlan{S<:NamedTuple,D<:Tuple}
    name::Symbol
    signature::String
    selections::S
    dependencies::D
end

function _classic_riemann_id(mesh,equations,riemann)
    mapping=mesh===:unstructured ? (:rusanov=>0,:hllc=>1) :
        equations===:MHD ? (:rusanov=>1,:hlld=>4,:kep=>5,:hlle=>6) :
        (:hllc=>1,:sw=>2,:vl=>3,:roe=>4,:kep=>5)
    for (name,id) in mapping
        riemann===name && return Int32(id)
    end
    throw(ArgumentError("unsupported $mesh/$equations Riemann solver $riemann"))
end

function _algorithm_dependencies(selection)
    nodes=Pair{Symbol,Tuple}[
        :reconstruction=>(:cell_state,:primitive_recovery,:halo),
        :riemann=>(:reconstruction,:face_geometry),
        :transport=>(:riemann,:face_average),
        :time_integrator=>(:transport,:source),
    ]
    selection.ct.enabled && append!(nodes,[
        :ct_emf=>(:riemann,:face_magnetic_field,:edge_geometry),
        :ct_update=>(:ct_emf,:face_magnetic_field),
        :magnetic_recovery=>(:ct_update,:cell_geometry),
    ])
    selection.resistive.enabled && push!(nodes,
        :resistive_update=>(:magnetic_field,:resistive_emf,:energy_reconcile))
    selection.viscous && push!(nodes,:viscous_flux=>(:primitive_halo,:gradients))
    selection.filtering && push!(nodes,:post_filter=>(:accepted_fields,:filter_halo))
    selection.time.implicit && push!(nodes,
        :implicit_update=>(:residual,:linear_correction,:history,:halo))
    selection.energy.split_closure && push!(nodes,
        :split_energy_closure=>(:applied_total_flux,:applied_em_flux,:producer_decomposition))
    selection.ct.internal_energy_ledger && push!(nodes,
        :internal_energy_ledger=>(:resistive_update,:applied_resistive_flux,:internal_energy))
    if selection.energy.dual_thermal
        # Input responsibilities, not an executable schedule or completion proof.
        inputs=selection.energy.thermal_carrier===:entropy ?
            (:entropy_density,:density,:applied_mass_flux,:primitive_recovery) :
            (:internal_energy_density,:face_velocity,:pressure_work,:primitive_recovery)
        push!(nodes,:thermal_carrier=>inputs)
    end
    return Tuple(nodes)
end

function _make_algorithm_plan(selection)
    name=Symbol(join((selection.mesh,selection.equations,
        selection.ct.enabled ? :ct : selection.equations===:MHD ? :glm : :hydro,
        selection.time.method,selection.riemann),"__"))
    # Versioned metadata fingerprint, not an integrity/authentication proof.
    fingerprint=UInt64(0xcbf29ce484222325)
    for byte in codeunits(repr(selection))
        fingerprint=(fingerprint ⊻ UInt64(byte))*UInt64(0x100000001b3)
    end
    signature=string(fingerprint;base=16,pad=16)
    return AlgorithmPlan(Symbol(name,"__",signature),signature,selection,_algorithm_dependencies(selection))
end

"""Describe a configured classical unstructured profile; no runtime import or allocation."""
function algorithm_plan(config::CaseConfig)
    validate_case_config(config)
    config.backend.mesh_type===:unstructured || throw(ArgumentError(
        "structured plans require resolved runtime selections; use algorithm_plan(config,runtime)"))
    config.physics.equations in (:compressible,:MHD) || throw(ArgumentError("classical profile required"))
    ct=(enabled=config.physics.ct,characteristic=nothing,emf=nothing,cell_b=nothing,
        primitive=nothing,face_geometry=nothing,face_bn=nothing,face_average=nothing,
        internal_energy_ledger=false,fofc=false)
    selection=(mesh=:unstructured,equations=config.physics.equations,
        riemann=config.numerics.riemann,
        riemann_id=_classic_riemann_id(:unstructured,config.physics.equations,config.numerics.riemann),
        configured_order=config.numerics.order,
        carrier=config.numerics.order==1 ? :first_order : :plm,
        ct=ct,viscous=config.physics.viscous,viscous_order=2,
        energy=(split_closure=false,isothermal=false,positivity=:strict,
            dual_thermal=false,thermal_carrier=:inactive),
        source=(flow_forcing=false,wall_perturbation=false,cebl_forcing=false),
        resistive=(enabled=config.physics.resistive,integrator=:explicit),
        time=(method=:ssprk3,implicit=false,dual_time=false,implicit_start_step=0,linear_solver=:inactive),
        filtering=false,gpu_aware=config.parallel.gpu_aware)
    return _make_algorithm_plan(selection)
end

"""Record choices after the original structured loaders have resolved defaults/ENV."""
function algorithm_plan(config::CaseConfig,runtime::Module)
    config.backend.mesh_type===:structured && config.physics.equations in (:compressible,:MHD) ||
        throw(ArgumentError("resolved classical structured profile required"))
    value(name)=_runtime_binding(runtime,name)
    optional(name,default)=_runtime_get(runtime,name,default)
    ct_mode=value(:ct_mode)
    implicit=value(:implicit); dual=value(:dual_time)
    dual_thermal=ct_mode && value(:equation_type)===:MHD && value(:CT_DUAL_INTERNAL_ENERGY)
    thermal_carrier=dual_thermal ? (value(:CT_DUAL_ENERGY_CARRIER_ENTROPY) ? :entropy : :internal_energy) : :inactive
    ct=(enabled=ct_mode,characteristic=value(:ct_characteristic_reconstruction),
        emf=value(:ct_emf_scheme),cell_b=value(:ct_cell_b_recovery),
        primitive=value(:ct_primitive_recovery),face_geometry=value(:ct_face_geometry),
        face_bn=value(:ct_face_bn_recovery),face_average=value(:structured_face_quadrature),
        internal_energy_ledger=value(:CT_RESISTIVE_INTERNAL_ENERGY_LEDGER),
        fofc=value(:ct_first_order_flux_correction))
    selection=(mesh=:structured,equations=value(:equation_type),riemann=config.numerics.riemann,
        riemann_id=Int32(value(:splitMethodID)),configured_order=config.numerics.order,
        # Structured carrier stencil/blend is independent of numerics.order and CT choices.
        carrier=(reconstruction=value(:reconstruction),linear_blend=value(:Linear_ϕ),weno_z=value(:weno_z)),
        ct=ct,viscous=value(:viscous),viscous_order=value(:viscous_order),
        energy=(split_closure=optional(:CT_SPLIT_ENERGY_CLOSURE,false),
            isothermal=value(:isothermal_mhd),positivity=:strict,
            dual_thermal=dual_thermal,thermal_carrier=thermal_carrier),
        source=(flow_forcing=value(:flow_forcing),wall_perturbation=value(:wall_perturbation),
            cebl_forcing=optional(:cebl_forcing,false)),
        resistive=(enabled=value(:resistive),integrator=value(:ct_resistive_integrator)),
        time=(method=implicit ? (dual ? :dual_time_bdf : :ordinary_implicit) : :explicit_rk3,
            implicit=implicit,dual_time=dual,implicit_start_step=optional(:implicit_start_step,0),
            linear_solver=implicit ? Symbol(value(:implicit_solver)) : :inactive),
        filtering=value(:filtering),gpu_aware=value(:gpu_aware_mpi))
    selection.riemann_id==_classic_riemann_id(:structured,selection.equations,selection.riemann) ||
        throw(ArgumentError("resolved Riemann id differs from configured algorithm"))
    return _make_algorithm_plan(selection)
end

"""Keep the original explicit-prefix/implicit activation rule for configured runs."""
algorithm_uses_implicit(plan::AlgorithmPlan,step::Integer) =
    plan.selections.time.implicit && step>plan.selections.time.implicit_start_step

function algorithm_plan_document(plan::AlgorithmPlan)
    scalar(value::Symbol)=String(value)
    scalar(value::Nothing)="not_applicable"
    scalar(value::NamedTuple)=Dict(String(k)=>scalar(v) for (k,v) in pairs(value))
    scalar(value)=value
    return Dict("schema_version"=>1,"signature_version"=>2,"name"=>String(plan.name),
        "signature"=>plan.signature,"qualification"=>"resolved_selection_only",
        "selections"=>scalar(plan.selections),
        "required_dependencies"=>Dict(String(k)=>String.(collect(v)) for (k,v) in plan.dependencies))
end

function configured_algorithm_plan(state)
    adopted=state.adopted
    adopted!==nothing && hasproperty(adopted,:algorithm) || throw(ArgumentError(
        "algorithm plan is available only after classical configured preparation"))
    return adopted.algorithm
end
