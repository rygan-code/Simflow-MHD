# Pure classical selection rules shared by configured and raw include entrypoints.
# No array, mesh, device, MPI, environment mutation or runtime capability probe.
module ClassicAlgorithmValidation

# Keep the original raw loader spellings and precedence. In particular the
# dual-energy boolean does not strip whitespace; the carrier ENV label does.
dual_internal_energy_default(environment)=lowercase(get(environment,"OPENCFD_CT_DUAL_INTERNAL_ENERGY","false")) in
    ("1","true","yes","on")
const _VALID_DUAL_ENERGY_CARRIERS = (
    "internal_energy", "entropy", "entropy_density", "q",
    "true", "on", "1", "false", "off", "0",
)
function validate_dual_energy_carrier(value; fail=msg -> throw(ArgumentError(msg)))
    normalized = lowercase(strip(string(value)))
    normalized in _VALID_DUAL_ENERGY_CARRIERS || fail(
        "OPENCFD_CT_DUAL_ENERGY_CARRIER=$(repr(value)) is invalid; expected one of " *
        join(_VALID_DUAL_ENERGY_CARRIERS, ", "))
    return normalized
end
dual_energy_carrier_default(environment) =
    validate_dual_energy_carrier(get(environment, "OPENCFD_CT_DUAL_ENERGY_CARRIER", "internal_energy"))
carrier_is_entropy(value)=lowercase(strip(string(value))) in ("entropy","entropy_density","q","true","on","1")
interface_filter_default()=true

function validate_entropy_carrier_combination(active,entropy;
        filtering=false,interface_filter=false,resistive=false,fail=error)
    active && entropy || return nothing
    filtering && fail("entropy dual-energy carrier is incompatible with the nonlinear " *
        "filter; set ct_dual_energy_carrier=\"internal_energy\" or disable filtering")
    interface_filter && fail("entropy dual-energy carrier is incompatible with the interface " *
        "filter; set ct_dual_energy_carrier=\"internal_energy\" or disable " *
        "interface_filter_enabled")
    resistive && fail("entropy dual-energy carrier does not implement resistive carrier " *
        "heating; set ct_dual_energy_carrier=\"internal_energy\"")
    return nothing
end

ct_characteristic_default(emf)=emf==7 ? Int32(7) : Int32(2)
ct_cell_b_default(characteristic)=characteristic==7 ? Int32(6) : Int32(2)
ct_primitive_default(characteristic)=characteristic==7 ? Int32(6) : Int32(2)
face_average_default(equations,ct,characteristic)=
    equations==:MHD && ct && characteristic!=7 ? Int32(2) : Int32(6)
face_geometry_default(equations,ct,characteristic)=
    equations==:MHD && ct && characteristic==7 ? Int32(6) : Int32(2)
face_bn_default(equations,ct,geometry)=
    equations==:MHD && ct && geometry==6 ? Int32(7) : Int32(2)
troubled_mask_default(equations,ct,characteristic)=equations==:MHD && ct && characteristic==7

function ct_choices(equations,ct,parameters)
    emf=get(parameters,:ct_emf_scheme,Int32(2))
    characteristic=get(parameters,:ct_characteristic_reconstruction,ct_characteristic_default(emf))
    geometry=get(parameters,:ct_face_geometry,face_geometry_default(equations,ct,characteristic))
    return (;emf,characteristic,geometry,
        face_average=get(parameters,:structured_face_quadrature,face_average_default(equations,ct,characteristic)),
        face_bn=get(parameters,:ct_face_bn_recovery,face_bn_default(equations,ct,geometry)))
end

function validate_reconstruction_branch(equations,ct,reconstruction;fail=error)
    reconstruction in (:conservative,:primitive,:eigen) || fail(
        "Unknown reconstruction=$reconstruction; expected :conservative, :primitive, or :eigen")
    reconstruction==:primitive && !(equations==:MHD && ct) &&
        fail("reconstruction=:primitive requires the CT-MHD branch")
    return nothing
end
function validate_face_average(equations,ct,characteristic,quadrature;fail=error)
    equations==:MHD && ct && quadrature==6 && characteristic!=7 && fail(
        "CT STRUCTURED_FACE_POINT6 requires WENO7 characteristic reconstruction; CT-SG07 must use STRUCTURED_FACE_MIDPOINT")
    return nothing
end
function validate_face_geometry(equations,ct,characteristic,geometry;fail=error)
    equations==:MHD && ct && geometry==6 && characteristic!=7 &&
        fail("CT_FACE_GEOMETRY_POINT6 requires WENO7 characteristic reconstruction")
    return nothing
end
function validate_face_bn(equations,ct,geometry,bn;fail=error)
    equations==:MHD && ct && bn!=2 && geometry!=6 &&
        fail("high-order CT face-B recovery requires CT_FACE_GEOMETRY_POINT6")
    return nothing
end
function validate_fofc(equations,ct,enabled;fail=error)
    enabled && !(equations==:MHD && ct) && fail("ct_first_order_flux_correction requires the CT-MHD branch")
    return nothing
end
function validate_mask_dependency(name,enabled,mask;fail=error)
    enabled && !mask && fail("$name requires ct_troubled_mask_enabled")
    return nothing
end

function validate_requested_time(ct,implicit,dual_time,lts)
    dual_time && !implicit && throw(ArgumentError("dual_time requires implicit"))
    ct && implicit && throw(ArgumentError("CT does not support implicit advancement"))
    ct && lts && throw(ArgumentError("CT does not support local time stepping"))
    return nothing
end
function validate_requested_integrator(equations,ct,resistive,implicit,dual_time,solver,integrator,ledger)
    implicit && !dual_time && solver==:gmres && throw(ArgumentError(
        "implicit_solver=gmres requires dual_time=true; ordinary implicit advancement uses LU-SGS"))
    integrator!==nothing && integrator!=:explicit && !(ct && resistive) &&
        throw(ArgumentError("non-explicit CT resistive integrators require resistive CT-MHD"))
    equations==:MHD && ct && resistive && ledger && integrator!=:rkl2_strang &&
        throw(ArgumentError("ct_resistive_internal_energy_ledger=true requires ct_resistive_integrator=rkl2_strang for active resistive CT-MHD"))
    return nothing
end

function validate_structured_run(
    equations::Symbol, split_method_id::Integer;
    implicit::Bool=false, dual_time::Bool=false,
    ghost_width::Union{Nothing,Integer}=nothing,
    wide_reconstruction::Bool=true,
    post_filtering::Bool=false,
    ct_viscous::Bool=false,
)
    if ghost_width !== nothing && wide_reconstruction && ghost_width < 4
        throw(ArgumentError(
            "seven-point structured reconstruction requires NG>=4, got NG=$ghost_width; " *
            "the left/right face stencils read offsets -3 through +4",
        ))
    end
    if ghost_width !== nothing && post_filtering && ghost_width < 4
        throw(ArgumentError(
            "structured post-filtering requires NG>=4, got NG=$ghost_width",
        ))
    end
    if ghost_width !== nothing && ct_viscous && ghost_width < 4
        throw(ArgumentError(
            "viscous CT requires NG>=4 so the tangential diffusive-flux " *
            "halo can use the existing centered derivative stencil, got NG=$ghost_width",
        ))
    end
    dual_time && !implicit && throw(ArgumentError(
        "dual_time=true requires implicit=true",
    ))
    valid_ids = equations == :MHD ? (1, 4, 5, 6) :
        equations == :compressible ? (1, 2, 3, 4, 5) : ()
    isempty(valid_ids) && throw(ArgumentError(
        "equations must be :compressible or :MHD, got $equations",
    ))
    Int(split_method_id) in valid_ids || throw(ArgumentError(
        "unsupported structured Riemann/split method id $split_method_id " *
        "for $equations; supported ids are $(join(valid_ids, ", "))",
    ))
    return nothing
end

const REQUIRED_SELECTION_FIELDS=(:equation_type,:ct_mode,:resistive,:NG,
    :structured_face_quadrature,:ct_emf_scheme,:reconstruction,
    :ct_characteristic_reconstruction,:LTS,:implicit,:dual_time,:dual_time_tol,
    :splitMethodID,:ct_resistive_integrator)

function validate_runtime_combinations(selection;fail=error)
    missing=setdiff(REQUIRED_SELECTION_FIELDS,Tuple(keys(selection)))
    isempty(missing) || throw(ArgumentError("classic algorithm selection missing required fields: $(join(missing, ", "))"))
    unknown=setdiff(Tuple(keys(selection)),REQUIRED_SELECTION_FIELDS)
    isempty(unknown) || throw(ArgumentError("unknown classic algorithm selection fields: $(join(unknown, ", "))"))
    selection=NamedTuple{REQUIRED_SELECTION_FIELDS}(Tuple(selection[name] for name in REQUIRED_SELECTION_FIELDS))
    for name in REQUIRED_SELECTION_FIELDS
        selection[name]===nothing && !(name===:dual_time_tol && !selection.dual_time) &&
            throw(ArgumentError("classic algorithm selection missing active value: $name"))
    end
    for (name,allowed) in ((:reconstruction,(:conservative,:primitive,:eigen)),
        (:ct_characteristic_reconstruction,(2,7)),(:ct_emf_scheme,(2,7)),
        (:structured_face_quadrature,(2,6)),
        (:ct_resistive_integrator,(:explicit,:rkl2_strang)))
        selection[name] in allowed || throw(ArgumentError("unsupported classic $name=$(selection[name])"))
    end
    (;equation_type,ct_mode,resistive,NG,structured_face_quadrature,ct_emf_scheme,
      reconstruction,ct_characteristic_reconstruction,LTS,implicit,dual_time,
      dual_time_tol,splitMethodID,ct_resistive_integrator)=selection
    STRUCTURED_FACE_POINT6=Int32(6); CT_EMF_WENO7_SG07=Int32(7)
    CT_CHARACTERISTIC_PLM=Int32(2); CT_CHARACTERISTIC_WENO7=Int32(7)
    RECONSTRUCTION_EIGEN=:eigen; RECONSTRUCTION_PRIMITIVE=:primitive
    CT_RESISTIVE_RKL2_STRANG=:rkl2_strang
    if equation_type == :MHD && ct_mode && resistive && NG < 4
        fail(
            "Resistive CT requires NG>=4 so the tangential diffusive-flux " *
            "halo can use the existing centered derivative stencil",
        )
    end
    if structured_face_quadrature == STRUCTURED_FACE_POINT6 && NG < 4
        fail("POINT6 face quadrature requires NG>=4, got NG=$NG")
    end
    if equation_type == :MHD && ct_mode &&
       ct_emf_scheme == CT_EMF_WENO7_SG07 && NG < 6
        fail(
            "WENO7 CT (ct_emf_scheme=7) requires NG>=6 so every consumed " *
            "face cache row uses the centered stencil, got NG=$NG",
        )
    end
    if equation_type == :MHD && ct_mode &&
       structured_face_quadrature == STRUCTURED_FACE_POINT6 &&
       ct_emf_scheme != CT_EMF_WENO7_SG07
        fail(
            "CT POINT6 face quadrature requires CT_EMF_WENO7_SG07 so edge " *
            "EMF construction does not consume the face-average flux buffer",
        )
    end
    if equation_type == :MHD && ct_mode &&
       reconstruction == RECONSTRUCTION_EIGEN && NG < 2
        fail("CT-MHD characteristic reconstruction requires NG>=2, got NG=$NG")
    end
    if equation_type == :MHD && ct_mode &&
       reconstruction == RECONSTRUCTION_EIGEN &&
       ct_characteristic_reconstruction == CT_CHARACTERISTIC_WENO7 && NG < 4
        fail("CT-MHD characteristic WENO7 requires NG>=4, got NG=$NG")
    end
    if equation_type == :MHD && ct_mode &&
       reconstruction == RECONSTRUCTION_PRIMITIVE && splitMethodID != Int32(4)
        fail(
            "reconstruction=:primitive requires riemann=hlld",
        )
    end
    if equation_type == :MHD && ct_mode &&
       reconstruction == RECONSTRUCTION_EIGEN &&
       splitMethodID != Int32(4)
        fail(
            "CT-MHD characteristic reconstruction requires " *
            "riemann=hlld",
        )
    end
    if equation_type == :MHD && ct_mode && LTS
        fail(
            "CT-MHD does not support LTS: cell U uses per-cell dt while the " *
            "discrete-Stokes face-B update uses one stage dt",
        )
    end
    if equation_type == :MHD && ct_mode && implicit
        fail(
            "CT-MHD does not support implicit advancement: the implicit " *
            "residual does not advance face-centered magnetic flux",
        )
    end
    if dual_time && !(isfinite(dual_time_tol) && zero(dual_time_tol) < dual_time_tol < one(dual_time_tol))
        fail("dual_time_tol must be a relative nonlinear residual tolerance between zero and one")
    end
    if ct_resistive_integrator == CT_RESISTIVE_RKL2_STRANG &&
       !(equation_type == :MHD && ct_mode && resistive)
        fail(
            "ct_resistive_integrator=:rkl2_strang requires resistive CT-MHD",
        )
    end
    return nothing
end
end
