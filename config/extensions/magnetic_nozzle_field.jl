# simflow-extension-loading: purelocal
# Physical field data for each isolated configured nozzle runtime.
const external_magnetic_field_model = test_case=="MagneticNozzleSheth" ?
    BesselMagneticNozzleField(magnetic_nozzle_B0,zero(FT),Lx,FT(0.5)) :
    FiniteSolenoidMagneticField(magnetic_nozzle_B0,magnetic_nozzle_coil_center,
        magnetic_nozzle_coil_radius,magnetic_nozzle_coil_length,magnetic_nozzle_coil_turns)

function validate_configured_case!()
    test_case=="MagneticNozzleSheth" || return nothing
    face_bc,bc_params=h5open(connectivity_file,"r") do file
        read(file["face_bc"]),read(file["bc_params"])
    end
    found=false
    for block in axes(face_bc,1),face in axes(face_bc,2)
        face_bc[block,face]==BC_MHD_FIXED_EXTERNAL_FIELD || continue
        found=true
        boundary_density=FT(bc_params[block,face,BCP_MN_RHO0])
        isapprox(boundary_density,magnetic_nozzle_initial_density;rtol=FT(64)*eps(FT),atol=zero(FT)) ||
            throw(ArgumentError("Sheth mesh boundary density disagrees with the selected initial density at block=$(block-1) face=$face"))
    end
    found || throw(ArgumentError("Sheth mesh has no fixed external-field boundary"))
    return nothing
end

# Startup communication contracts; declarations do not qualify collective failures.
if !isdefined(@__MODULE__, :Simflow)
    import Simflow
end
Simflow.declare_case_hook!(@__MODULE__, :validate_configured_case!, :purelocal)
