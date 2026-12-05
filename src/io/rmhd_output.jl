# Accepted RMHD fields, with independent c1 D/S/tau and CT dataset names.
# The configured case/lifecycle owns scheduling; each HDF5 handle is scoped.
const _RMHD_OUTPUT_ROOT = Ref{String}("")

function _rmhd_output_directory(config,suffix::Union{Nothing,AbstractString}=nothing)
    root = isempty(_RMHD_OUTPUT_ROOT[]) ? abspath(config.output_directory) :
        abspath(joinpath(_RMHD_OUTPUT_ROOT[],config.output_directory))
    return suffix===nothing ? root : joinpath(root,suffix)
end

function write_rmhd_fields!(case_state;run=case_state.run_state,
    directory=abspath(joinpath(case_state.project_root,case_state.config.output_directory)),
    lower=case_state.config.mesh.lower)
    _RMHD_OUTPUT_ROOT[] = case_state.project_root
    config=case_state.config
    return write_rmhd_fields_for_config!(config;run,directory,lower)
end

function write_rmhd_fields_for_config!(config;run,
    directory,lower=config.mesh.lower)
    config.write_output || return nothing
    method=Simflow.rmhd_algorithm_plan(config)
    method.supports_field_output || throw(ArgumentError("RMHD method does not select field output"))
    run===nothing && throw(ArgumentError("RMHD output needs accepted state"))
    _rmhd_validate_initial_state(run.state,run.model,run.geometry,FT(32)*eps(FT))
    mkpath(directory)
    name="rmhd-$(run.steps)";path=joinpath(directory,name*".h5");descriptor=joinpath(directory,name*".xdmf")
    ranges=ntuple(a->(NG+1):(NG+run.geometry.dimensions[a]),3)
    U=copy(run.state.U[ranges...,:]);q=copy(run.state.primitive[ranges...,:])
    coordinates=ntuple(a->[FT(lower[a])+FT(i)*run.spacing[a] for i in 0:run.geometry.dimensions[a]],3)
    h5open(path,"w") do file
        file["accepted_time"]=run.time;file["accepted_steps"]=Int64(run.steps)
        file["equations"]="ideal_RMHD_c1_Minkowski";file["method"]=String(method.name)
        file["cell_representation"]="D_S_tau_volume_average";file["magnetic_representation"]="area_integrated_CT_Phi"
        file["initial_projection"]=Simflow.rmhd_algorithm_plan_document(config)["initial_projection"]
        file["primitive_representation"]="strict representative recovered from U and CT; not a primitive volume mean"
        file["gamma"]=run.model.eos.gamma;file["light_speed"]=one(FT)
        file["U"]=U;file["primitive"]=q
        for a in 1:3
            file["coordinate_$(a)"]=coordinates[a]
            fr=ntuple(d->(NG+1):(NG+run.geometry.dimensions[d]+Int(d==a)),3)
            file["Phi_$(a)"]=copy(run.state.faces[a][fr...])
        end
        for (c,label) in enumerate(("D","Sx","Sy","Sz","tau"));file[label]=copy(U[:,:,:,c]);end
        for (c,label) in enumerate(("rho","vx","vy","vz","pressure","Bx","By","Bz"));file[label]=copy(q[:,:,:,c]);end
    end
    dims=run.geometry.dimensions;precision=sizeof(FT);cell_dims=join(reverse(dims)," ");vertex_dims=join(reverse(dims .+ 1)," ")
    open(descriptor,"w") do io
        println(io,"<?xml version=\"1.0\" ?>\n<Xdmf Version=\"3.0\"><Domain><Grid Name=\"RMHD\" GridType=\"Uniform\">")
        println(io,"<Time Value=\"$(run.time)\"/><Topology TopologyType=\"3DRectMesh\" Dimensions=\"$vertex_dims\"/>")
        println(io,"<Geometry GeometryType=\"VXVYVZ\">")
        for a in 1:3
            println(io,"<DataItem Dimensions=\"$(dims[a]+1)\" NumberType=\"Float\" Precision=\"$precision\" Format=\"HDF\">$name.h5:/coordinate_$a</DataItem>")
        end
        println(io,"</Geometry>")
        for label in ("D","Sx","Sy","Sz","tau","rho","vx","vy","vz","pressure","Bx","By","Bz")
            println(io,"<Attribute Name=\"$label\" AttributeType=\"Scalar\" Center=\"Cell\"><DataItem Dimensions=\"$cell_dims\" NumberType=\"Float\" Precision=\"$precision\" Format=\"HDF\">$name.h5:/$label</DataItem></Attribute>")
        end
        println(io,"</Grid></Domain></Xdmf>")
    end
    return (;path,descriptor,accepted_time=run.time,accepted_steps=run.steps)
end
