function write_rmhd_device_partition_checkpoint!(checkpoint,state,geometry,model,spacing,workspace,exchange,domain;
    control,lower,cfl,identity,apply_hi::NTuple{3,Bool}=(false,false,false))
    _rmhd_device_phase(domain,_rmhd_dev_op(:checkpoint_stage),control.accepted_steps,0) do
        _rmhd_device_copy_state!(state,rmhd_device_kernel_parameters(workspace).state)
    end
    return write_rmhd_partition_checkpoint!(checkpoint,state,geometry,model,spacing,exchange,domain;
        control,lower,cfl,identity,apply_hi)
end
const write_rmhd_cuda_partition_checkpoint! = write_rmhd_device_partition_checkpoint!
const write_rmhd_rocm_partition_checkpoint! = write_rmhd_device_partition_checkpoint!

function restore_rmhd_device_partition_checkpoint!(checkpoint,state,geometry,model,spacing,workspace,recovery,
    exchange,domain,marker;lower,cfl,identity,boundary=nothing)
    function exchange_candidate!(candidate,step)
        args=_rmhd_device_phase(domain,_rmhd_dev_op(:restore_upload),step,0) do
            target=rmhd_device_kernel_parameters(workspace).candidate
            copyto!(target.U,candidate.U)
            foreach(copyto!,target.faces,candidate.faces)
            target
        end
        return exchange_rmhd_device_lane!(exchange,1,(args.U,args.faces...),domain;step,stage=0)
    end
    function validate_candidate!(candidate,step,accepted_time=0.0)
        args=rmhd_device_kernel_parameters(workspace)
        if boundary!==nothing
            _rmhd_device_sync_boundary!(args.candidate,args.geometry,model,recovery.marks,
                Int.(args.layout.cells),boundary,:faces;check_periodic=false,has_halo_exchange=true)
        end
        recovery_bounds=boundary===nothing ? nothing :
            _rmhd_boundary_recovery_bounds(Int.(args.layout.cells),Int(args.layout.ghost),boundary;include_ghosts=true)
        iterations=recover_rmhd_device_candidate!(workspace,recovery,model;step,stage=0,include_ghosts=true,recovery_bounds)
        if boundary!==nothing
            _rmhd_device_sync_boundary!(args.candidate,args.geometry,model,recovery.marks,
                Int.(args.layout.cells),boundary,:primitive;check_periodic=false,has_halo_exchange=true)
        end
        _rmhd_device_copy_state!(candidate,args.candidate)
        _rmhd_partition_check_divergence!(candidate,geometry)
        _rmhd_validate_initial_state(candidate,model,geometry,32eps(eltype(candidate.U)))
        return iterations
    end
    function publish!(destination,candidate)
        _rmhd_copy_stage!(destination,candidate)
        workspace.state,workspace.candidate=workspace.candidate,workspace.state
        return nothing
    end
    return _restore_rmhd_partition_checkpoint!(checkpoint,state,geometry,model,spacing,exchange,domain,marker,
        exchange_candidate!,validate_candidate!,publish!;lower,cfl,identity,boundary)
end
const restore_rmhd_cuda_partition_checkpoint! = restore_rmhd_device_partition_checkpoint!
const restore_rmhd_rocm_partition_checkpoint! = restore_rmhd_device_partition_checkpoint!
