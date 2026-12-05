# Optional, observational verification for fresh Moll runs. Face fluxes are
# read immediately before their actual divergence update, after FOFC/scaling.
# They already include face area. This records the applied Riemann EM part
# of U5, not an independently reconstructed CT-Hodge Poynting flux.
function moll_verification_geometry(ctx)
    cache=Dict{Int,Any}()
    for (bid,b) in ctx.blocks
        physical=moll_physical_faces(b,ctx)
        expected=nothing; cap=nothing
        if physical[1]
            x=Array(@view b.x[1:NG+1,NG+1:NG+b.Ny+1,NG+1:NG+b.Nz+1])
            y=Array(@view b.y[1:NG+1,NG+1:NG+b.Ny+1,NG+1:NG+b.Nz+1])
            z=Array(@view b.z[1:NG+1,NG+1:NG+b.Ny+1,NG+1:NG+b.Nz+1])
            expected=zeros(FT,NG,b.Ny,b.Nz,5)
            cap=falses(b.Ny,b.Nz)
            for k in 1:b.Nz,j in 1:b.Ny,i in 1:NG
                xc,yc,zc=structured_cell_center_coordinates(x,y,z,i,j,k)
                rho,p=atmosphere(xc,yc,zc)
                om=MOLL_ROTATING ? OMEGA*moll_inner_rotation_weight(hypot(xc,zc)) : zero(FT)
                expected[i,j,k,:].=(rho,om*zc,zero(FT),-om*xc,p)
            end
            for k in 1:b.Nz,j in 1:b.Ny
                xc=(x[NG+1,j,k]+x[NG+1,j+1,k]+x[NG+1,j,k+1]+x[NG+1,j+1,k+1])/4
                zc=(z[NG+1,j,k]+z[NG+1,j+1,k]+z[NG+1,j,k+1]+z[NG+1,j+1,k+1])/4
                cap[j,k]=hypot(xc,zc)<=0.5
            end
        end
        volume=1 ./ Array(@view b.Vol[NG+1:NG+b.Nx,NG+1:NG+b.Ny,NG+1:NG+b.Nz])
        cache[bid]=(physical=physical,expected=expected,cap=cap,volume=volume)
    end
    cache
end

function moll_verification_mass(ctx,cache)
    local_mass=0.0
    for (bid,b) in ctx.blocks
        rho=Array(@view b.Q[NG+1:NG+b.Nx,NG+1:NG+b.Ny,NG+1:NG+b.Nz,1])
        local_mass+=sum(rho .* cache[bid].volume)
    end
    MPI.Allreduce(local_mass,MPI.SUM,MPI.COMM_WORLD)
end

function moll_check_final_ghosts!(ctx,cache,path,counter)
    err=zeros(Float64,3)
    for (bid,b) in ctx.blocks
        target=cache[bid].expected
        target===nothing && continue
        actual=Array(@view b.Q[1:NG,NG+1:NG+b.Ny,NG+1:NG+b.Nz,1:5])
        if !all(isfinite,actual)
            err.=Inf;continue
        end
        err[1]=max(err[1],maximum(abs.((actual[:,:,:,1].-target[:,:,:,1])./target[:,:,:,1])))
        err[2]=max(err[2],maximum(abs.((actual[:,:,:,5].-target[:,:,:,5])./target[:,:,:,5])))
        err[3]=max(err[3],maximum(abs.(actual[:,:,:,2:4].-target[:,:,:,2:4])))
    end
    err=MPI.Allreduce(err,MPI.MAX,MPI.COMM_WORLD)
    counter[]+=1
    if ctx.world_rank==0 && (counter[]<=4 || ctx.stage==0)
        open(path,"a") do io
            println(io,join((counter[],ctx.step,ctx.stage,err...),','))
        end
    end
    maximum(err)<=get(MOLL,"ghost_tolerance",1e-9) ||
        error("Moll final ghost verification failed: rho_rel=$(err[1]) p_rel=$(err[2]) velocity_abs=$(err[3])")
end

function moll_face_slice(array,d,side,ns;component=nothing)
    h=Int(STRUCTURED_FLUX_TANGENTIAL_HALO)
    indices=ntuple(a->a==d ? (side<0 ? 1 : ns[a]+1) : (h+1:h+ns[a]),3)
    component===nothing ? Array(view(array,indices...)) : Array(view(array,indices...,component))
end

function moll_applied_boundary_flux(ctx,bid,cache)
    b=ctx.blocks[bid];ns=(b.Nx,b.Ny,b.Nz);g=cache[bid]
    fs=(ctx.shared_Fx,ctx.shared_Fy,ctx.shared_Fz)
    es=(ctx.shared_em_x,ctx.shared_em_y,ctx.shared_em_z)
    # base mass, cap mass, base U5, base EM, central EM, dissipative EM,
    # all-physical-boundary outward mass and outward U5.
    result=zeros(Float64,8)
    for d in 1:3,side in (-1,1)
        g.physical[2d-(side<0)] || continue
        mass=moll_face_slice(fs[d],d,side,ns;component=1)
        energy=moll_face_slice(fs[d],d,side,ns;component=5)
        result[7]+=side*sum(mass);result[8]+=side*sum(energy)
        if d==1 && side<0
            result[1]=sum(mass);result[2]=sum(mass[g.cap]);result[3]=sum(energy)
            result[4]=sum(moll_face_slice(ct_capture_total(es[d]),d,side,ns))
            result[5]=sum(moll_face_slice(ct_capture_central(es[d]),d,side,ns))
            result[6]=sum(moll_face_slice(ct_capture_dissipative(es[d]),d,side,ns))
        end
    end
    all(isfinite,result)||error("nonfinite applied Moll boundary flux")
    result
end

function moll_configure_verification!(builder)
    get(MOLL,"verification",false) || return
    CT_EM_FLUX_CAPTURE || error("Moll verification requires ct_em_flux_capture=true")
    CASE_CONFIG.physics.viscous && error("Moll verification assumes inviscid fluxes")
    dir=joinpath(@__DIR__,"verification")
    path=Ref{String}("")
    ghostpath=joinpath(dir,"final_ghosts.csv")
    budgetpath=joinpath(dir,"mass_budget.csv")
    cache=Ref{Any}(nothing)
    initial_mass=Ref(NaN); counter=Ref(0); integrated=zeros(Float64,8)
    setup=(ctx)->begin
        mkpath(dir)
        path[]=joinpath(dir,"face_flux_rank$(ctx.world_rank).csv")
        write(path[],"step,stage,block,dt,base_mass,cap_mass,base_U5,base_EM,base_EM_central,base_EM_diss,net_out_mass,net_out_U5\n")
        if ctx.world_rank==0
            write(ghostpath,"check,step,stage,rho_rel,p_rel,velocity_abs\n")
            write(budgetpath,"step,time,mass,initial_mass,cumulative_net_out_mass,mass_closure,base_injected_mass,base_EM_energy\n")
        end
        cache[]=moll_verification_geometry(ctx)
        return nothing
    end
    Simflow.register_case_extension!(builder,:setup,:agn_moll_verification_setup,
        setup;contract=:purelocal)
    ghost_complete=(ctx)->begin
        moll_check_final_ghosts!(ctx,cache[],ghostpath,counter)
        isnan(initial_mass[]) && (initial_mass[]=moll_verification_mass(ctx,cache[]))
        return nothing
    end
    Simflow.register_case_extension!(builder,:ghost_complete,:agn_moll_final_ghost_verification,
        ghost_complete;contract=:collective)
    flux_applied=(ctx)->begin
        bid=ctx.block
        if haskey(ctx.blocks,bid)
            gpu_sync()
            stage=ctx.stage;dt=ctx.dt
            flux=moll_applied_boundary_flux(ctx,bid,cache[])
            # SSPRK3's final-time weights, not its individual commit factors.
            weight=(1/6,1/6,2/3)[stage]
            integrated .+=dt*weight.*flux
            open(path[],"a") do io
                println(io,join((ctx.step,stage,bid,dt,flux...),','))
            end
        end
        return nothing
    end
    Simflow.register_case_extension!(builder,:rk_flux_applied,:agn_moll_applied_flux_verification,
        flux_applied;contract=:purelocal)
    post_observe=(ctx)->begin
        step=ctx.step
        stride=get(MOLL,"verification_stride",10)
        if step%stride==0 || ctx.time>=MOLL["target_time"]-1e-12
            mass=moll_verification_mass(ctx,cache[])
            total=MPI.Allreduce(integrated,MPI.SUM,MPI.COMM_WORLD)
            closure=mass-initial_mass[]+total[7]
            if ctx.world_rank==0
                open(budgetpath,"a") do io
                    println(io,join((step,ctx.time,mass,initial_mass[],total[7],closure,total[1],total[4]),','))
                end
            end
        end
        return nothing
    end
    Simflow.register_case_extension!(builder,:post_observe,:agn_moll_mass_budget_verification,
        post_observe;contract=:collective)
    return nothing
end
