# simflow-extension-loading: purelocal
# CPU, single-block Moll-inspired short-domain experiment. Not a reproduction.
using TOML
const MOLL=TOML.parsefile(joinpath(@__DIR__,"options.toml"))
const MC=SQRT_MU0_SI*sqrt(FT(18))*FT(30/31)*25
const MD=SQRT_MU0_SI*sqrt(FT(18))*FT(1/31)*10
atmosphere(x,y,z)=((5/sqrt(x*x+y*y+z*z))^3,(5/sqrt(x*x+y*y+z*z))^4)
function moll_b(x,y,z)
    r=sqrt(x*x+y*y+z*z); s=z+5; q=sqrt(x*x+y*y+s*s)
    return (MC*x/r^3+MD*x/(q*(q+s)),MC*y/r^3+MD*y/(q*(q+s)),MC*z/r^3+MD/q)
end
function validate_configured_case!()
    MPI.Comm_size(MPI.COMM_WORLD)==1 || error("single rank required")
end
function initialize_case_state!(Q,x,y,z,rx,ry,np,nx,ny,nz,bid)
    q=zeros(FT,size(Q)); xx,yy,zz=Array(x),Array(y),Array(z)
    for k in NG+1:NG+nz,j in NG+1:NG+ny,i in NG+1:NG+nx
        xc,yc,zc=structured_cell_center_coordinates(xx,yy,zz,i,j,k)
        rho,p=atmosphere(xc,yc,zc); bx,by,bz=moll_b(xc,yc,zc)
        q[i,j,k,1]=rho; q[i,j,k,5]=p; q[i,j,k,6]=p/(rho*Rg)
        q[i,j,k,7]=bx; q[i,j,k,8]=by; q[i,j,k,9]=bz
    end
    copyto!(Q,q)
end
function in_situ_ct_initial_face_flux_process(blocks,rank,layout,comms)
    potential=(x,y,z,t)->begin
        r=sqrt(x*x+y*y+z*z); s=z+5; q=sqrt(x*x+y*y+s*s)
        f=MC/(r*(r+z))+MD/(q+s)
        SVector(-y*f,x*f,zero(FT))
    end
    for b in values(blocks); ct_initial_face_flux_from_vector_potential!(b,potential); end
end
function configure_case_extensions!(builder)
    # Add the Euler gravity increment to the private RK source candidate.
    gravity=(source::SourceContext)->begin
        b=merge(source.geometry,(U=source.conservative,Q=source.primitive))
        u=source.candidate; dt=source.interval
        for k in NG+1:NG+b.Nz,j in NG+1:NG+b.Ny,i in NG+1:NG+b.Nx
            x,y,z=structured_cell_center_coordinates(b.x,b.y,b.z,i,j,k)
            f=-20/(x*x+y*y+z*z)^1.5; gx,gy,gz=f*x,f*y,f*z
            rho=b.U[i,j,k,1]
            u[i,j,k,5]+=dt*(b.U[i,j,k,2]*gx+b.U[i,j,k,3]*gy+b.U[i,j,k,4]*gz)
            u[i,j,k,2]+=dt*rho*gx; u[i,j,k,3]+=dt*rho*gy; u[i,j,k,4]+=dt*rho*gz
        end
        return nothing
    end
    Simflow.register_case_extension!(builder,:rk_source_after,:agn_moll_gravity,
        gravity;contract=:purelocal)
    # Preserve the pilot's original low-z shell and ordinary transaction only.
    # Rank-mask, filtered and final-CT policies are not added by this adapter.
    fluid_boundary=(ctx::BCContext)->begin
        b=boundary_block_borrow(ctx)
        for k in 1:NG,j in 1:b.Ny+2NG,i in 1:b.Nx+2NG
            x,y,z=structured_cell_center_coordinates(b.x,b.y,b.z,i,j,k)
            rho,p=atmosphere(x,y,z)
            omega=MOLL["rotating"] && hypot(x,y)<0.5 ? 0.1sqrt(18)/0.5 : 0.
            vx,vy=-omega*y,omega*x
            b.Q[i,j,k,1]=rho; b.Q[i,j,k,2]=vx; b.Q[i,j,k,3]=vy; b.Q[i,j,k,4]=0
            b.Q[i,j,k,5]=p; b.Q[i,j,k,6]=p/(rho*Rg)
            b.U[i,j,k,1]=rho; b.U[i,j,k,2]=rho*vx; b.U[i,j,k,3]=rho*vy; b.U[i,j,k,4]=0
            b.U[i,j,k,5]=mhd_energy_density_from_primitive(rho,vx,vy,zero(FT),p,b.Q[i,j,k,7],b.Q[i,j,k,8],b.Q[i,j,k,9],γ)
        end
        return nothing
    end
    Simflow.register_case_boundary!(builder,StructuredBoundaryProvider(
        name=:agn_moll,
        fluid_after=fluid_boundary,
        fluid_transactions=(:ghost,),
    ))
end
function moll_observe(step,t,blocks)
    b=only(values(blocks)); q=Array(b.Q)
    minrho=Inf; minp=Inf; ebphi=0.; ekz=0.; maxvz=-Inf; minvz=Inf; mass=0.
    open(joinpath(@__DIR__,"slice_$(step).csv"),"w") do io
        println(io,"x,y,z,rho,p,vx,vy,vz,bphi")
        for k in NG+1:NG+b.Nz,j in NG+1:NG+b.Ny,i in NG+1:NG+b.Nx
            x,y,z=structured_cell_center_coordinates(b.x,b.y,b.z,i,j,k)
            rho,vx,vy,vz,p=q[i,j,k,1:5]; r=hypot(x,y)
            bp=(-y*q[i,j,k,7]+x*q[i,j,k,8])/r/SQRT_MU0_SI
            all(isfinite,(rho,p,vx,vy,vz,bp)) && rho>0 && p>0 || error("Invalid state")
            dv=1/b.Vol[i,j,k]; mass+=rho*dv; ebphi+=bp^2*dv/2; ekz+=rho*vz^2*dv/2
            minrho=min(minrho,rho); minp=min(minp,p); maxvz=max(maxvz,vz); minvz=min(minvz,vz)
            j==NG+div(b.Ny,2)+1 && println(io,join((x,y,z,rho,p,vx,vy,vz,bp),','))
        end
    end
    divb=ct_initial_relative_face_divergence(b)
    open(diagnostic_file,step==0 ? "w" : "a") do io
        step==0 && println(io,"step,time,rho_min,p_min,mass,toroidal_magnetic_energy,axial_ke,max_vz,min_vz,relative_divb")
        println(io,join((step,t,minrho,minp,mass,ebphi,ekz,maxvz,minvz,divb),','))
    end
    println("MOLL_DIAG step=$step t=$t Ephi=$ebphi vz=[$minvz,$maxvz] divB=$divb")
end
in_situ_initial_process(t,blocks,rank,layout,comms)=moll_observe(0,t,blocks)
function in_situ_post_process(step,t,dt,blocks,rank,layout,comms)
    (step%20==0 || t+dt>=MOLL["target_time"]*(1-1e-12)) && moll_observe(step,t+dt,blocks)
end

# Startup communication contracts; declarations do not qualify collective failures.
if !isdefined(@__MODULE__, :Simflow)
    import Simflow
end
Simflow.declare_case_hook!(@__MODULE__, :validate_configured_case!, :purelocal)
Simflow.declare_case_hook!(@__MODULE__, :configure_case_extensions!, :purelocal)
Simflow.declare_case_hook!(@__MODULE__, :in_situ_initial_process, :purelocal)
Simflow.declare_case_hook!(@__MODULE__, :in_situ_ct_initial_face_flux_process, :purelocal)

Simflow.declare_case_hook!(@__MODULE__, :initialize_case_state!, :purelocal)
