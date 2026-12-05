# simflow-extension-loading: purelocal
# Case-local initialization and observations. No solver modifications.
using TOML
const AGN_OPTIONS = TOML.parsefile(joinpath(@__DIR__, "options.toml"))
const AGN_HELICAL = AGN_OPTIONS["helical"]
const AGN_AMPLITUDE = FT(AGN_OPTIONS["amplitude"])
const AGN_SPEED = FT(1.26sqrt(5/3))

function validate_configured_case!()
    MPI.Comm_size(MPI.COMM_WORLD)==1 || error("AGN case supports only one MPI rank")
end

function initialize_case_state!(Q,x,y,z,rankx,ranky,Nprocs,nx,ny,nz,bid)
    q = zeros(FT,size(Q)); xx,yy,zz=Array(x),Array(y),Array(z)
    for k in NG+1:NG+nz, j in NG+1:NG+ny, i in NG+1:NG+nx
        xc,yc,zc=structured_cell_center_coordinates(xx,yy,zz,i,j,k)
        r=hypot(xc,yc); rc=FT(0.5); a=FT(0.1)
        c=r>0 ? xc/r : zero(FT); s=r>0 ? yc/r : zero(FT)
        bphi=AGN_HELICAL ? (r/rc)/(1+(r/rc)^2) : zero(FT)
        p=AGN_HELICAL ? 1-FT(0.5)*(1-inv(1+(r/rc)^2)^2) : one(FT)
        vr=AGN_AMPLITUDE*exp(-(r-1)^2/(16a^2))*c*sin(FT(pi)*zc)
        q[i,j,k,1]=1; q[i,j,k,2]=vr*c; q[i,j,k,3]=vr*s
        q[i,j,k,4]=AGN_SPEED/2*(1+tanh((1-r)/a))
        q[i,j,k,5]=p; q[i,j,k,6]=p/Rg
        q[i,j,k,7]=-SQRT_MU0_SI*bphi*s
        q[i,j,k,8]=SQRT_MU0_SI*bphi*c
        q[i,j,k,9]=SQRT_MU0_SI*FT(0.25)
    end
    copyto!(Q,q)
end

function in_situ_ct_initial_face_flux_process(blocks,rank,layout,comms)
    potential=(x,y,z,t)->SVector(
        -SQRT_MU0_SI*FT(0.125)*y,
         SQRT_MU0_SI*FT(0.125)*x,
         AGN_HELICAL ? -SQRT_MU0_SI*FT(0.25)*log1p((x*x+y*y)/FT(0.25)) : zero(FT))
    for b in values(blocks)
        ct_initial_face_flux_from_vector_potential!(b,potential)
    end
end

function agn_observe(step,time,blocks)
    length(blocks)==1 || error("AGN observer currently requires one block and one MPI rank")
    b=only(values(blocks)); q=Array(b.Q); u=Array(b.U)
    xx,yy,zz=Array(b.x),Array(b.y),Array(b.z); vol=Array(b.Vol)
    minrho=Inf; minp=Inf; mass=0.; energy=0.; eperp=0.; ekz=0.; em=0.
    core_kflux=0.; total_flux=0.; mode=0.; norm=0.; vmax=0.
    for k in NG+1:NG+b.Nz, j in NG+1:NG+b.Ny, i in NG+1:NG+b.Nx
        rho,vx,vy,vz,p=q[i,j,k,1:5]; bx,by,bz=q[i,j,k,7:9]
        all(isfinite,(rho,vx,vy,vz,p,bx,by,bz,u[i,j,k,5])) || error("nonfinite AGN state")
        rho>0 && p>0 || error("nonpositive AGN state")
        dv=1/vol[i,j,k]; xc,yc,zc=structured_cell_center_coordinates(xx,yy,zz,i,j,k)
        r=hypot(xc,yc); mag=(bx^2+by^2+bz^2)*INV_MU0_SI/2
        minrho=min(minrho,rho); minp=min(minp,p); vmax=max(vmax,abs(vz))
        mass+=rho*dv; energy+=u[i,j,k,5]*dv; eperp+=rho*(vx^2+vy^2)*dv/2
        ekz+=rho*vz^2*dv/2; em+=mag*dv
        # Volume integral / Lz equals axial-average cross-sectional flux.
        total_flux+=((u[i,j,k,5]+p+mag)*vz-(vx*bx+vy*by+vz*bz)*bz*INV_MU0_SI)*dv/2
        r<1 && (core_kflux+=rho*vz^3*dv/4)
        if r>0
            basis=exp(-(r-1)^2/FT(0.16))*(xc/r)*sin(FT(pi)*zc)
            mode+=(vx*xc+vy*yc)/r*basis*dv; norm+=basis^2*dv
        end
    end
    divb=ct_initial_relative_face_divergence(b)
    row=(step,time,time/4,minrho,minp,mass,energy,eperp,ekz,em,core_kflux,total_flux,mode/norm,vmax,divb)
    mkpath(dirname(diagnostic_file))
    open(diagnostic_file,step==0 ? "w" : "a") do io
        step==0 && println(io,"step,time,t_over_ta,rho_min,p_min,mass,total_energy,transverse_ke,axial_ke,magnetic_energy,fixed_core_axial_ke_flux,mean_total_energy_flux,seed_projection,max_abs_vz,relative_divb")
        println(io,join(row,','))
    end
    println("AGN_DIAG step=$step t=$time pmin=$minp divB=$divb")
end
in_situ_initial_process(t,blocks,rank,layout,comms)=agn_observe(0,t,blocks)
# Current runtime dispatches the committed state before incrementing activeTime.
function in_situ_post_process(step,t,dt,blocks,rank,layout,comms)
    if step % get(AGN_OPTIONS,"diagnostic_interval",1)==0 ||
       t+dt >= get(AGN_OPTIONS,"target_time",Inf)*(1-1e-12)
        agn_observe(step,t+dt,blocks)
    end
end

# Startup communication contracts; declarations do not qualify collective failures.
if !isdefined(@__MODULE__, :Simflow)
    import Simflow
end
Simflow.declare_case_hook!(@__MODULE__, :validate_configured_case!, :purelocal)
Simflow.declare_case_hook!(@__MODULE__, :in_situ_initial_process, :purelocal)
Simflow.declare_case_hook!(@__MODULE__, :in_situ_ct_initial_face_flux_process, :purelocal)

Simflow.declare_case_hook!(@__MODULE__, :initialize_case_state!, :purelocal)
