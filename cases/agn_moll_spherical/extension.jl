# simflow-extension-loading: purelocal
using TOML, LinearAlgebra
const MOLL=TOML.parsefile(joinpath(@__DIR__,"options.toml"))
const MOLL_ROTATING=Bool(MOLL["rotating"])
const MOLL_R0=FT(MOLL["r0"])
const MOLL_DIAG_STRIDE = get(MOLL,"diagnostic_stride",MOLL["target_time"] > 1 ? 1000 : 1)
const MC=SQRT_MU0_SI*sqrt(FT(18))*FT(30/31)*25
const MD=SQRT_MU0_SI*sqrt(FT(18))*FT(1/31)*(5+MOLL_R0)
atmosphere(x,y,z)=((5/sqrt(x*x+y*y+z*z))^3,(5/sqrt(x*x+y*y+z*z))^4)

# Master switch for the cooling-sink limiter below (default OFF).
#
# The limiter is a FALLBACK on a fallback energy, and it is a behavioural change
# to the default path: when it binds it maps q_new to exactly beta*q, so a single
# cooling step discards (1-beta) of the carrier. That must not happen silently on
# a default run, which is why every other switch in this work is compile-time
# gated and default-off. OFF leaves `dq = dq_free` verbatim, i.e. the production
# call is bit-for-bit the pre-limiter expression.
#
# It is also empirically redundant when the entropy source is the exact `ratio`
# form: on Kunshan segments 300k-400k (844832 sampled records with this limiter
# armed and recording) the limiter bound ZERO times, because `ratio` holds
# |dq|/q at ~2e-4 and theta stays at 1. Prefer
# OPENCFD_CT_CARRIER_ENTROPY_SOURCE=ratio and leave this off unless you
# specifically need the backstop.
const MOLL_CARRIER_CLIP_ENABLED =
    lowercase(get(ENV,"MOLL_CARRIER_CLIP_ENABLED","false")) in ("1","true","yes","on")

# Fraction of the entropy carrier that a cooling step must leave behind.
#
# It is RELATIVE, and that is forced by floating point rather than taste. An
# absolute floor of 1e-30 against q ~ 1e-4 is 26 decades below the ulp of q,
# so `q_floor - q` rounds to exactly `-q`, the applied increment becomes `-q`,
# and q lands on 0.0 -- which is NOT usable, since ct_carrier_usable is
# `isfinite(q) && q > 0`. A relative floor never evaluates that difference and
# keeps full relative precision.
#
# Only the AUXILIARY carrier is limited. b.U, b.Q and p follow the production
# expression untouched: this is a fallback on a fallback energy, not a change
# to the physical cooling.
const MOLL_CARRIER_CLIP_BETA = let v=lowercase(get(ENV,"MOLL_CARRIER_CLIP_BETA","0.05"))
    x=tryparse(Float64,v)
    (x===nothing||!(x>zero(Float64))||x>=one(Float64)) ? 0.05 : x
end

# Per-cell record of the cooling sink the limiter removed. Off by default: no
# buffer is allocated and the kernel receives `nothing`, leaving the production
# call byte-identical. On: every non-zero entry is a cell where the limiter
# actually bound, so the limiter can never be a silent clip.
const MOLL_CARRIER_CLIP_RECORD =
    lowercase(get(ENV,"MOLL_CARRIER_CLIP_RECORD","false")) in ("1","true","yes","on")

# The single cell whose clipped sink is recorded, block-local and 1-based.
# This is the cell the offline attribution identified as the one that first
# crossed zero. Keeping the record to one cell is deliberate: a full-domain
# array write per step would reintroduce the traffic the abandoned min probe
# existed to avoid.
const MOLL_CARRIER_CLIP_TARGET = let
    # Written without `=>` pairs or `!f` composition: both parse in the local
    # Julia 1.12 but the REMOTE runtime is 1.10, where the compact chained form
    # below was a ParseError and killed job 123221611 at load time. Keep this
    # deliberately plain.
    raw=lowercase(get(ENV,"MOLL_CARRIER_CLIP_TARGET","2,1,43"))
    v=replace(raw, "," => " ")
    parts=split(v)
    keep=String[]
    for s in parts
        isempty(s) || push!(keep,s)
    end
    p=tryparse.(Int,keep)
    (length(p)==3 && all(x->x>0,p)) ? (p[1],p[2],p[3]) : (2,1,43)
end
function moll_b(x,y,z)
    r=sqrt(x*x+y*y+z*z); s=y+MOLL_R0; q=sqrt(x*x+z*z+s*s)
    SVector(MC*x/r^3+MD*x/(q*(q+s)),MC*y/r^3+MD/q,MC*z/r^3+MD*z/(q*(q+s)))
end
# Mach number evaluated at the rim on r=5, not at the on-axis point.
const OMEGA=0.1*norm(moll_b(0.5,sqrt(25-0.25),0.))/SQRT_MU0_SI/0.5
# Inner-sphere rotation edge: the legacy rule switches v_phi on only for
# R=hypot(x,z)<=0.5 evaluated at cell centres, which is a grid-scale staircase
# (the angular cell is ~0.023 long at r=5).  A taper of this many code length
# units smooths the edge; 0 restores the legacy hard mask for A/B runs.
const MOLL_INNER_ROTATION_TAPER=FT(get(MOLL,"inner_rotation_taper",0.05))
include(joinpath(@__DIR__,"boundary.jl"))
include(joinpath(@__DIR__,"parallel_boundary.jl"))
include(joinpath(@__DIR__,"backend_kernels.jl"))
include(joinpath(@__DIR__,"verification.jl"))
function validate_configured_case!()
    @static if USE_CUDA; CUDA.allowscalar(false); elseif USE_ROCM; AMDGPU.allowscalar(false); end
end
function initialize_case_state!(Q,x,y,z,rx,ry,np,nx,ny,nz,bid)
    q=zeros(FT,size(Q)); x,y,z=Array(x),Array(y),Array(z)
    for k in NG+1:NG+nz,j in NG+1:NG+ny,i in NG+1:NG+nx
        xc,yc,zc=structured_cell_center_coordinates(x,y,z,i,j,k)
        rho,p=atmosphere(xc,yc,zc); bb=moll_b(xc,yc,zc)
        q[i,j,k,1]=rho; q[i,j,k,5]=p; q[i,j,k,6]=p/(rho*Rg)
        for a in 1:3; q[i,j,k,a+6]=bb[a]; end
    end
    copyto!(Q,q)
end
function in_situ_ct_initial_face_flux_process(blocks,rank,layout,comms)
    potential=(x,y,z,t)->begin
        r=sqrt(x*x+y*y+z*z); s=y+MOLL_R0; q=sqrt(x*x+z*z+s*s)
        f=MC/(r*(r+y))+MD/(q+s)
        SVector(z*f,zero(FT),-x*f)
    end
    for b in values(blocks); ct_initial_face_flux_from_vector_potential!(b,potential); end
end
function configure_case_extensions!(builder)
    # Case-owned per-block clipped-sink buffers remain lazy and default-off.
    # The closure keeps their lifetime without writing a solver-private field.
    carrier_clip=Dict{Int,Any}()
    gravity=(source::SourceContext)->begin
        b=merge(source.geometry,(U=source.conservative,Q=source.primitive))
        u=source.candidate; dt=source.interval
        nb=(cld(b.Nx,nthreads[1]),cld(b.Ny,nthreads[2]),cld(b.Nz,nthreads[3]))
        @gpu_launch threads=nthreads blocks=nb moll_gravity_kernel!(moll_cell_view(b),u,dt)
        gpu_sync()
        return nothing
    end
    Simflow.register_case_extension!(builder,:rk_source_after,:agn_moll_spherical_gravity,
        gravity;contract=:purelocal)
    physical_mask=(ctx::BCContext)->ntuple(
        face->ctx.faces.physical[face] && ctx.faces.types[face]==Int32(BC_ZERO_GRADIENT),
        6,
    )
    hydro_boundary=(ctx::BCContext)->begin
        moll_hydro!(boundary_block_borrow(ctx),physical_mask(ctx))
    end
    face_boundary=(ctx::BCContext)->begin
        moll_faces!(boundary_block_borrow(ctx),physical_mask(ctx))
    end
    # Both U transactions use this provider. The halo layer owns bootstrap Q
    # exchange before native BC and after the prescribed hydro corner update.
    # Final CT still reapplies hydro before native magnetic/energy closure;
    # face flux extension still follows the complete native face-halo chain.
    Simflow.register_case_boundary!(builder,StructuredBoundaryProvider(
        name=:agn_moll_spherical,
        fluid_after=hydro_boundary,
        ct_physical_before=CASE_CONFIG.physics.ct ? hydro_boundary : nothing,
        face_b_after=CASE_CONFIG.physics.ct ? face_boundary : nothing,
        bootstrap_q_exchange=CASE_CONFIG.physics.ct,
        fluid_transactions=(:ghost,:ghost_filtered),
    ))
    # Paper I Eq.(11), once per complete step, before observations/output.
    cooling=(ctx)->begin
        dt=ctx.dt
        tau=MOLL["tau_k_paper"]/sqrt(5/3)
        diag_target=nothing
        for b in values(ctx.blocks)
            nb=(cld(b.Nx,nthreads[1]),cld(b.Ny,nthreads[2]),cld(b.Nz,nthreads[3]))
            # Clipped-sink record for ONE selected cell, not a whole-block array.
            # Off by default: no buffer, kernel argument stays `nothing`, and the
            # production call is byte-identical. When on, the kernel writes a
            # single scalar for the target cell only, so the limiter can never
            # be a silent clip and no full-domain buffer is ever allocated.
            clip=nothing
            if MOLL_CARRIER_CLIP_RECORD
                # MUST be a DEVICE array: this is passed as a kernel argument,
                # and a host Vector is not isbits. Using host `zeros(FT,1)` here
                # is what killed job 123223887 with
                #   KernelError: passing and using non-bitstype argument
                d=get!(()->gpu_zeros(FT,1),carrier_clip,b.id)
                fill!(d,FT(0))
                clip=(d,MOLL_CARRIER_CLIP_TARGET)
            end
            @static if @isdefined(CT_CARRIER_FACE_DIAG) && CT_CARRIER_FACE_DIAG
                if ct_carrier_face_diag_target_active(
                    ctx.step, ctx.world_rank, b.id,
                )
                    diag=get(ctx.carrier_face_diag,b.id,nothing)
                    if diag !== nothing
                        ct_carrier_face_diag_capture_cooling!(
                            diag,b,dt,tau,ctx.step,ctx.world_rank;
                            cooling_dp=moll_cooling_dp,
                        )
                        diag_target=(diag,b)
                    end
                end
            end
            @gpu_launch threads=nthreads blocks=nb moll_cooling_kernel!(moll_cell_view(b),dt,tau,b.rho_e_aux,clip)
        end
        gpu_sync()
        @static if @isdefined(CT_CARRIER_FACE_DIAG) && CT_CARRIER_FACE_DIAG
            diag_target === nothing || ct_carrier_face_diag_report_cooling!(
                diag_target[1],diag_target[2],ctx.step,stdout,ctx.world_rank,
            )
        end
        # One scalar per block, read once per step, printed only when non-zero.
        if MOLL_CARRIER_CLIP_RECORD
            for (bid,d) in carrier_clip
                v=Float64(Array(d)[1])
                v==0 && continue
                b=ctx.blocks[bid]
                @printf("CT_MOLL_CLIP step=%d rank=%d block=%d cell=%s clipped_sink=%+.17e q_post=%+.17e rho=%+.17e p=%+.17e\n",
                        ctx.step,ctx.world_rank,bid,MOLL_CARRIER_CLIP_TARGET,v,
                        Float64(Array(b.rho_e_aux)[MOLL_CARRIER_CLIP_TARGET[1]+NG,
                                                     MOLL_CARRIER_CLIP_TARGET[2]+NG,
                                                     MOLL_CARRIER_CLIP_TARGET[3]+NG]),
                        Float64(Array(b.Q)[MOLL_CARRIER_CLIP_TARGET[1]+NG,
                                           MOLL_CARRIER_CLIP_TARGET[2]+NG,
                                           MOLL_CARRIER_CLIP_TARGET[3]+NG,1]),
                        Float64(Array(b.Q)[MOLL_CARRIER_CLIP_TARGET[1]+NG,
                                           MOLL_CARRIER_CLIP_TARGET[2]+NG,
                                           MOLL_CARRIER_CLIP_TARGET[3]+NG,5]))
                flush(stdout)
            end
        end
        return nothing
    end
    # The numerical caller owns the successful cooling halo transaction and
    # invokes native x-filtering only after that transaction completes.
    Simflow.register_case_extension!(builder,:post_update_before,:agn_moll_spherical_cooling,
        cooling;contract=:collective)
    moll_configure_verification!(builder)
end
function observe(step,t,blocks)
    rhomin,pmin,vmax,tmax,ephi,volmin,db,valid =
        Simflow._case_observer_local!(@__MODULE__, :agn_observer_sampling) do
        rhomin=Inf; pmin=Inf; vmax=0.; tmax=0.; ephi=0.; volmin=Inf
        db=0.; valid=true
        for device_b in values(blocks)
        b=(Nx=device_b.Nx,Ny=device_b.Ny,Nz=device_b.Nz,Q=Array(device_b.Q),x=Array(device_b.x),y=Array(device_b.y),z=Array(device_b.z),Vol=Array(device_b.Vol))
        for k in NG+1:NG+b.Nz,j in NG+1:NG+b.Ny,i in NG+1:NG+b.Nx
            x,y,z=structured_cell_center_coordinates(b.x,b.y,b.z,i,j,k)
            rho=b.Q[i,j,k,1]; p=b.Q[i,j,k,5]; rho0,p0=atmosphere(x,y,z)
            valid &= all(isfinite,b.Q[i,j,k,1:9])&&rho>0&&p>0
            rhomin=min(rhomin,rho); pmin=min(pmin,p); vmax=max(vmax,norm(b.Q[i,j,k,2:4])); tmax=max(tmax,p/rho/(p0/rho0))
            R=hypot(x,z); bp=R>0 ? (z*b.Q[i,j,k,7]-x*b.Q[i,j,k,9])/R/SQRT_MU0_SI : 0.
            dv=1/b.Vol[i,j,k]; volmin=min(volmin,dv); ephi+=bp^2*dv/2
        end
        db=CASE_CONFIG.physics.ct ? max(db,ct_initial_relative_face_divergence(device_b)) : NaN
        end
        (rhomin,pmin,vmax,tmax,ephi,volmin,db,valid)
    end
    # Every rank participates, including ranks without a local block. Fail
    # collectively so a local invalid state cannot strand peers in reduction.
    comm=MPI.COMM_WORLD
    valid=Simflow._case_observer_collective!(() -> MPI.Allreduce(valid && volmin>0,MPI.LAND,comm), @__MODULE__, :agn_observer_allreduce; communicator=comm)
    rhomin=Simflow._case_observer_collective!(() -> MPI.Allreduce(rhomin,MPI.MIN,comm), @__MODULE__, :agn_observer_allreduce; communicator=comm)
    pmin=Simflow._case_observer_collective!(() -> MPI.Allreduce(pmin,MPI.MIN,comm), @__MODULE__, :agn_observer_allreduce; communicator=comm)
    volmin=Simflow._case_observer_collective!(() -> MPI.Allreduce(volmin,MPI.MIN,comm), @__MODULE__, :agn_observer_allreduce; communicator=comm)
    vmax=Simflow._case_observer_collective!(() -> MPI.Allreduce(vmax,MPI.MAX,comm), @__MODULE__, :agn_observer_allreduce; communicator=comm)
    tmax=Simflow._case_observer_collective!(() -> MPI.Allreduce(tmax,MPI.MAX,comm), @__MODULE__, :agn_observer_allreduce; communicator=comm)
    db=Simflow._case_observer_collective!(() -> MPI.Allreduce(db,MPI.MAX,comm), @__MODULE__, :agn_observer_allreduce; communicator=comm)
    CASE_CONFIG.physics.ct || (db=NaN)
    ephi=Simflow._case_observer_collective!(() -> MPI.Allreduce(ephi,MPI.SUM,comm), @__MODULE__, :agn_observer_allreduce; communicator=comm)
    Simflow._case_observer_local!(@__MODULE__, :agn_observer_append) do
        valid||error("nonpositive/nonfinite state or metric on at least one rank")
        MPI.Comm_rank(comm)==0 || return nothing
        Simflow._observer_file!(@__MODULE__,diagnostic_file,step==0 ? "w" : "a") do io
            step==0&&println(io,"step,time_code,time_paper,rho_min,p_min,max_speed,max_T_over_T0,Ephi,relative_divb,min_cell_volume")
            println(io,join((step,t,t*sqrt(5/3),rhomin,pmin,vmax,tmax,ephi,db,volmin),','))
        end
        println("SPHERICAL_DIAG step=$step t=$t rho_min=$rhomin p_min=$pmin vmax=$vmax divB=$db")
    end
end
in_situ_initial_process(t,b,r,l,c)=observe(0,t,b)
function in_situ_post_process(s,t,dt,b,r,l,c)
    # A full host copy of the paper grid is hundreds of MB.  Keep the smoke
    # profile stepwise, while matching the formal case's output interval.
    if s % MOLL_DIAG_STRIDE == 0 || t+dt >= MOLL["target_time"]
        observe(s,t+dt,b)
    end
    nothing
end

# Startup communication contracts; declarations do not qualify collective failures.
if !isdefined(@__MODULE__, :Simflow)
    import Simflow
end
Simflow.declare_case_hook!(@__MODULE__, :validate_configured_case!, :purelocal)
Simflow.declare_case_hook!(@__MODULE__, :configure_case_extensions!, :purelocal)
Simflow.declare_case_hook!(@__MODULE__, :in_situ_initial_process, :collective)
Simflow.declare_case_hook!(@__MODULE__, :in_situ_ct_initial_face_flux_process, :purelocal)

Simflow.declare_case_hook!(@__MODULE__, :initialize_case_state!, :purelocal)
