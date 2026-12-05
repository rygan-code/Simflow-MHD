# Native backend kernels; each cell/face is independent except the explicitly
# ordered outward divergence closure layers.
@inline moll_index()=((blockIdx().x-1)*blockDim().x+threadIdx().x,
    (blockIdx().y-1)*blockDim().y+threadIdx().y,(blockIdx().z-1)*blockDim().z+threadIdx().z)
moll_cell_view(b)=(Nx=b.Nx,Ny=b.Ny,Nz=b.Nz,Q=b.Q,U=b.U,x=b.x,y=b.y,z=b.z)
# Fraction of the prescribed inner rotation applied at cylindrical radius R:
# 1 inside the R<=0.5 disk, 0 outside, smoothstep across
# MOLL_INNER_ROTATION_TAPER so the injected toroidal velocity is not a
# cell-centre staircase.  Taper 0 reproduces the legacy hard mask.
@inline function moll_inner_rotation_weight(R)
    MOLL_INNER_ROTATION_TAPER > zero(FT) ||
        return R <= FT(0.5) ? one(FT) : zero(FT)
    t = (FT(0.5) - R) / MOLL_INNER_ROTATION_TAPER
    t = t < zero(FT) ? zero(FT) : (t > one(FT) ? one(FT) : t)
    return t*t*(FT(3) - FT(2)*t)
end
moll_view(b)=(Nx=b.Nx,Ny=b.Ny,Nz=b.Nz,Q=b.Q,U=b.U,x=b.x,y=b.y,z=b.z,
    Bx_face=b.Bx_face,By_face=b.By_face,Bz_face=b.Bz_face,Areai=b.Areai,Areaj=b.Areaj,Areak=b.Areak)
# Keep this arithmetic local to the generated case module.  The shared MHD
# helper lives in the parent solver module and is seen as a dynamic call by
# AMDGPU when this case kernel is compiled.
const MOLL_INV_2MU0 = FT(1.0 / (2.0 * 4.0 * 3.141592653589793e-7))
function moll_hydro_kernel!(b,physical)
    i,j,k=moll_index(); ns=(b.Nx,b.Ny,b.Nz)
    (i>ns[1]+2NG||j>ns[2]+2NG||k>ns[3]+2NG)&&return
    ids=(i,j,k); src=ntuple(d->moll_mirror_cell(ids[d],ns[d],NG,physical[2d-1],physical[2d]),3)
    ids==src&&return
    x,y,z=structured_cell_center_coordinates(b.x,b.y,b.z,ids...)
    xs,ys,zs=structured_cell_center_coordinates(b.x,b.y,b.z,src...)
    bt=spherical_basis(x,y,z); bs=spherical_basis(xs,ys,zs)
    vs1=b.Q[src...,2]; vs2=b.Q[src...,3]; vs3=b.Q[src...,4]
    # Keep the basis transform scalar and concrete for AMDGPU's inference.
    vx=(vs1*bs[1][1]+vs2*bs[1][2]+vs3*bs[1][3])*bt[1][1] +
       (vs1*bs[2][1]+vs2*bs[2][2]+vs3*bs[2][3])*bt[2][1] +
       (vs1*bs[3][1]+vs2*bs[3][2]+vs3*bs[3][3])*bt[3][1]
    vy=(vs1*bs[1][1]+vs2*bs[1][2]+vs3*bs[1][3])*bt[1][2] +
       (vs1*bs[2][1]+vs2*bs[2][2]+vs3*bs[2][3])*bt[2][2] +
       (vs1*bs[3][1]+vs2*bs[3][2]+vs3*bs[3][3])*bt[3][2]
    vz=(vs1*bs[1][1]+vs2*bs[1][2]+vs3*bs[1][3])*bt[1][3] +
       (vs1*bs[2][1]+vs2*bs[2][2]+vs3*bs[2][3])*bt[2][3] +
       (vs1*bs[3][1]+vs2*bs[3][2]+vs3*bs[3][3])*bt[3][3]
    rho=b.Q[src...,1]; p=b.Q[src...,5]
    if i<=NG && physical[1]
        rho,p=atmosphere(x,y,z)
        om=MOLL_ROTATING ? OMEGA*moll_inner_rotation_weight(hypot(x,z)) : zero(FT)
        vx=om*z; vy=zero(FT); vz=-om*x
    end
    b.Q[ids...,1]=rho; b.U[ids...,1]=rho
    b.Q[ids...,2]=vx; b.Q[ids...,3]=vy; b.Q[ids...,4]=vz
    b.U[ids...,2]=rho*vx; b.U[ids...,3]=rho*vy; b.U[ids...,4]=rho*vz
    b.Q[ids...,5]=p;b.Q[ids...,6]=p/(rho*Rg)
    # Keep the GPU call fully explicit: Julia's vararg splat lowers to
    # `jl_f__apply_iterate` in the ROCm kernel when the velocity tuple is
    # Float32, which AMDGPU cannot lower to device code.
    bx=b.Q[ids...,7]; by=b.Q[ids...,8]; bz=b.Q[ids...,9]
    kinetic=FT(0.5)*rho*(vx*vx+vy*vy+vz*vz)
    magnetic=(bx*bx+by*by+bz*bz)*MOLL_INV_2MU0
    b.U[ids...,5]=p/(γ-one(γ))+kinetic+magnetic
    return
end
@inline moll_plane_lo(a,d,physical) = a<d || !physical[2a-1] ? 1 : NG+1
@inline moll_plane_hi(a,d,physical,ns,offset=0) = ns[a]+offset+(a<d || !physical[2a] ? 2NG : NG)
function moll_mirror_face_kernel!(f,a,ns,physical,::Val{D},::Val{B}) where {D,B}
    ids=moll_index()
    any(ntuple(q->ids[q]>ns[q]+2NG+(q==B),3))&&return
    # Later physical directions have not been closed yet. Interface halos,
    # however, are already valid and must participate in mixed corners.
    any(ntuple(q->q!=D && (ids[q]<moll_plane_lo(q,D,physical) || ids[q]>moll_plane_hi(q,D,physical,ns,q==B)),3))&&return
    src=ntuple(q->q!=D ? ids[q] : B==D ? moll_mirror_face(ids[q],ns[q],NG,physical[2q-1],physical[2q]) : moll_mirror_cell(ids[q],ns[q],NG,physical[2q-1],physical[2q]),3)
    ids==src&&return
    f[ids...]=f[src...]/a[src...]*a[ids...]
    return
end
function moll_close_face_kernel!(fs,ns,physical,::Val{D},side,layer) where D
    ii,jj,_=moll_index()
    # One thread per cell in the transverse plane, no inactive volume launch.
    axes=D==1 ? (2,3) : D==2 ? (1,3) : (1,2)
    l1=moll_plane_lo(axes[1],D,physical);l2=moll_plane_lo(axes[2],D,physical)
    n1=moll_plane_hi(axes[1],D,physical,ns)-l1+1;n2=moll_plane_hi(axes[2],D,physical,ns)-l2+1
    (ii>n1||jj>n2)&&return
    pos=side<0 ? NG+1-layer : NG+ns[D]+layer
    ids=ntuple(q->q==D ? pos : q==axes[1] ? ii+l1-1 : jj+l2-1,3)
    transverse=zero(FT)
    for a in 1:3
        if a!=D
            hi=ntuple(q->ids[q]+(q==a),3)
            transverse+=fs[a][hi...]-fs[a][ids...]
        end
    end
    hi=ntuple(q->ids[q]+(q==D),3)
    if side<0;fs[D][ids...]=fs[D][hi...]+transverse
    else;fs[D][hi...]=fs[D][ids...]-transverse;end
    return
end
function moll_gravity_kernel!(b,u,dt)
    ii,jj,kk=moll_index();(ii>b.Nx||jj>b.Ny||kk>b.Nz)&&return
    i,j,k=ii+NG,jj+NG,kk+NG
    x,y,z=structured_cell_center_coordinates(b.x,b.y,b.z,i,j,k)
    g=-20*SVector(x,y,z)/(x*x+y*y+z*z)^1.5
    rho=b.U[i,j,k,1]
    u[i,j,k,5]+=dt*(b.U[i,j,k,2]*g[1]+b.U[i,j,k,3]*g[2]+b.U[i,j,k,4]*g[3])
    for a in 1:3;u[i,j,k,a+1]+=dt*rho*g[a];end
    return
end
# SINGLE SOURCE OF TRUTH for the Moll radiative-cooling pressure increment.
# The production kernel below and the read-only predictive diagnostic both
# call this, so a predicted carrier value IS the value production will write.
# The body is the original expression tree, unchanged and in the same order:
# Julia does not reassociate floating point without @fastmath, so the compiled
# result is bitwise identical. tests/test_ct_carrier_min_probe.jl pins that
# rather than assuming it.
@inline function moll_cooling_dp(x,y,z,rho,p,dt,tau)
    rho0,p0=atmosphere(x,y,z)
    return -p0*((p/rho)/(p0/rho0)-1)*dt/tau
end
function moll_cooling_kernel!(b,dt,tau,internal=nothing,clip=nothing)
    ii,jj,kk=moll_index();(ii>b.Nx||jj>b.Ny||kk>b.Nz)&&return
    i,j,k=ii+NG,jj+NG,kk+NG
    x,y,z=structured_cell_center_coordinates(b.x,b.y,b.z,i,j,k)
    rho=b.Q[i,j,k,1];p=b.Q[i,j,k,5]
    dp=moll_cooling_dp(x,y,z,rho,p,dt,tau)
    # The native strict recovery immediately following this kernel rejects
    # nonpositive pressure. Do not silently clip the cooling increment.
    p_new=p+dp
    b.U[i,j,k,5]+=dp/(γ-1);b.Q[i,j,k,5]=p_new;b.Q[i,j,k,6]=p_new/(rho*Rg)
    if internal !== nothing
        q_pre=internal[i,j,k]
        # `p_new` is the value already committed to b.Q above, so the entropy
        # source cannot drift away from the pressure it tracks. Under the default
        # (CT_CARRIER_ENTROPY_SOURCE=off) this is the production
        # ct_carrier_heat_density(dp,rho,g) expression, bit for bit.
        dq_free=ct_carrier_entropy_cooling_increment(q_pre,dp,p,p_new,rho,γ)
        dq=dq_free
        # The limiter is a POSITIVITY safeguard, not a recovery tool. It must
        # not engage once the primary pressure is already non-positive: the
        # exact entropy source then drives the carrier non-positive as well,
        # the strict recovery rejects the state, and that rejection is the
        # provenance this cell needs. Letting the limiter run there computed
        # theta = min(1, q*(1-beta)/|dq|) and returned q_new = beta*q > 0 for
        # BOTH p_new = 0 and p_new < 0, i.e. it laundered a state that was
        # already being rejected into a plausible positive carrier.
        if MOLL_CARRIER_CLIP_ENABLED&&dq_free<zero(FT)&&p_new>zero(FT)
            # Only a SOUND carrier is protected. If q_pre is already
            # non-positive or non-finite the limiter must not launder a
            # genuinely broken state into a small positive number: leave dq_free
            # alone so the failure stays visible to the strict recovery.
            if isfinite(q_pre)&&q_pre>zero(FT)
                θ=min(one(FT),q_pre*(one(FT)-MOLL_CARRIER_CLIP_BETA)/(-dq_free))
                dq=dq_free*θ
            end
        end
        internal[i,j,k]+=dq
        # Record the removed sink for ONE selected cell only. `clip` is a
        # (1-element buffer, target index) pair, so no full-domain array is
        # written and the limiter can never be a silent clip.
        if clip !== nothing && ii==clip[2][1] && jj==clip[2][2] && kk==clip[2][3]
            clip[1][1]=dq-dq_free
        end
    end
    return
end
function moll_hydro!(b,physical)
    ns=(b.Nx,b.Ny,b.Nz); nb=ntuple(a->cld(ns[a]+2NG,nthreads[a]),3)
    @gpu_launch threads=nthreads blocks=nb moll_hydro_kernel!(moll_cell_view(b),physical)
    gpu_sync()
end
function moll_faces!(b,physical)
    ns=(b.Nx,b.Ny,b.Nz);fs=(b.Bx_face,b.By_face,b.Bz_face);ars=(b.Areai,b.Areaj,b.Areak)
    for d in 1:3
        # Finish closure before the next direction mirrors these donors.
        for component in 1:3
            nb=ntuple(a->cld(ns[a]+2NG+(a==component),nthreads[a]),3)
            @gpu_launch threads=nthreads blocks=nb moll_mirror_face_kernel!(fs[component],ars[component],ns,physical,Val(d),Val(component))
        end
        for side in (-1,1),layer in 1:NG
            physical[2d-(side<0)] || continue
            ax=d==1 ? (2,3) : d==2 ? (1,3) : (1,2)
            n1=moll_plane_hi(ax[1],d,physical,ns)-moll_plane_lo(ax[1],d,physical)+1
            n2=moll_plane_hi(ax[2],d,physical,ns)-moll_plane_lo(ax[2],d,physical)+1
            nb=(cld(n1,16),cld(n2,8),1)
            @gpu_launch threads=(16,8,1) blocks=nb moll_close_face_kernel!(fs,ns,physical,Val(d),side,layer)
        end
    end
    gpu_sync()
end
