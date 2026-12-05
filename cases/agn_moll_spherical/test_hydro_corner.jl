# Exercise the actual device-kernel bodies at one physical/interblock corner.
using Test, StaticArrays, LinearAlgebra
const ROOT=abspath(joinpath(@__DIR__,"..",".."))
const FT=Float64
const NG=4
const γ=5/3
const Rg=1.0
const QBX=7; const QBY=8; const QBZ=9; const QPSI=10
const MOLL_ROTATING=false
const OMEGA=0.0
const CT_DUAL_ENERGY_CARRIER_ENTROPY=false
const CT_CARRIER_POSITIVITY_PROBE=false
const MOLL_CARRIER_CLIP_ENABLED=false
const MOLL_CARRIER_CLIP_BETA=0.05
const test_cell=Ref((1,1,1))
blockIdx()=(x=1,y=1,z=1)
blockDim()=(x=1,y=1,z=1)
threadIdx()=(x=test_cell[][1],y=test_cell[][2],z=test_cell[][3])
macro gpu_launch(args...); :(nothing); end
include(joinpath(ROOT,"src","core","state","mhd_units.jl"))
include(joinpath(ROOT,"tests","ct_carrier_switch_stubs.jl"))
include(joinpath(ROOT,"src","numerics","ct","energy","ct_internal_energy.jl"))
include(joinpath(ROOT,"src","mesh","structured","structured_coordinates.jl"))
include(joinpath(ROOT,"src","physics","boundary_conditions","boundary_types.jl"))
include(joinpath(@__DIR__,"boundary.jl"))
include(joinpath(@__DIR__,"parallel_boundary.jl"))
include(joinpath(@__DIR__,"backend_kernels.jl"))

atmosphere(x,y,z)=((5/sqrt(x*x+y*y+z*z))^3,(5/sqrt(x*x+y*y+z*z))^4)
@testset "Moll cooling updates both energy carriers by the same thermal increment" begin
    n=1;m=n+2NG;c=(NG+1,NG+1,NG+1)
    q=zeros(m,m,m,10);u=zeros(m,m,m,5)
    x=fill(1.0,m+1,m+1,m+1);y=fill(10.0,m+1,m+1,m+1);z=copy(x)
    rho,p0=atmosphere(1.0,10.0,1.0)
    q[c...,1]=rho;q[c...,5]=2p0;u[c...,5]=1.0
    a=fill(2p0/(γ-1),m,m,m)
    b=(Nx=n,Ny=n,Nz=n,Q=q,U=u,x=x,y=y,z=z)
    test_cell[]=(1,1,1)
    expected=-p0*0.1/2
    moll_cooling_kernel!(b,0.1,2.0,a)
    @test u[c...,5]-1≈expected/(γ-1)
    @test a[c...]≈(2p0+expected)/(γ-1)
    @test q[c...,5]≈2p0+expected
end

# Load native closure without initializing unrelated solver/boundary machinery.
tree=Meta.parseall(read(joinpath(ROOT,"src","physics","boundary_conditions",
                              "structured_boundary.jl"),String))
for ex in tree.args
    inner=ex isa Expr && ex.head==:macrocall ? ex.args[end] : ex
    if inner isa Expr && inner.head==:function && inner.args[1] isa Expr &&
       inner.args[1].head==:call && inner.args[1].args[1] in
       (:_ct_is_physical_boundary_type,:finalize_ct_physical_ghost_energy_kernel!)
        Core.eval(@__MODULE__,ex)
    end
end

@testset "Moll final hydro refresh closes a cold exchanged corner" begin
    n=8; m=n+2NG
    x=[0.02*(i-NG) for i=1:m+1,j=1:m+1,k=1:m+1]
    y=[900.0+j for i=1:m+1,j=1:m+1,k=1:m+1]
    z=[0.02*(k-NG) for i=1:m+1,j=1:m+1,k=1:m+1]
    q=zeros(m,m,m,10); u=zeros(m,m,m,5)
    q[:,:,:,1].=1.3e-7; q[:,:,:,2].=1e-4; q[:,:,:,5].=1e-16
    q[:,:,:,7].=5e-9; q[:,:,:,8].=1.6e-6; q[:,:,:,9].=2.5e-7
    b=(Nx=n,Ny=n,Nz=n,Q=q,U=u,x=x,y=y,z=z)
    physical=(false,true,true,false,false,false)
    cell=(n+NG+1,NG,NG); donor=(n+NG,NG+1,NG)
    test_cell[]=cell
    moll_hydro_kernel!(b,physical)
    # New exchanged conservative hydro arrives after the early boundary pass;
    # final CT recovery also refreshes the donor primitive used by Moll.
    u[cell...,1]=1.301e-7; u[cell...,2]=1.301e-7*2e-4
    q[donor...,1]=1.301e-7; q[donor...,2]=3e-4
    donor_before=copy(q[donor...,:])
    close_energy!()=finalize_ct_physical_ghost_energy_kernel!(
        u,q,0,0,0,BC_INTERBLOCK,BC_ZERO_GRADIENT,BC_ZERO_GRADIENT,
        BC_INTERBLOCK,BC_INTERBLOCK,BC_INTERBLOCK,n,n,n,(1,1,1))
    pressure()=(γ-1)*(u[cell...,5]-sum(abs2,u[cell...,2:4])/(2u[cell...,1])-
                     mhd_magnetic_energy_density(q[cell...,7:9]...))
    close_energy!()
    @test pressure()<0
    moll_hydro_kernel!(b,physical)
    close_energy!()
    @test pressure()>0
    @test isapprox(pressure(),q[donor...,5];rtol=0,atol=5e-22)
    @test q[cell...,5]==q[donor...,5]
    @test u[cell...,1]==q[cell...,1]==q[donor...,1]
    @test u[cell...,2:4]==q[cell...,1]*q[cell...,2:4]
    @test q[donor...,:]==donor_before
    @test all(iszero,u[donor...,:])
end
