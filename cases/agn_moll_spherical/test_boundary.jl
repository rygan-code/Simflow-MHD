using Test, StaticArrays, LinearAlgebra
const NG=4
include(joinpath(@__DIR__,"boundary.jl"))
@testset "Moll mirror and solenoidal ghost boundary" begin
    n=8; m=n+2NG
    @test [mirror_cell(i,n,NG) for i in 1:4]==[8,7,6,5]
    @test [mirror_cell(i,n,NG) for i in 13:16]==[12,11,10,9]
    @test mirror_face(4,n,NG)==6
    fs=[zeros(m+1,m+1,m+1) for _ in 1:3]
    for k in 1:m+1,j in 1:m+1,i in 1:m+1
        fs[1][i,j,k]=0.1i+0.2j; fs[2][i,j,k]=-0.1j+0.03k; fs[3][i,j,k]=0.7
    end
    before=deepcopy(fs); ar=ones(m+1,m+1,m+1)
    b=(Nx=n,Ny=n,Nz=n,Bx_face=fs[1],By_face=fs[2],Bz_face=fs[3],Areai=ar,Areaj=ar,Areak=ar)
    mirror_solenoidal_faces!(b)
    for d in 1:3
        ran=ntuple(a->NG+1:NG+n+(a==d),3)
        @test fs[d][ran...]==before[d][ran...]
    end
    maxdiv=maximum(abs(fs[1][i+1,j,k]-fs[1][i,j,k]+fs[2][i,j+1,k]-fs[2][i,j,k]+fs[3][i,j,k+1]-fs[3][i,j,k]) for i in 1:m,j in 1:m,k in 1:m)
    @test maxdiv<1e-12
    er,et,ep=spherical_basis(0.2,5.,0.3)
    @test norm(er)≈1
    @test abs(dot(er,et))<1e-14
    @test cross(er,et)≈ep
end
