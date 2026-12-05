using Test
const BC_INTERBLOCK=0
const BC_ZERO_GRADIENT=11
include(joinpath(@__DIR__,"parallel_boundary.jl"))
@testset "Physical faces exclude block and MPI interfaces" begin
    bc=Dict((0,f)=>11 for f in 1:6);bc[(0,4)]=0
    rs=(Block_Nprocs=[(2,1,1)],face_bc=bc)
    @test moll_physical_faces((id=0,rx=0,ry=0,rz=0),rs)==(true,false,true,false,true,true)
    @test moll_physical_faces((id=0,rx=1,ry=0,rz=0),rs)==(false,true,true,false,true,true)
    # An exchanged halo must remain unchanged on a nonphysical side,
    # while the opposite true boundary is still reflected.
    for i in 1:20
        @test moll_mirror_cell(i,12,4,false,false)==i
        @test moll_mirror_face(i,12,4,false,false)==i
    end
    @test moll_mirror_cell(1,12,4,true,false)==8
    @test moll_mirror_cell(20,12,4,true,false)==20
    @test moll_mirror_face(3,12,4,true,false)==7
end
