# Case-owned CPU boundary operators. Logical axes are (r,theta,phi).
mirror_cell(i,n,ng)=i<=ng ? 2ng+1-i : i>ng+n ? 2(ng+n)+1-i : i
mirror_face(i,n,ng)=i<ng+1 ? 2(ng+1)-i : i>ng+n+1 ? 2(ng+n+1)-i : i
function spherical_basis(x,y,z)
    # The physical jet axis is +y. Use the spherical basis whose polar
    # direction is +y; the former h=hypot(x,y) formula was a +z-axis basis.
    r=sqrt(x*x+y*y+z*z); R=hypot(x,z)
    er=SVector(x/r,y/r,z/r)
    if R > zero(R)
        et=SVector(y*x/(r*R),-R/r,y*z/(r*R))
        ep=SVector(z/R,zero(x),-x/R)
    else
        # The azimuth is undefined on the axis. A fixed orthonormal pair
        # keeps ghost reflection finite and deterministic at the pole.
        et=SVector(one(x),zero(x),zero(x))
        ep=SVector(zero(x),zero(x),-one(x))
    end
    return er,et,ep
end
function mirror_open_hydro!(b; physical=ntuple(_->true,6))
    ns=(b.Nx,b.Ny,b.Nz)
    for k in 1:ns[3]+2NG,j in 1:ns[2]+2NG,i in 1:ns[1]+2NG
        ids=(i,j,k); src=ntuple(d->mirror_cell(ids[d],ns[d],NG),3)
        ids==src && continue
        x,y,z=structured_cell_center_coordinates(b.x,b.y,b.z,ids...)
        xs,ys,zs=structured_cell_center_coordinates(b.x,b.y,b.z,src...)
        bt=spherical_basis(x,y,z); bs=spherical_basis(xs,ys,zs)
        vs=SVector(b.Q[src...,2],b.Q[src...,3],b.Q[src...,4])
        v=sum(dot(vs,bs[d])*bt[d] for d in 1:3)
        rho=b.Q[src...,1]; p=b.Q[src...,5]
        if i<=NG && physical[1]
            rho,p=atmosphere(x,y,z)
            om=MOLL["rotating"] ? OMEGA*moll_inner_rotation_weight(hypot(x,z)) : 0.
            v=SVector(om*z,0.,-om*x)
        end
        b.Q[ids...,1]=rho
        for d in 1:3; b.Q[ids...,d+1]=v[d]; b.U[ids...,d+1]=rho*v[d]; end
        b.Q[ids...,5]=p; b.Q[ids...,6]=p/(rho*Rg); b.U[ids...,1]=rho
        b.U[ids...,5]=mhd_energy_density_from_primitive(rho,v...,p,b.Q[ids...,7],b.Q[ids...,8],b.Q[ids...,9],γ)
    end
end
function mirror_solenoidal_faces!(b)
    ns=(b.Nx,b.Ny,b.Nz); fs=(b.Bx_face,b.By_face,b.Bz_face); ars=(b.Areai,b.Areaj,b.Areak)
    # Even extension of face-normal field components in the spherical chart.
    # Interior and physical boundary face fluxes remain unchanged.
    for d in 1:3
        for component in 1:3
            ranges=ntuple(a->a<=d ? (1:ns[a]+2NG+(a==component)) : (NG+1:NG+ns[a]+(a==component)),3)
            for I in CartesianIndices(ranges)
                ids=Tuple(I)
                src=ntuple(a->a!=d ? ids[a] : component==d ? mirror_face(ids[a],ns[a],NG) : mirror_cell(ids[a],ns[a],NG),3)
                ids==src && continue
                fs[component][ids...]=fs[component][src...]/ars[component][src...]*ars[component][ids...]
            end
        end
    # Extend one direction at a time. Solve each ghost cell's discrete flux
    # balance for its outward normal face; never overwrite the physical face.
    for side in (-1,1), layer in 1:NG
        pos=side<0 ? NG+1-layer : NG+ns[d]+layer
        ranges=ntuple(a->a==d ? (pos:pos) : a<d ? (1:ns[a]+2NG) : (NG+1:NG+ns[a]),3)
        for I in CartesianIndices(ranges)
            ids=Tuple(I)
            transverse=0.
            for a in 1:3
                a==d && continue
                hi=ntuple(q->ids[q]+(q==a),3)
                transverse+=fs[a][hi...]-fs[a][ids...]
            end
            hi=ntuple(a->ids[a]+(a==d),3)
            if side<0
                fs[d][ids...]=fs[d][hi...]+transverse
            else
                fs[d][hi...]=fs[d][ids...]-transverse
            end
        end
    end
    end
end
