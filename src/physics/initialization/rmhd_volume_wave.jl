import LinearAlgebra: cross, dot

const _RMHD_INIT_GL4=(
    (-0.8611363115940526,0.34785484513745385),(-0.33998104358485626,0.6521451548625461),
    (0.33998104358485626,0.6521451548625461),(0.8611363115940526,0.34785484513745385),
)

struct RMHDVolumeWave{T<:AbstractFloat}
    line::RMHDPeriodicWave{T}
    cycles_per_length::SVector{3,T}
    normal::SVector{3,T}
    tangent::SVector{3,T}
    binormal::SVector{3,T}
    kind::Symbol
    origin::SVector{3,T}
    lengths::SVector{3,T}
    param1::T
    param2::T
    param3::T
end

RMHDVolumeWave(line::RMHDPeriodicWave{T},cycles_per_length::SVector{3,T},normal::SVector{3,T},
    tangent::SVector{3,T},binormal::SVector{3,T}) where {T<:AbstractFloat} =
    RMHDVolumeWave{T}(line,cycles_per_length,normal,tangent,binormal,:alfven,
        zero(SVector{3,T}),SVector{3,T}(one(T),one(T),one(T)),zero(T),zero(T),zero(T))

function rmhd_volume_wave(config,model::RelativisticHydro.GammaLawRMHD{T}) where {T}
    parameters = Simflow.rmhd_case_parameter_values(config)
    lower = SVector{3,T}(config.mesh.lower)
    lengths = SVector{3,T}(config.mesh.upper)-lower
    init = config.initializer
    if init == "RMHDVolumeAlfven"
        base = rmhd_periodic_wave(config,model)
        modes = SVector{3,T}(parameters[:rmhd_volume_modes])
        frequencies = modes./lengths
        magnitude = hypot(frequencies...)
        isfinite(magnitude) && magnitude > 0 && isfinite(inv(magnitude)) ||
            throw(ArgumentError("volume RMHD wavelength is outside the selected precision"))
        normal = frequencies/magnitude
        axis = argmin(abs.(normal))
        anchor = SVector{3,T}(ntuple(d -> T(d==axis),3))
        tangent = anchor-normal*dot(anchor,normal)
        tangent /= hypot(tangent...)
        binormal = cross(normal,tangent)
        line = RMHDPeriodicWave(base.density,base.pressure,base.longitudinal_field,base.amplitude,
            base.speed,zero(T),inv(magnitude))
        return RMHDVolumeWave{T}(line,frequencies,normal,tangent,binormal,:alfven,
            lower,lengths,zero(T),zero(T),zero(T))
    end
    density = T(parameters[:rmhd_density])
    pressure = T(parameters[:rmhd_pressure])
    bx = T(parameters[:rmhd_bx])
    kind = init == "RMHDBlast" ? :blast :
        init == "RMHDRotor" ? :rotor :
        init == "RMHDOrszagTang" ? :orszag_tang : :custom
    line = RMHDPeriodicWave{T}(density,pressure,bx,zero(T),zero(T),lower[1],lengths[1],
        kind,zero(SVector{8,T}),zero(SVector{8,T}))
    p1,p2,p3 = if kind === :blast
        (T(parameters[:rmhd_blast_radius]),T(parameters[:rmhd_blast_pressure]),T(parameters[:rmhd_blast_density]))
    elseif kind === :rotor
        (T(parameters[:rmhd_rotor_radius]),T(parameters[:rmhd_rotor_v0]),T(parameters[:rmhd_rotor_density]))
    elseif kind === :orszag_tang
        (T(parameters[:rmhd_orszag_v0]),zero(T),zero(T))
    else
        (zero(T),zero(T),zero(T))
    end
    return RMHDVolumeWave{T}(line,SVector{3,T}(zero(T),zero(T),zero(T)),
        SVector{3,T}(one(T),zero(T),zero(T)),SVector{3,T}(zero(T),one(T),zero(T)),SVector{3,T}(zero(T),zero(T),one(T)),
        kind,lower,lengths,p1,p2,p3)
end

_rmhd_base_wave(wave::RMHDVolumeWave) = wave.line
_rmhd_wave_dimension(::RMHDVolumeWave) = 3

function _rmhd_volume_primitive(wave::RMHDVolumeWave{T},coordinate::SVector{3,T}) where {T}
    line = wave.line
    if wave.kind === :blast
        center = wave.origin + wave.lengths/T(2)
        d = coordinate - center
        r = sqrt(sum(abs2,d))
        inside = r <= wave.param1
        rho = inside ? wave.param3 : line.density
        p = inside ? wave.param2 : line.pressure
        return SVector{8,T}(rho,zero(T),zero(T),zero(T),p,line.longitudinal_field,zero(T),zero(T))
    elseif wave.kind === :rotor
        cx = wave.origin[1] + wave.lengths[1]/T(2)
        cy = wave.origin[2] + wave.lengths[2]/T(2)
        dx,dy = coordinate[1]-cx,coordinate[2]-cy
        r = hypot(dx,dy)
        r0 = wave.param1
        r1 = r0 + T(0.15)*r0
        v0 = wave.param2
        f = r <= r0 ? one(T) : r >= r1 ? zero(T) : (r1-r)/(r1-r0)
        rho = line.density + f*(wave.param3-line.density)
        vx,vy = if r <= r0
            (-v0*dy/r0, v0*dx/r0)
        elseif r < r1
            (-f*v0*dy/r, f*v0*dx/r)
        else
            (zero(T), zero(T))
        end
        return SVector{8,T}(rho,vx,vy,zero(T),line.pressure,line.longitudinal_field,zero(T),zero(T))
    elseif wave.kind === :orszag_tang
        tx = T(2)*T(pi)*(coordinate[1]-wave.origin[1])/wave.lengths[1]
        ty = T(2)*T(pi)*(coordinate[2]-wave.origin[2])/wave.lengths[2]
        v0 = wave.param1
        b0 = line.longitudinal_field
        return SVector{8,T}(line.density,-v0*sin(ty),v0*sin(tx),zero(T),
            line.pressure,-b0*sin(ty),b0*sin(T(2)*tx),zero(T))
    end
    return SVector{8,T}(line.density,zero(T),zero(T),zero(T),line.pressure,line.longitudinal_field,zero(T),zero(T))
end

function rmhd_volume_alfven_face_flux(wave::RMHDVolumeWave{T},cells,spacing,time::T;
    owned=map(n -> 1:n,cells),full_faces::Bool=false) where {T}
    local_cells = map(length,owned)
    dx,dy,dz = spacing
    volume = prod(spacing)
    if wave.kind === :blast || wave.kind === :rotor
        bx = wave.line.longitudinal_field
        return ntuple(3) do a
            ext = full_faces ? ntuple(d -> local_cells[d]+Int(d==a),3) : local_cells
            a == 1 ? fill(bx*(volume/dx),ext...) : zeros(T,ext...)
        end
    elseif wave.kind === :orszag_tang
        b0 = wave.line.longitudinal_field
        lx,ly,_ = wave.lengths
        ox,oy,_ = owned
        _az(i,j) = b0*(ly*cos(T(2)*T(pi)*(T(j-1)*dy)/ly) +
            T(0.5)*lx*cos(T(4)*T(pi)*(T(i-1)*dx)/lx))/(T(2)*T(pi))
        pot = [_az(first(ox)+ii-1,first(oy)+jj-1)*dz for ii in 1:(local_cells[1]+1), jj in 1:(local_cells[2]+1)]
        nx_f = full_faces ? (local_cells[1]+1) : local_cells[1]
        ny_f = full_faces ? (local_cells[2]+1) : local_cells[2]
        nz_f = full_faces ? (local_cells[3]+1) : local_cells[3]
        phi_x = [pot[i,j+1]-pot[i,j] for i in 1:nx_f, j in 1:local_cells[2], k in 1:local_cells[3]]
        phi_y = [-(pot[i+1,j]-pot[i,j]) for i in 1:local_cells[1], j in 1:ny_f, k in 1:local_cells[3]]
        phi_z = zeros(T,local_cells[1],local_cells[2],nz_f)
        return (phi_x,phi_y,phi_z)
    end
    line = wave.line
    cycles = wave.cycles_per_length.*SVector{3,T}(spacing)
    phase_time = line.speed*time/line.length
    full_domain = !full_faces && owned == map(n -> 1:n,cells)
    offset = map(range -> first(range)-1,owned)
    # The local curl needs the canonical positive edge in each transverse
    # direction, including when that edge wraps through a periodic seam.
    edge_cells = full_domain ? cells : map(n -> n+1,local_cells)
    next_edge(i,axis) = full_domain ? _rmhd_volume_neighbor(i,axis,1,cells) :
        i+CartesianIndex(ntuple(d -> Int(d==axis),3))
    potential = ntuple(3) do a
        # Integrate the vector potential along each canonical edge. Its
        # oriented discrete curl gives periodic area flux without projection.
        scale = -line.amplitude*line.longitudinal_field*line.length*spacing[a]*sinc(cycles[a])/T(2pi)
        [begin
            phase = T(2)*(sum(T(mod1(i[d]+offset[d],cells[d])-1)*cycles[d] for d in 1:3)+
                cycles[a]/T(2)-phase_time)
            scale*(wave.binormal[a]*sinpi(phase)+wave.tangent[a]*cospi(phase))
        end for i in CartesianIndices(edge_cells)]
    end
    return ntuple(3) do a
        j,k = mod1(a+1,3),mod1(a+2,3)
        mean = line.longitudinal_field*wave.normal[a]*(volume/spacing[a])
        fcells = full_faces ? ntuple(d -> local_cells[d]+Int(d==a),3) : local_cells
        [mean+((potential[k][next_edge(i,j)]-potential[k][i])-
            (potential[j][next_edge(i,k)]-potential[j][i])) for i in CartesianIndices(fcells)]
    end
end

function _rmhd_volume_cell_means(model,wave::RMHDVolumeWave{T},spacing,owned) where {T}
    cells = map(length,owned)
    offset = map(range -> first(range)-1,owned)
    means = Array{T}(undef,cells...,5)
    if wave.kind !== :alfven
        dx,dy,dz = spacing
        for cell in CartesianIndices(cells)
            mean = zero(SVector{8,T})
            i0,j0,k0 = cell[1]+offset[1],cell[2]+offset[2],cell[3]+offset[3]
            for (zq,wz) in _RMHD_INIT_GL4, (yq,wy) in _RMHD_INIT_GL4, (xq,wx) in _RMHD_INIT_GL4
                coordinate = wave.origin+SVector((T(i0)-T(.5)+T(xq)/T(2))*dx,
                    (T(j0)-T(.5)+T(yq)/T(2))*dy,(T(k0)-T(.5)+T(zq)/T(2))*dz)
                q = _rmhd_volume_primitive(wave,coordinate)
                mean += (T(wx)*T(wy)*T(wz)/T(8))*RelativisticHydro.primitive_to_conservative(model,q)
            end
            means[cell,:] .= mean[1:5]
        end
        return means
    end
    line = wave.line
    cycles = wave.cycles_per_length.*SVector{3,T}(spacing)
    filter = prod(sinc,cycles)
    parallel_momentum = line.speed*(line.amplitude*line.longitudinal_field)^2*wave.normal
    for i in CartesianIndices(cells)
        x = sum((T(i[d]+offset[d])-T(.5))*cycles[d] for d in 1:3)*line.length
        q = rmhd_wave_primitive(line,x,zero(T))
        v = q[2]*wave.normal+q[3]*wave.tangent+q[4]*wave.binormal
        b = q[6]*wave.normal+q[7]*wave.tangent+q[8]*wave.binormal
        u = RelativisticHydro.primitive_to_conservative(model,SVector(q[1],v...,q[5],b...))
        # Circular polarization makes D, tau and parallel momentum constant.
        # Only the transverse momentum varies, as a single Fourier harmonic.
        momentum = parallel_momentum+filter*(SVector(u[2],u[3],u[4])-parallel_momentum)
        means[i,:] .= (u[1],momentum...,u[5])
    end
    return means
end

function _rmhd_initialize_volume!(run;boundary=nothing)
    T = eltype(run.state.U)
    cells = run.geometry.dimensions
    means = _rmhd_volume_cell_means(run.model,run.wave,run.spacing,map(n -> 1:n,cells))
    full_faces = boundary !== nothing && !all(boundary.periodic)
    fluxes = rmhd_volume_alfven_face_flux(run.wave,cells,run.spacing,zero(T);full_faces)
    _rmhd_validate_volume_initial(means,fluxes,cells)
    run.services.initial_recovery_iterations = _install_rmhd_volume_initial!(run.state,run.geometry,run.model,means,fluxes;
        boundary)
    _rmhd_copy_stage!(run.workspace.base,run.state)
    _rmhd_copy_stage!(run.workspace.candidate,run.state)
    run.initial_integral = rmhd_configured_integral(run.state,run.geometry)
    return run
end
