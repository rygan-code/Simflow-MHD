struct RMHDPlanarWave{T<:AbstractFloat}
    line::RMHDPeriodicWave{T}
    origin::SVector{2,T}
    cycles_per_length::SVector{2,T}
    normal::SVector{2,T}
    kind::Symbol
    lengths::SVector{2,T}
    param1::T
    param2::T
    param3::T
end

RMHDPlanarWave(line::RMHDPeriodicWave{T},origin::SVector{2,T},cycles_per_length::SVector{2,T},
    normal::SVector{2,T}) where {T<:AbstractFloat} =
    RMHDPlanarWave{T}(line,origin,cycles_per_length,normal,:alfven,SVector{2,T}(one(T),one(T)),
        zero(T),zero(T),zero(T))

function rmhd_planar_wave(config,model::RelativisticHydro.GammaLawRMHD{T}) where {T}
    parameters=Simflow.rmhd_case_parameter_values(config)
    lower = SVector{2,T}(config.mesh.lower[1:2])
    lengths = SVector{2,T}(config.mesh.upper[1:2])-lower
    init = config.initializer
    if init == "RMHDPlanarAlfven"
        base = rmhd_periodic_wave(config,model)
        modes = SVector{2,T}(parameters[:rmhd_planar_modes])
        frequencies = modes./lengths
        magnitude = hypot(frequencies...)
        isfinite(magnitude) && magnitude > 0 && isfinite(inv(magnitude)) ||
            throw(ArgumentError("planar RMHD wavelength is outside the selected precision"))
        line = RMHDPeriodicWave(base.density,base.pressure,base.longitudinal_field,base.amplitude,
            base.speed,zero(T),inv(magnitude))
        return RMHDPlanarWave{T}(line,lower,frequencies,frequencies/magnitude,:alfven,lengths,
            zero(T),zero(T),zero(T))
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
    return RMHDPlanarWave{T}(line,lower,SVector{2,T}(zero(T),zero(T)),SVector{2,T}(one(T),zero(T)),
        kind,lengths,p1,p2,p3)
end

_rmhd_base_wave(wave::RMHDPlanarWave) = wave.line
_rmhd_wave_dimension(::RMHDPlanarWave) = 2

function rmhd_wave_primitive(wave::RMHDPlanarWave{T},coordinate::SVector{2,T},time::T) where {T}
    line = wave.line
    if wave.kind === :blast
        cx,cy = wave.origin + wave.lengths/T(2)
        r = hypot(coordinate[1]-cx,coordinate[2]-cy)
        inside = r <= wave.param1
        rho = inside ? wave.param3 : line.density
        p = inside ? wave.param2 : line.pressure
        return SVector{8,T}(rho,zero(T),zero(T),zero(T),p,line.longitudinal_field,zero(T),zero(T))
    elseif wave.kind === :rotor
        cx,cy = wave.origin + wave.lengths/T(2)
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
    elseif wave.kind === :custom
        return SVector{8,T}(line.density,zero(T),zero(T),zero(T),line.pressure,line.longitudinal_field,zero(T),zero(T))
    end
    cycles = sum(wave.cycles_per_length.*(coordinate-wave.origin))
    q = rmhd_wave_primitive(wave.line,cycles*wave.line.length,time)
    nx,ny = wave.normal
    return SVector{8,T}(q[1],nx*q[2]-ny*q[3],ny*q[2]+nx*q[3],q[4],q[5],
        nx*q[6]-ny*q[7],ny*q[6]+nx*q[7],q[8])
end

function rmhd_planar_alfven_face_flux(wave::RMHDPlanarWave{T},dimensions,spacing,time::T;
    owned=(1:dimensions[1],1:dimensions[2]),full_faces::Bool=false) where {T}
    nx,ny,_ = dimensions
    dx,dy,dz = spacing
    x,y = owned
    if wave.kind === :blast || wave.kind === :rotor
        fx = full_faces ? (length(x)+1,length(y)) : (length(x),length(y))
        fy = full_faces ? (length(x),length(y)+1) : (length(x),length(y))
        fz = (length(x),length(y))
        bx = wave.line.longitudinal_field
        return (fill(bx*dy*dz,fx...),zeros(T,fy...),zeros(T,fz...))
    elseif wave.kind === :orszag_tang
        b0 = wave.line.longitudinal_field
        lx,ly = wave.lengths
        nx_l,ny_l = length(x),length(y)
        _az(i,j) = b0*(ly*cos(T(2)*T(pi)*(T(j-1)*dy)/ly) +
            T(0.5)*lx*cos(T(4)*T(pi)*(T(i-1)*dx)/lx))/(T(2)*T(pi))
        fx = full_faces ? (nx_l+1) : nx_l
        fy = full_faces ? (ny_l+1) : ny_l
        pot = [_az(first(x)+ii-1, first(y)+jj-1)*dz for ii in 1:(nx_l+1), jj in 1:(ny_l+1)]
        phi_x = [pot[ii,jj+1]-pot[ii,jj] for ii in 1:fx, jj in 1:ny_l]
        phi_y = [-(pot[ii+1,jj]-pot[ii,jj]) for ii in 1:nx_l, jj in 1:fy]
        phi_z = zeros(T,nx_l,ny_l)
        return (phi_x,phi_y,phi_z)
    end
    kx,ky = wave.cycles_per_length
    line = wave.line
    amplitude = -line.amplitude*line.longitudinal_field*line.length/T(2pi)
    phase_time = line.speed*time/line.length
    potential(i,j)=amplitude*sinpi(T(2)*((i-1)*dx*kx+(j-1)*dy*ky-phase_time))
    mean_field=line.longitudinal_field*wave.normal
    if !full_faces && owned==(1:nx,1:ny)
        flux=RelativisticHydro.ct_fluxes_from_potential([potential(i,j) for i in x,j in y];dx,dy,mean_field)
        phi_z = [dx*dy*line.amplitude*line.longitudinal_field*sinc(dx*kx)*sinc(dy*ky)*
            sinpi(T(2)*((T(i)-T(.5))*dx*kx+(T(j)-T(.5))*dy*ky-phase_time)) for i in x,j in y]
        return (dz*flux.x_flux,dz*flux.y_flux,phi_z)
    end
    fx_n = full_faces ? (length(x)+1) : length(x)
    fy_n = full_faces ? (length(y)+1) : length(y)
    phi_x = [dz*(mean_field[1]*dy - ct_stokes_update_i(zero(T),zero(T),zero(T),
        potential(i,j),potential(i,j+1),one(T))) for i in (first(x)):(first(x)+fx_n-1), j in y]
    phi_y = [dz*(mean_field[2]*dx - ct_stokes_update_j(zero(T),zero(T),zero(T),
        potential(i,j),potential(i+1,j),one(T))) for i in x, j in (first(y)):(first(y)+fy_n-1)]
    # Preserve discrete periodic endpoint identity when requested on canonical periodic Alfven
    phi_z = [dx*dy*line.amplitude*line.longitudinal_field*sinc(dx*kx)*sinc(dy*ky)*
        sinpi(T(2)*((T(i)-T(.5))*dx*kx+(T(j)-T(.5))*dy*ky-phase_time)) for i in x,j in y]
    return (phi_x,phi_y,phi_z)
end

function _rmhd_planar_cell_means(model,wave::RMHDPlanarWave{T},spacing,x,y) where {T}
    dx,dy,_=spacing
    means=Array{T}(undef,length(x),length(y),5)
    quad = (wave.kind === :alfven || wave.kind === :orszag_tang) ? _RMHD_INIT_GL8 :
        ((-0.8611363115940526,0.34785484513745385),(-0.33998104358485626,0.6521451548625461),
         (0.33998104358485626,0.6521451548625461),(0.8611363115940526,0.34785484513745385))
    for (local_j,j) in enumerate(y), (local_i,i) in enumerate(x)
        mean = zero(SVector{8,T})
        for (xq,wx) in quad, (yq,wy) in quad
            coordinate = wave.origin+SVector((T(i)-T(.5)+T(xq)/T(2))*dx,(T(j)-T(.5)+T(yq)/T(2))*dy)
            q = rmhd_wave_primitive(wave,coordinate,zero(T))
            mean += (T(wx)*T(wy)/T(4))*RelativisticHydro.primitive_to_conservative(model,q)
        end
        means[local_i,local_j,:] .= mean[1:5]
    end
    return means
end

function _rmhd_initialize_planar!(run;boundary=nothing)
    T=eltype(run.state.U)
    nx,ny,_=run.geometry.dimensions
    wave=run.wave
    means=_rmhd_planar_cell_means(run.model,wave,run.spacing,1:nx,1:ny)
    full_faces = boundary !== nothing && !all(boundary.periodic[1:2])
    fluxes = rmhd_planar_alfven_face_flux(wave,run.geometry.dimensions,run.spacing,zero(T);full_faces)
    run.services.initial_recovery_iterations = _install_rmhd_planar_initial!(run.state,run.geometry,run.model,means,fluxes;
        boundary)
    _rmhd_copy_stage!(run.workspace.base,run.state)
    _rmhd_copy_stage!(run.workspace.candidate,run.state)
    run.initial_integral = rmhd_configured_integral(run.state,run.geometry)
    return run
end
