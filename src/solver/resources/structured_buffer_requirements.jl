@inline structured_fv_required(;viscous=false,resistive=false,point6=false,
                                 ct_characteristic=false,ct_fofc=false) =
    viscous || resistive || point6 || ct_characteristic || ct_fofc

function structured_fv_required(config::Module)
    value(name,default) = isdefined(config,name) ? getfield(config,name) : default
    ct = Bool(value(:ct_mode,false))
    return structured_fv_required(
        viscous=Bool(value(:viscous,true)), # conservative before config is loaded
        resistive=Bool(value(:resistive,false)) && value(:equation_type,:compressible)==:MHD,
        point6=value(:structured_face_quadrature,nothing) == value(:STRUCTURED_FACE_POINT6,:unknown) ||
            (ct && value(:ct_primitive_recovery,nothing) == value(:CT_PRIMITIVE_POINT6,:unknown)),
        ct_characteristic=ct && value(:reconstruction,:conservative) == :eigen,
        # FOFC transport scaling writes every active face's Fv components,
        # including when physical diffusion is disabled and Fv remains zero.
        ct_fofc=ct && Bool(value(:ct_first_order_flux_correction,false)),
    )
end

function structured_fv_dimensions(nx,ny,nz,ncons,tangential_padding,required::Bool)
    required || return ((1,1,1,1),(1,1,1,1),(1,1,1,1))
    g = tangential_padding
    return ((nx+1,ny+g,nz+g,ncons),(nx+g,ny+1,nz+g,ncons),
            (nx+g,ny+g,nz+1,ncons))
end
