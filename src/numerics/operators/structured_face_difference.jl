@inline function _structured_face_flux_difference(Fx, Fy, Fz, i, j, k, n)
    offset = STRUCTURED_FLUX_TANGENTIAL_HALO
    @inbounds return (
        Fx[i,j+offset,k+offset,n] - Fx[i+1,j+offset,k+offset,n] +
        Fy[i+offset,j,k+offset,n] - Fy[i+offset,j+1,k+offset,n] +
        Fz[i+offset,j+offset,k,n] - Fz[i+offset,j+offset,k+1,n]
    )
end
