using HDF5
for (label, path) in [("FINE(plt-500)","PLT/plt-500-b5.h5"),("COARSE(plt-1000)","PLT/plt-1000-b5.h5")]
  f = h5open(path,"r"); rho = read(f["rho"]); p = read(f["p"]); close(f)
  println(label, " b5: shape=", size(rho),
          " rho[min=", round(minimum(rho),digits=6), ",max=", round(maximum(rho),digits=6), ",mean=", round(sum(rho)/length(rho),digits=6), "]",
          " p[min=", round(minimum(p),digits=3), ",max=", round(maximum(p),digits=3), ",mean=", round(sum(p)/length(p),digits=3), "]")
end
for (label,dir) in [("COARSE","MESH_LEN15_COARSE"),("FINE","MESH_LEN15")]
  f = h5open(dir*"/mesh_b0.h5","r"); x=read(f["x"]); close(f)
  println(label, " b0: Nx=", size(x,1), " dx=", round(x[2,1,1]-x[1,1,1],digits=5), " Lx=", round(x[end,1,1]-x[1,1,1],digits=3))
  # also check the cross-section: Ny, Nz, and the wall spacing
  fc = h5open(dir*"/block_connectivity.h5","r"); println("  Ny_b=", read(fc["Ny_b"]), " Nz_b=", read(fc["Nz_b"])); close(fc)
end
