using HDF5,TOML
function output_dir(log)
    line=only(filter(s->startswith(s,"MOLL_SPHERICAL_OUTPUT="),readlines(log)))
    split(line,'=';limit=2)[2]
end
a=joinpath(output_dir("cpu.log"),"PLT","plt-4-b0.h5")
b=joinpath(output_dir("gpu.log"),"PLT","plt-4-b0.h5")
report=Dict{String,Any}()
h5open(a,"r") do fa
    h5open(b,"r") do fb
        Set(keys(fa))==Set(keys(fb))||error("field mismatch")
        for name in keys(fa)
            x=read(fa[name]);y=read(fb[name])
            size(x)==size(y)||error("shape mismatch $name")
            all(isfinite,x)&&all(isfinite,y)||error("nonfinite $name")
            delta=abs.(x.-y)
            all(delta .<= 1e-12 .+ 1e-7.*abs.(x))||error("CPU/GPU field mismatch: $name max=$(maximum(delta))")
            report[name]=maximum(delta)
        end
    end
end
open("cpu_gpu_fields.toml","w") do io;TOML.print(io,report);end
println("PASS: all saved physical fields agree elementwise (rtol=1e-7, atol=1e-12)")
