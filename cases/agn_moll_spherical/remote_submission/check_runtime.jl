using TOML
base="/data/user/yuchangping/tmp_runs/moll_gpu_20260909"
a=TOML.parsefile(joinpath(base,"depot/packages/CUDA_Runtime_jll/349OH/Artifacts.toml"))["CUDA_Runtime"]
for x in a
    get(x,"arch","")=="x86_64" && get(x,"os","")=="linux" || continue
    h=x["git-tree-sha1"]
    println(x["cuda"]," ",h," cached=",isdir(joinpath("/data/user/yuchangping/.julia/artifacts",h)))
end
