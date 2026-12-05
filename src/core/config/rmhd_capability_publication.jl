# Read-only RMHD publication. Runtime method selection remains the same table;
# named evidence is never used to change numerics or auto-qualify a user case.
const _RMHD_PUBLICATION_FILE=normpath(joinpath(@__DIR__,"..","..","..","config","rmhd_1d_capabilities.toml"))
const _RMHD_PLANAR_PUBLICATION_FILE=joinpath(dirname(_RMHD_PUBLICATION_FILE),"rmhd_2d_capabilities.toml")
const _RMHD_VOLUME_PUBLICATION_FILE=joinpath(dirname(_RMHD_PUBLICATION_FILE),"rmhd_3d_capabilities.toml")
const _RMHD_MPI_PUBLICATION_FILE=joinpath(dirname(_RMHD_PUBLICATION_FILE),"rmhd_mpi_capabilities.toml")
const _RMHD_CUDA_PUBLICATION_FILE=joinpath(dirname(_RMHD_PUBLICATION_FILE),"rmhd_cuda_capabilities.toml")
const _RMHD_ROCM_PUBLICATION_FILE=joinpath(dirname(_RMHD_PUBLICATION_FILE),"rmhd_rocm_capabilities.toml")
function _validate_rmhd_publication(data)
    data["schema_version"]==1 && data["automatic_case_qualification"]===false ||
        throw(ArgumentError("invalid RMHD publication schema or automatic qualification"))
    methods=Set(String(m.name) for m in RMHD_1D_CPU_METHODS);ids=Set{String}()
    isempty(data["instances"]) && throw(ArgumentError("RMHD named evidence missing"))
    for row in data["instances"]
        row["status"]=="V" && row["method"] in methods && row["device"]=="cpu" &&
            row["world"]==1 && row["precision"]=="float64" && row["boundary"]=="periodic_all" &&
            length(row["cells"])==3 && row["cells"][2:3]==[1,1] &&
            !haskey(row,"available") || throw(ArgumentError("RMHD publication broadens actual named scope"))
        row["id"] in ids && throw(ArgumentError("duplicate RMHD instance id"));push!(ids,row["id"])
        for key in ("input_sha256","native_receipt_sha256","raw_sha256")
            occursin(r"^[0-9a-f]{64}$",row[key]) || throw(ArgumentError("missing RMHD native identity"))
        end
    end
    all(r->r["status"]=="I",data["unverified"]) || throw(ArgumentError("unverified RMHD scope promoted"))
    return data
end

function _validate_rmhd_multidimensional_publication(data,dimension,method,initializer)
    data["schema_version"]==1 && data["dimension"]==dimension && data["automatic_case_qualification"]===false ||
        throw(ArgumentError("invalid multidimensional RMHD publication schema or automatic qualification"))
    ids=Set{String}()
    isempty(data["instances"]) && throw(ArgumentError("multidimensional RMHD named evidence missing"))
    evidence_kinds=("spatial","temporal","axis_embedding","magnetized_wave","restart_full","restart_prefix","restart_continuation")
    for row in data["instances"]
        cells=row["cells"]
        row["status"]=="V" && row["method"]==String(method.name) && row["device"]=="cpu" &&
            row["world"]==1 && row["precision"]=="float64" && row["boundary"]=="periodic_all" &&
            length(cells)==3 && all(>=(2),cells[1:dimension]) && all(==(1),cells[dimension+1:end]) &&
            row["initializer"]==initializer && !haskey(row,"available") &&
            (row["evidence_kind"] in evidence_kinds || dimension==3 && row["evidence_kind"]=="rotation") ||
            throw(ArgumentError("multidimensional RMHD publication broadens actual named scope"))
        row["id"] in ids && throw(ArgumentError("duplicate multidimensional RMHD instance id"));push!(ids,row["id"])
        for key in ("input_sha256","native_receipt_sha256","raw_sha256","source_inventory_sha256")
            occursin(r"^[0-9a-f]{64}$",row[key]) || throw(ArgumentError("missing multidimensional RMHD native identity"))
        end
    end
    all(row->row["status"] in ("I","P","N"),data["unverified"]) ||
        throw(ArgumentError("unverified multidimensional RMHD scope promoted"))
    return data
end

_validate_rmhd_planar_publication(data) =
    _validate_rmhd_multidimensional_publication(data,2,RMHD_2D_CPU_METHOD,"RMHDPlanarAlfven")
_validate_rmhd_volume_publication(data) =
    _validate_rmhd_multidimensional_publication(data,3,RMHD_3D_CPU_METHOD,"RMHDVolumeAlfven")

_rmhd_named_rank_grid(grid,cells) = length(grid)==3 && all(a -> 1<=grid[a]<=cells[a],1:3)

function _rmhd_named_mpi_layout(row,cells,world)
    if row["mesh_blocks"]==1
        grid=row["rank_grid"]
        return _rmhd_named_rank_grid(grid,cells) && prod(grid)==world
    end
    grid,layouts=get(row,"block_grid",Int[]),get(row,"block_rank_grids",Vector{Int}[])
    _rmhd_named_rank_grid(grid,cells) && length(layouts)==prod(grid)==row["mesh_blocks"] || return false
    for (coordinate,layout) in zip(CartesianIndices(Tuple(grid)),layouts)
        _rmhd_named_rank_grid(layout,_rmhd_block_cells(cells,grid,coordinate)) || return false
    end
    return sum(prod,layouts)==world && get(row,"rank_blocks",Int[])==vcat([fill(i,prod(g)) for (i,g) in enumerate(layouts)]...)
end

function _validate_rmhd_mpi_publication(data)
    data["schema_version"]==1 && data["transport"]=="mpi_host" && data["automatic_case_qualification"]===false ||
        throw(ArgumentError("invalid MPI RMHD publication schema or qualification"))
    ids=Set{String}()
    hashes=("input_sha256","services_sha256","native_receipt_sha256","source_inventory_sha256","checkpoint_manifest_sha256")
    valid_hash(s)=occursin(r"^[0-9a-f]{64}$",s)
    methods=(RMHD_1D_CPU_METHODS[2],RMHD_2D_CPU_METHOD,RMHD_3D_CPU_METHOD)
    initializers=("RMHDAlfven","RMHDPlanarAlfven","RMHDVolumeAlfven")
    kinds=Set(("continuous","alternate_partition","restart_prefix","restart_continuation"))
    for row in data["instances"]
        dimension=row["dimension"]
        dimension in (1,2,3) || throw(ArgumentError("invalid MPI RMHD evidence dimension"))
        cells,world=row["cells"],row["world"]
        row["status"]=="V" && row["method"]==String(methods[dimension].name) && row["device"]=="cpu" &&
            row["transport"]=="mpi_host" && row["boundary"]=="periodic_all" && row["precision"]=="float64" &&
            world>1 && length(cells)==3 && _rmhd_named_mpi_layout(row,cells,world) &&
            all(>=(2),cells[1:dimension]) && all(==(1),cells[dimension+1:end]) &&
            sort(row["rank_map"])==collect(0:world-1) && row["evidence_kind"] in kinds &&
            row["initializer"]==initializers[dimension] && !haskey(row,"available") ||
            throw(ArgumentError("MPI RMHD publication broadens actual named scope"))
        row["id"] in ids && throw(ArgumentError("duplicate MPI RMHD instance id"));push!(ids,row["id"])
        all(k -> valid_hash(row[k]),hashes) && length(row["raw_files"])==length(row["raw_sha256"])==world &&
            all(valid_hash,row["raw_sha256"]) || throw(ArgumentError("missing MPI RMHD native identity"))
    end
    for dimension in (1,2,3)
        rows=filter(row -> row["dimension"]==dimension && row["mesh_blocks"]==1,data["instances"])
        length(rows)==length(kinds) && Set(row["evidence_kind"] for row in rows)==kinds ||
            throw(ArgumentError("incomplete named MPI RMHD evidence"))
    end
    all(row -> row["status"]=="I",data["unverified"]) || throw(ArgumentError("unverified MPI RMHD scope promoted"))
    return data
end

function _validate_rmhd_cuda_publication(data)
    data["schema_version"]==1 && data["device"]=="cuda" && data["automatic_case_qualification"]===false ||
        throw(ArgumentError("invalid CUDA RMHD publication schema"))
    methods=(RMHD_1D_CPU_METHODS[2],RMHD_2D_CPU_METHOD,RMHD_3D_CPU_METHOD)
    ids=Set{String}()
    isempty(data["instances"]) && throw(ArgumentError("CUDA RMHD native instances missing"))
    valid_hash(value)=occursin(r"^[0-9a-f]{64}$",value)
    for row in data["instances"]
        dimension=row["dimension"]
        dimension in (1,2,3) || throw(ArgumentError("invalid CUDA RMHD dimension"))
        cells,world=row["cells"],row["world"]
        initializers=dimension==1 ? ("RMHDAlfven","RMHDContact","RMHDRiemann","RMHDUniform") :
            dimension==2 ? ("RMHDPlanarAlfven",) : ("RMHDVolumeAlfven",)
        row["status"]=="V" && row["device"]=="cuda" && row["precision"]=="float64" &&
            row["boundary"]=="periodic_all" && row["method"]==String(methods[dimension].name) &&
            length(cells)==3 && all(>=(2),cells[1:dimension]) && all(==(1),cells[dimension+1:end]) &&
            row["initializer"] in initializers && row["accepted_steps"]>0 && row["accepted_time"]>0 && !haskey(row,"available") ||
            throw(ArgumentError("CUDA RMHD instance broadens its native evidence"))
        transport=row["transport"]
        (world==1 && transport=="serial" || world==2 && transport in ("host_staged","gpu_aware") &&
            get(row,"rank_grid",Int[])==[2,1,1] && length(unique(row["physical_devices"]))==world &&
            sort(row["rank_map"])==collect(0:world-1)) ||
            throw(ArgumentError("invalid CUDA RMHD transport or physical device layout"))
        transport!="gpu_aware" || get(row,"native_has_cuda",false)===true &&
            get(row,"capability_override",true)===false || throw(ArgumentError("CUDA-aware evidence lacks native capability"))
        row["id"] in ids && throw(ArgumentError("duplicate CUDA RMHD instance"))
        push!(ids,row["id"])
        all(valid_hash(row[key]) for key in ("input_sha256","source_inventory_sha256")) ||
            throw(ArgumentError("missing CUDA RMHD input or source identity"))
        for (paths,hashes) in (("raw_files","raw_sha256"),("native_receipts","native_receipt_sha256"),
                              ("process_receipts","process_receipt_sha256"))
            length(row[paths])==length(row[hashes])==world && all(valid_hash,row[hashes]) ||
                throw(ArgumentError("missing CUDA RMHD rank evidence"))
        end
    end
    all(row -> row["status"] in ("I","P","N"),data["unverified"]) ||
        throw(ArgumentError("unverified CUDA RMHD scope promoted"))
    return data
end

function _validate_rmhd_rocm_publication(data)
    data["schema_version"]==1 && data["device"]=="rocm" && data["automatic_case_qualification"]===false ||
        throw(ArgumentError("invalid ROCm RMHD publication schema"))
    methods=(RMHD_1D_CPU_METHODS[2],RMHD_2D_CPU_METHOD,RMHD_3D_CPU_METHOD)
    ids=Set{String}()
    isempty(data["instances"]) && throw(ArgumentError("ROCm RMHD native instances missing"))
    valid_hash(value)=occursin(r"^[0-9a-f]{64}$",value)
    for row in data["instances"]
        dimension=row["dimension"]
        dimension in (1,2,3) || throw(ArgumentError("invalid ROCm RMHD dimension"))
        cells,world=row["cells"],row["world"]
        initializers=dimension==1 ? ("RMHDAlfven","RMHDContact","RMHDRiemann","RMHDUniform") :
            dimension==2 ? ("RMHDPlanarAlfven",) : ("RMHDVolumeAlfven",)
        row["status"]=="V" && row["device"]=="rocm" && row["precision"]=="float64" &&
            row["boundary"]=="periodic_all" && row["method"]==String(methods[dimension].name) &&
            length(cells)==3 && all(>=(2),cells[1:dimension]) && all(==(1),cells[dimension+1:end]) &&
            row["initializer"] in initializers && row["accepted_steps"]>0 && row["accepted_time"]>0 && !haskey(row,"available") ||
            throw(ArgumentError("ROCm RMHD instance broadens its native evidence"))
        transport=row["transport"]
        (world==1 && transport=="serial" || world==2 && transport=="host_staged" &&
            get(row,"rank_grid",Int[])==[2,1,1] && length(unique(get(row,"physical_devices",String[])))==world &&
            sort(get(row,"rank_map",Int[]))==collect(0:world-1)) ||
            throw(ArgumentError("invalid ROCm RMHD transport or physical device layout"))
        world==1 || get(row,"capability_override",true)===false ||
            throw(ArgumentError("ROCm MPI evidence must not use a capability override"))
        (row["julia"],row["amdgpu_jl"],row["mpi_jl"],row["hdf5_jl"])==("1.10.0","0.9.3","0.20.8","0.17.2") &&
            occursin("gfx906",row["device_model"]) || throw(ArgumentError("ROCm native cohort differs"))
        row["id"] in ids && throw(ArgumentError("duplicate ROCm RMHD instance"))
        push!(ids,row["id"])
        all(valid_hash(row[key]) for key in ("input_sha256","source_inventory_sha256")) ||
            throw(ArgumentError("missing ROCm RMHD input or source identity"))
        for (paths,hashes) in (("raw_files","raw_sha256"),("native_receipts","native_receipt_sha256"),
                              ("process_receipts","process_receipt_sha256"))
            length(row[paths])==length(row[hashes])==world && all(valid_hash,row[hashes]) ||
                throw(ArgumentError("missing ROCm RMHD rank evidence"))
        end
    end
    all(row -> row["status"] in ("I","P","N"),data["unverified"]) ||
        throw(ArgumentError("unverified ROCm RMHD scope promoted"))
    return data
end


function rmhd_capability_document(;instance=nothing,dimension::Int=1,transport::Symbol=:serial,device::Symbol=:cpu)
    dimension in (1,2,3) || throw(ArgumentError("RMHD capability dimension must be 1, 2 or 3"))
    transport in (:serial,:mpi) || throw(ArgumentError("RMHD capability transport must be serial or mpi"))
    device in (:cpu,:cuda,:rocm) || throw(ArgumentError("RMHD capability device must be cpu, cuda or rocm"))
    if device===:cuda
        data=_validate_rmhd_cuda_publication(TOML.parsefile(_RMHD_CUDA_PUBLICATION_FILE))
        data["dimension"]=dimension
        filter!(row -> row["dimension"]==dimension && (transport===:serial ? row["world"]==1 : row["world"]>1),data["instances"])
    elseif device===:rocm
        data=_validate_rmhd_rocm_publication(TOML.parsefile(_RMHD_ROCM_PUBLICATION_FILE))
        data["dimension"]=dimension
        filter!(row -> row["dimension"]==dimension && (transport===:serial ? row["world"]==1 : row["world"]>1),data["instances"])
    elseif transport===:mpi
        data=_validate_rmhd_mpi_publication(TOML.parsefile(_RMHD_MPI_PUBLICATION_FILE))
        data["dimension"]=dimension
        filter!(row -> row["dimension"]==dimension,data["instances"])
    else
        files=(_RMHD_PUBLICATION_FILE,_RMHD_PLANAR_PUBLICATION_FILE,_RMHD_VOLUME_PUBLICATION_FILE)
        validate=(_validate_rmhd_publication,_validate_rmhd_planar_publication,_validate_rmhd_volume_publication)[dimension]
        data=validate(TOML.parsefile(files[dimension]))
    end
    if instance!==nothing
        row=findfirst(r->r["id"]==instance,data["instances"])
        row===nothing && throw(ArgumentError("unknown exact RMHD instance $instance"))
        data["instances"]=[data["instances"][row]]
    end
    methods=(RMHD_1D_CPU_METHODS,(RMHD_2D_CPU_METHOD,),(RMHD_3D_CPU_METHOD,))[dimension]
    (transport===:mpi || device in (:cuda,:rocm)) && dimension==1 && (methods=(RMHD_1D_CPU_METHODS[2],))
    data["methods"]=[Dict("name"=>String(m.name),"spatial_order"=>m.spatial_order,
        "reconstruction"=>String(m.reconstruction),"riemann"=>String(m.riemann),"time_integrator"=>String(m.time_integrator),
        "checkpoint_id"=>m.checkpoint_id,"initial_projection"=>String(m.initial_projection),
        "field_output"=>m.supports_field_output,"extensions"=>m.supports_extensions) for m in methods]
    (transport===:mpi || device in (:cuda,:rocm)) && return data
    # This is the original example's explicit request, not a new parser default
    # or an automatic numerical choice for an arbitrary RMHD document.
    example_path = normpath(joinpath(@__DIR__,"..","..","..",data["original_example"]))
    old=load_case_config(isdir(example_path) ? example_path : dirname(example_path))
    data["original_explicit_example"]=Dict("initializer"=>old.initializer,"order"=>old.numerics.order,
        "cfl"=>old.numerics.cfl,"gamma"=>old.physics.gamma,"field_output"=>old.write_output,
        "precision"=>String(old.structured.precision),"parameters"=>Dict(String(k)=>v for (k,v) in old.structured.parameters))
    return data
end

function render_rmhd_capabilities(io::IO,data;format::Symbol=:markdown)
    if format===:toml;TOML.print(io,data;sorted=true);return nothing;end
    format in (:text,:markdown) || throw(ArgumentError("unknown RMHD capability format $format"))
    get(data,"device",nothing)=="cuda" && return _render_rmhd_cuda_capabilities(io,data)
    get(data,"device",nothing)=="rocm" && return _render_rmhd_rocm_capabilities(io,data)
    get(data,"transport",nothing)=="mpi_host" && return _render_rmhd_mpi_capabilities(io,data)
    get(data,"dimension",1)>1 && return _render_multidimensional_rmhd_capabilities(io,data)
    println(io,"# Simflow RMHD1D CPU具名范围\n")
    println(io,"仅已记录CPU/WORLD1/periodic/c=1实例；查询不自动给当前case授V，不改变模型、边界或数值。\n")
    println(io,"| 方法 | 空间 | 时间 | CHK身份 |\n| --- | --- | --- | --- |")
    for m in data["methods"];println(io,"| $(m["name"]) | $(m["reconstruction"]) | $(m["time_integrator"]) | $(m["checkpoint_id"]) |");end
    println(io,"\n## 有限实际实例\n\n| ID | 初值 | Nx | CFL | 终时 | 层次 |\n| --- | --- | ---: | ---: | ---: | --- |")
    for r in data["instances"];println(io,"| $(r["id"]) | $(r["initializer"]) | $(r["cells"][1]) | $(r["cfl"]) | $(r["final_time"]) | $(r["evidence_kind"]) |");end
    old=data["original_explicit_example"]
    println(io,"\n## 原示例与迁移\n\n原RMHDAlfven示例显式order=$(old["order"])、CFL=$(old["cfl"])、gamma=$(old["gamma"])、field_output=$(old["field_output"])；它不是当前任意配置的自动资格。\n")
    for r in data["migration"];println(io,"- $(r["text"])");end
    println(io,"\n## 科学分层与未验证\n")
    s=data["scientific_summary"]
    println(io,"全局L1空间观测阶$(s["space_reference_L1_orders"])；固定网格全局L1时间观测阶$(s["time_global_L1_orders"])。仅具名序列，不授所有L2/Linf/分量统一二阶。\n")
    for r in data["unverified"];println(io,"- [I] $(r["scope"])");end
    return nothing
end

function _render_multidimensional_rmhd_capabilities(io,data)
    planar=data["dimension"]==2
    dimension_label=planar ? "二维" : "三维"
    modes=planar ? "rmhd_planar_modes" : "rmhd_volume_modes"
    println(io,"# Simflow RMHD $dimension_label CPU 具名范围\n")
    println(io,"当前验收覆盖单块 CPU / WORLD1 / Float64 / 周期 Cartesian 的具名运行。配置选择与实际资格分别记录。\n")
    method=only(data["methods"])
    println(io,"具名方法 `$(method["name"])`。检查点身份 `$(method["checkpoint_id"])`。\n")
    println(io,"| ID | 网格 | 波数 | CFL | 接受终时 | 步数 | 层次 |\n| --- | --- | --- | ---: | ---: | ---: | --- |")
    for row in data["instances"]
        println(io,"| $(row["id"]) | $(join(row["cells"],"×")) | $(row["parameters"][modes]) | $(row["cfl"]) | $(row["final_time"]) | $(row["accepted_steps"]) | $(row["evidence_kind"]) |")
    end
    science=data["scientific_summary"]
    println(io,"\n## 实测收敛与恢复\n")
    println(io,"两组最细档空间全局 L1 观测阶为 U $(science["space_U_L1_orders"])、B $(science["space_B_L1_orders"])。固定网格时间 L1 观测阶为 U $(science["time_U_L1_orders"])、B $(science["time_B_L1_orders"])。")
    println(io,"独立进程续算末步科学数据集精确一致。原始配置、产物和来源指纹见 [验收记录](../$(data["accepted_record"]))。\n")
    if !planar
        println(io,"三维阶段重放的整步总能量累计残差为 $(science["energy_residual"])。独立进程续算核对了 $(science["restart_stage_datasets"]) 个阶段数据集。\n")
    end
    println(io,"## 适用限制\n")
    for row in data["unverified"]
        println(io,"- [$(row["status"])] $(row["scope"])")
    end
    println(io,"\n[示例配置](../$(data["original_example"]))")
    return nothing
end

function _render_rmhd_mpi_capabilities(io,data)
    println(io,"## $(data["dimension"])D 周期 Cartesian CPU MPI\n")
    println(io,"具名实例使用 Float64 和主机 MPI。查询只读取实际验收目录。\n")
    if isempty(data["instances"])
        println(io,"当前没有此维度的已验收 MPI 实例。")
    else
        println(io,"| ID | 单元网格 | 布局 | 接受终时 | 步数 | 层次 |\n| --- | --- | --- | ---: | ---: | --- |")
        for row in data["instances"]
            layout=row["mesh_blocks"]==1 ? "rank "*join(row["rank_grid"],"×") :
                "$(join(row["block_grid"],"×")) 块 / $(row["world"]) rank"
            println(io,"| $(row["id"]) | $(join(row["cells"],"×")) | $layout | $(row["accepted_time"]) | $(row["accepted_steps"]) | $(row["evidence_kind"]) |")
        end
        stack=first(data["instances"])
        println(io,"\n实测软件栈为 $(stack["host_os"])、Julia $(stack["julia"])、MPI.jl $(stack["mpi_jl"])、$(stack["mpi_product"]) $(stack["mpi_product_version"])。各实例的 rank 映射与原始文件 SHA256 见 TOML 查询。")
    end
    println(io,"\n### 验收范围\n")
    for row in data["unverified"];println(io,"- [$(row["status"])] $(row["scope"])");end
    println(io)
    return nothing
end

function _render_rmhd_cuda_capabilities(io,data)
    println(io,"## $(data["dimension"])D CUDA 具名实例\n")
    println(io,"| ID | 网格 | rank | 传输 | 接受终时 | 步数 | 软件栈 |\n| --- | --- | ---: | --- | ---: | ---: | --- |")
    for row in data["instances"]
        stack="Julia $(row["julia"]) / CUDA.jl $(row["cuda_jl"]) / runtime $(row["cuda_runtime"])"
        println(io,"| $(row["id"]) | $(join(row["cells"],"×")) | $(row["world"]) | $(row["transport"]) | $(row["accepted_time"]) | $(row["accepted_steps"]) | $stack |")
    end
    println(io,"\n查询列出实际执行的精确配置，资格范围取对应科学序列、恢复或传输记录。\n")
    println(io,"### 适用限制\n")
    for row in data["unverified"]
        println(io,"- [$(row["status"])] $(row["scope"])")
    end
    println(io)
    return nothing
end

function _render_rmhd_rocm_capabilities(io,data)
    println(io,"## $(data["dimension"])D ROCm 具名实例\n")
    println(io,"| ID | 网格 | rank | 传输 | 接受终时 | 步数 | 软件栈 |\n| --- | --- | ---: | --- | ---: | ---: | --- |")
    for row in data["instances"]
        stack="Julia $(row["julia"]) / AMDGPU.jl $(row["amdgpu_jl"]) / HIP $(get(row,"rocm_runtime","未单独记录"))"
        println(io,"| $(row["id"]) | $(join(row["cells"],"×")) | $(row["world"]) | $(row["transport"]) | $(row["accepted_time"]) | $(row["accepted_steps"]) | $stack |")
    end
    println(io,"\n查询列出实际执行的精确配置，资格范围取对应科学序列、恢复或传输记录。\n")
    println(io,"### 适用限制\n")
    for row in data["unverified"]
        println(io,"- [$(row["status"])] $(row["scope"])")
    end
    println(io)
    return nothing
end

function _run_rmhd_capability_cli(arguments)
    format=:markdown;instance=nothing;dimension=1;transport=:serial;device=:cpu;seen=Set{String}();i=2
    while i<=length(arguments)
        option=arguments[i];option in ("--format","--instance","--dimension","--transport","--device") && !(option in seen) ||
            throw(ArgumentError("unknown or duplicate RMHD capability argument $option"))
        push!(seen,option);i+=1;i<=length(arguments) || throw(ArgumentError("$option requires a value"))
        if option=="--format"
            format=Symbol(arguments[i]);format in (:text,:markdown,:toml) || throw(ArgumentError("unknown RMHD format"))
        elseif option=="--instance"
            instance=arguments[i]
        elseif option=="--transport"
            transport=Symbol(arguments[i]);transport in (:serial,:mpi) || throw(ArgumentError("RMHD capability transport must be serial or mpi"))
        elseif option=="--device"
            device=Symbol(arguments[i]);device in (:cpu,:cuda,:rocm) || throw(ArgumentError("RMHD capability device must be cpu, cuda or rocm"))
        else
            arguments[i] in ("1","2","3") || throw(ArgumentError("RMHD capability dimension must be 1, 2 or 3"))
            dimension=parse(Int,arguments[i])
        end
        i+=1
    end
    data=rmhd_capability_document(;instance,dimension,transport,device);render_rmhd_capabilities(stdout,data;format);return data
end
