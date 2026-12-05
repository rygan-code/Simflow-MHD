# Read-only publication. This module never qualifies an arbitrary case, changes
# solver guards/defaults, loads native stacks, or grants execution resources.
const _ALGORITHM_CAPABILITY_ROOT=normpath(joinpath(@__DIR__,"..","..",".."))

function _validate_algorithm_publication(data,frozen)
    require(value,message)=value || throw(ArgumentError("algorithm capability publication: "*message))
    _check_case_keys(data,("schema_version","task","accepted_date","policy","automatic_case_qualification",
        "source_catalog","source_catalog_sha256","frozen_registry","frozen_registry_sha256",
        "scope","limits","instances","unverified","migration"),"algorithm capability publication")
    require(get(data,"schema_version",0)==1,"unsupported schema")
    require(get(data,"policy","")=="finite_named_instances_only","a range is not an instance")
    require(get(data,"automatic_case_qualification",true)===false,"automatic case qualification is forbidden")
    require(occursin(r"^[0-9a-f]{64}$",get(data,"source_catalog_sha256","")),"missing source identity")
    recipes=Dict(row["id"]=>row for row in frozen["recipes"] if row["stage"]=="current" &&
        any(prefix->startswith(row["profile_id"],prefix),("CFD-","MHD-")))
    rows=get(data,"instances",[])
    require(rows isa AbstractVector && length(rows)==length(recipes)==12,"incomplete original CPU recipe catalogue")
    ids=String[];recipe_ids=String[]
    for row in rows
        require(row isa AbstractDict,"instance must be a table")
        _check_case_keys(row,("id","recipe_id","status","layer","initializer","initialization_kind",
            "source_scope","restore_scope","requested_config","requested_config_sha256","evidence",
            "limits","selection","settings"),"algorithm capability instance")
        require(get(row,"status","")=="V" && get(row,"layer","")=="finite_named_complete_path","invalid qualification layer")
        id=get(row,"id","");recipe=get(row,"recipe_id","")
        require(id isa AbstractString && !isempty(id) && haskey(recipes,recipe),"unknown instance/recipe")
        push!(ids,id);push!(recipe_ids,recipe)
        require(get(row,"selection",nothing)==recipes[recipe]["selection"],"recipe axes changed or broadened")
        settings=get(row,"settings",Dict())
        require(settings isa AbstractDict && get(get(settings,"mesh",Dict()),"cells",nothing)==[16,1,1],"finite CPU scope changed")
        axes=row["selection"];physics=get(settings,"physics",Dict());numerics=get(settings,"numerics",Dict())
        require(get(numerics,"riemann",nothing)==axes["flux"] && !haskey(numerics,"positivity_mode"),
            "instance settings do not match selected algorithm")
        require(get(physics,"ct",nothing)==(axes["magnetic"]=="ct_oriented_face") &&
            get(physics,"viscous",nothing)==(axes["equations"]=="NavierStokes") &&
            get(physics,"resistive",nothing)==occursin("constant_eta",axes["equations"]),"instance physical model mismatch")
        require(get(row,"source_scope","")=="pre_A8_native_source_with_accepted_metadata_only_writer_bridge","missing version boundary")
        require(occursin(r"^[0-9a-f]{64}$",get(row,"requested_config_sha256","")),"missing instance input identity")
        require(!isempty(get(row,"evidence","")) && !isempty(get(row,"initializer","")) && !isempty(get(row,"limits",[])),"missing evidence/initializer/limits")
    end
    require(length(unique(ids))==length(ids) && length(unique(recipe_ids))==length(rows),"duplicate instance or recipe")
    require(!isempty(get(data,"limits",[])) && !isempty(get(data,"migration",[])),"scope/default guidance missing")
    require(!isempty(get(data,"unverified",[])),"unverified scopes missing")
    for row in data["unverified"]
        require(get(row,"status","")=="I" && !isempty(get(row,"outcome","")),"unverified scope promoted")
    end
    return data
end

function _algorithm_publication_value(value)
    value isa Symbol && return String(value)
    value isa NamedTuple && return Dict(String(k)=>_algorithm_publication_value(v) for (k,v) in pairs(value))
    value isa AbstractDict && return Dict(String(k)=>_algorithm_publication_value(v) for (k,v) in value)
    value isa Union{Tuple,AbstractVector} && return [_algorithm_publication_value(v) for v in value]
    return value
end

function _algorithm_default_documents()
    defaults=Dict{String,Any}()
    for mesh in ("structured","unstructured")
        config=case_config_from_document(Dict("backend"=>Dict("mesh_type"=>mesh)))
        document=case_config_document(config)
        if mesh=="structured"
            document["structured"]["parameters"]=_algorithm_publication_value(structured_parameter_values(config))
        end
        defaults[mesh]=document
    end
    choices=Dict{String,Any}()
    for (name,equations,ct) in (("hydro",:compressible,false),("glm",:MHD,false),("ct",:MHD,true))
        resolved=ClassicAlgorithmValidation.ct_choices(equations,ct,Dict{Symbol,Any}())
        choices[name]=_algorithm_publication_value(merge(resolved,(
            cell_b=ClassicAlgorithmValidation.ct_cell_b_default(resolved.characteristic),
            primitive=ClassicAlgorithmValidation.ct_primitive_default(resolved.characteristic))))
    end
    defaults["derived_ct_choices"]=choices
    return defaults
end

"""Return owned, cold publication data for CLI, docs and UI. No case matching."""
function algorithm_capability_document(;instance::Union{Nothing,AbstractString}=nothing,
        catalog_path=joinpath(_ALGORITHM_CAPABILITY_ROOT,"config","algorithm_capabilities.toml"),
        frozen_path=joinpath(_ALGORITHM_CAPABILITY_ROOT,"config","capabilities.toml"))
    data=_validate_algorithm_publication(TOML.parsefile(catalog_path),TOML.parsefile(frozen_path))
    data["published_instance_count"]=length(data["instances"])
    if instance!==nothing
        data["instances"]=[row for row in data["instances"] if row["id"]==instance]
        isempty(data["instances"]) && throw(ArgumentError("unknown exact algorithm instance: $instance"))
    end
    data["defaults"]=_algorithm_default_documents()
    return data
end

function render_algorithm_capabilities(io::IO,document;format::Symbol=:markdown)
    if format===:toml
        TOML.print(io,document;sorted=true)
        return nothing
    end
    format in (:markdown,:text) || throw(ArgumentError("capability format must be markdown, text or toml"))
    println(io,"# Simflow 经典算法具名范围\n")
    println(io,document["scope"],"\n")
    println(io,"## 已验证有限实例\n\n| 实例 ID | recipe | 精度 | flux / time | 初值 |\n| --- | --- | --- | --- | --- |")
    for row in document["instances"]
        s=row["selection"]
        println(io,"| ",row["id"]," | ",row["recipe_id"]," | ",s["precision"]," | ",s["flux"]," / ",s["time"]," | ",row["initializer"]," (",row["initialization_kind"],") |")
    end
    println(io,"\n限定：CPU/WORLD1，16×1×1，periodic，strict；仅具名初值/物性/版本，原生轨迹与metadata-only桥分别记录。")
    if length(document["instances"])==1
        row=only(document["instances"])
        println(io,"\n### 该实例设置（不是默认值）\n\n```toml")
        TOML.print(io,row["settings"];sorted=true)
        println(io,"```\n\n证据：",row["evidence"],"\n\n输入身份：",row["requested_config_sha256"])
    end
    println(io,"\n## 配置默认（不表示验证通过）\n\n| 字段 | structured | unstructured |\n| --- | --- | --- |")
    a=document["defaults"]["structured"];b=document["defaults"]["unstructured"]
    for (group,key) in (("backend","device"),("physics","equations"),("physics","ct"),
            ("numerics","order"),("numerics","riemann"),("numerics","cfl"),
            ("numerics","density_floor"),("numerics","pressure_floor"),
            ("time","final_time"),("time","max_steps"),("output","write"))
        println(io,"| ",group,".",key," | ",a[group][key]," | ",b[group][key]," |")
    end
    println(io,"| structured.precision | ",a["structured"]["precision"]," | 不可作为非结构选项 |")
    p=a["structured"]["parameters"]
    println(io,"\n原structured参数默认：implicit=",p["implicit"],"，dual_time=",p["dual_time"],
        "，implicit_solver=",p["implicit_solver"],"，dual_time_sub_iters=",p["dual_time_sub_iters"],"，dual_time_tol=",p["dual_time_tol"],"。")
    println(io,"\n原structured规则派生（默认请求、未应用环境；CT关闭时CT字段不活跃，非结构不采用这套选项）：\n\n| 路径 | CT characteristic | EMF | face average | cell B / primitive |\n| --- | --- | --- | --- | --- |")
    for name in ("hydro","glm","ct")
        c=document["defaults"]["derived_ct_choices"][name]
        println(io,"| ",name," | ",c["characteristic"]," | ",c["emf"]," | ",c["face_average"]," | ",c["cell_b"]," / ",c["primitive"]," |")
    end
    println(io,"\n## 未验证范围\n")
    for row in document["unverified"]
        println(io,"- [",row["status"],"] ",row["scope"],"：",row["outcome"])
    end
    println(io,"\n## 范围与迁移\n")
    for message in document["limits"]
        println(io,"- ",message)
    end
    for row in document["migration"]
        println(io,"- ",row["text"])
    end
    return nothing
end

function _run_algorithm_capability_cli(arguments)
    format=:markdown;instance=nothing;seen=Set{String}();index=2
    while index<=length(arguments)
        option=arguments[index]
        option in ("--format","--instance") || throw(ArgumentError("unknown capability argument: $option"))
        option in seen && throw(ArgumentError("duplicate capability argument: $option"))
        push!(seen,option);index+=1
        index<=length(arguments) || throw(ArgumentError("$option requires a value"))
        if option=="--format"
            format=Symbol(arguments[index])
            format in (:text,:markdown,:toml) || throw(ArgumentError("unknown capability format: $format"))
        else
            instance=arguments[index]
        end
        index+=1
    end
    document=algorithm_capability_document(;instance)
    render_algorithm_capabilities(stdout,document;format)
    return document
end
