# Pure metadata contract. No file I/O, physics loading, MPI or device activation.
# Writer ownership stays with CheckpointManager; actual adapters belong to P5-B.2/.3.
const SNAPSHOT_MANIFEST_SCHEMA_VERSION = 1
const _SNAPSHOT_SPEC_FIELDS = ("role", "schema_version", "representation", "shape", "precision", "owner")
const _SNAPSHOT_STORAGE_TYPES = ("Float32", "Float64", "Int8", "Int16", "Int32", "Int64", "UInt8", "UInt16", "UInt32", "UInt64", "Bool")

_snapshot_error(message) = throw(ArgumentError("snapshot manifest: " * message))
_snapshot_require(condition, message) = condition || _snapshot_error(message)
_snapshot_integer(value, minimum=0) = value isa Integer && !(value isa Bool) && value >= minimum
_snapshot_text(value) = value isa AbstractString && !isempty(strip(value))
_snapshot_hash(value) = value isa AbstractString && occursin(r"^[0-9a-fA-F]{64}$", value)

function _snapshot_plain(value)
    if value isa AbstractDict
        _snapshot_require(all(key isa AbstractString for key in keys(value)), "keys must be strings")
        return Dict{String,Any}(String(key) => _snapshot_plain(item) for (key,item) in value)
    elseif value isa AbstractVector
        return [_snapshot_plain(item) for item in value]
    elseif value isa AbstractString
        return String(value)
    elseif value isa Bool || value isa Integer
        return value
    elseif value isa AbstractFloat && isfinite(value)
        return value
    end
    _snapshot_error("metadata must contain only string-keyed tables, arrays, finite numbers, strings and booleans")
end

function _snapshot_fields(table, names, at)
    _snapshot_require(table isa AbstractDict, "$at must be a table")
    _snapshot_require(Set(keys(table)) == Set(names), "$at fields must be $(join(names, ", "))")
end

function _snapshot_strings(value, at)
    _snapshot_require(value isa AbstractVector && !isempty(value) && all(_snapshot_text, value), "$at must be a nonempty string array")
    _snapshot_require(length(Set(value)) == length(value), "$at must be unique")
end

function _snapshot_epoch(epoch)
    _snapshot_fields(epoch, ("run_id", "snapshot_id", "accepted_step", "time", "dt", "state"), "epoch")
    _snapshot_require(_snapshot_text(epoch["run_id"]) && _snapshot_text(epoch["snapshot_id"]), "epoch identities are required")
    _snapshot_require(_snapshot_integer(epoch["accepted_step"]), "accepted_step must be a nonnegative integer")
    for field in ("time", "dt")
        value = epoch[field]
        _snapshot_require(value isa Real && !(value isa Bool) && isfinite(value) && value >= 0, "epoch $field must be finite and nonnegative")
    end
    _snapshot_require(epoch["accepted_step"] == 0 || epoch["dt"] > 0, "accepted advancing steps require positive dt")
    _snapshot_require(epoch["state"] == "accepted", "only accepted epochs may be described")
end

function _snapshot_compatibility(compatibility)
    _snapshot_fields(compatibility, ("model", "mesh", "layout", "algorithm", "partition", "constraints"), "compatibility")
    model = compatibility["model"]
    _snapshot_fields(model, ("system", "closure", "units", "parameters"), "model")
    _snapshot_require(all(_snapshot_text(model[key]) for key in ("system", "closure", "units")) && model["parameters"] isa AbstractDict, "model identity/parameters required")
    mesh = compatibility["mesh"]
    _snapshot_fields(mesh, ("kind", "dimension", "geometry_sha256", "topology_sha256"), "mesh")
    _snapshot_require(_snapshot_text(mesh["kind"]) && _snapshot_integer(mesh["dimension"], 1) && mesh["dimension"] <= 3, "mesh kind and dimension 1..3 required")
    _snapshot_require(_snapshot_hash(mesh["geometry_sha256"]) && _snapshot_hash(mesh["topology_sha256"]), "mesh geometry/topology SHA256 required")
    layout = compatibility["layout"]
    _snapshot_fields(layout, ("id", "version", "precision"), "layout")
    _snapshot_require(_snapshot_text(layout["id"]) && _snapshot_integer(layout["version"], 1) && layout["precision"] in ("Float32", "Float64"), "layout identity/version/precision required")
    algorithm = compatibility["algorithm"]
    _snapshot_fields(algorithm, ("id", "version", "parameters"), "algorithm")
    _snapshot_require(_snapshot_text(algorithm["id"]) && _snapshot_integer(algorithm["version"], 1) && algorithm["parameters"] isa AbstractDict, "algorithm identity/version/parameters required")
    partition = compatibility["partition"]
    _snapshot_fields(partition, ("identity", "rank_space", "blocks"), "partition")
    _snapshot_require(_snapshot_text(partition["identity"]) && _snapshot_text(partition["rank_space"]), "stable partition/rank-space identity required")
    _snapshot_strings(partition["blocks"], "partition blocks")
    _snapshot_require(compatibility["constraints"] isa AbstractDict, "constraints must be a table")
end

function _snapshot_spec(spec, at)
    _snapshot_fields(spec, _SNAPSHOT_SPEC_FIELDS, at)
    _snapshot_require(spec["role"] in ("evolved", "history", "control", "geometry", "derived", "observation"), "$at has an unsupported role (scratch is not snapshot state)")
    _snapshot_require(_snapshot_integer(spec["schema_version"], 1), "$at payload schema version required")
    representation = spec["representation"]
    _snapshot_fields(representation, ("components", "location", "meaning", "units", "orientation", "ghost"), "$at representation")
    _snapshot_strings(representation["components"], "$at components")
    _snapshot_require(representation["location"] in ("cell", "face", "edge", "global"), "$at location unsupported")
    _snapshot_require(all(_snapshot_text(representation[key]) for key in ("meaning", "units", "orientation", "ghost")), "$at representation semantics required")
    shape = spec["shape"]
    _snapshot_require(shape isa AbstractVector && !isempty(shape) && all(value -> _snapshot_integer(value, 1), shape), "$at shape must contain positive integers")
    _snapshot_require(spec["precision"] in _SNAPSHOT_STORAGE_TYPES && _snapshot_text(spec["owner"]), "$at storage precision/owner required")
end

_snapshot_payload_spec(payload) = Dict{String,Any}(key => payload[key] for key in _SNAPSHOT_SPEC_FIELDS)

function _snapshot_document(document)
    _snapshot_fields(document, ("schema_version", "epoch", "compatibility", "members", "payloads", "provenance"), "manifest")
    _snapshot_require(_snapshot_integer(document["schema_version"], 1) && document["schema_version"] == SNAPSHOT_MANIFEST_SCHEMA_VERSION, "unsupported manifest schema version")
    _snapshot_epoch(document["epoch"])
    _snapshot_compatibility(document["compatibility"])
    members = document["members"]
    _snapshot_require(members isa AbstractDict && !isempty(members), "member inventory required")
    paths = Set{String}()
    for (id,member) in members
        _snapshot_require(_snapshot_text(id), "member id required")
        _snapshot_fields(member, ("path", "bytes", "sha256", "owner", "epoch"), "member $id")
        path = member["path"]
        _snapshot_require(_snapshot_text(path) && !occursin(r"[\\:\x00-\x1f]", path) && all(part -> !(part in ("", ".", "..")), split(path, '/')), "member $id path must be a safe relative POSIX path")
        _snapshot_require(!(path in paths), "duplicate member path $path")
        push!(paths, path)
        _snapshot_require(_snapshot_integer(member["bytes"]) && _snapshot_hash(member["sha256"]) && _snapshot_text(member["owner"]), "member $id size/hash/owner required")
        _snapshot_epoch(member["epoch"])
        _snapshot_require(member["epoch"] == document["epoch"], "member $id belongs to a different accepted epoch")
    end
    payloads = document["payloads"]
    _snapshot_require(payloads isa AbstractDict && !isempty(payloads), "payload inventory required")
    datasets = Set{Tuple{String,String}}()
    for (id,payload) in payloads
        _snapshot_require(_snapshot_text(id), "payload id required")
        _snapshot_fields(payload, (_SNAPSHOT_SPEC_FIELDS..., "member", "dataset"), "payload $id")
        _snapshot_spec(_snapshot_payload_spec(payload), "payload $id")
        _snapshot_require(payload["member"] isa AbstractString && haskey(members, payload["member"]) && _snapshot_text(payload["dataset"]), "payload $id member/dataset invalid")
        address = (String(payload["member"]), String(payload["dataset"]))
        _snapshot_require(!(address in datasets), "duplicate payload address $address")
        push!(datasets, address)
    end
    provenance = document["provenance"]
    _snapshot_require(provenance isa AbstractDict && all(haskey(provenance, key) for key in ("source", "effective_config", "environment", "external_inputs", "recovery_parent")), "provenance fields required; use explicit unknown when unavailable")
end

"""Owned schema-v1 metadata, not a file-integrity or successful-restart certificate."""
struct SnapshotManifest
    _document::Dict{String,Any}
    function SnapshotManifest(document::AbstractDict)
        owned = _snapshot_plain(document)
        _snapshot_document(owned)
        return new(owned)
    end
end

"""Return a detached serialization document; no mutable container is shared."""
snapshot_manifest_document(manifest::SnapshotManifest) = _snapshot_plain(manifest._document)

function _snapshot_contract(document)
    _snapshot_require(_snapshot_text(document["id"]) && _snapshot_integer(document["version"], 1) && document["version"] <= typemax(Int), "target contract identity/machine-integer version required")
    _snapshot_compatibility(document["compatibility"])
    required = document["required_payloads"]
    _snapshot_require(required isa AbstractDict && !isempty(required), "target required payloads cannot be empty")
    for (id,spec) in required
        _snapshot_require(_snapshot_text(id), "target payload id required")
        _snapshot_spec(spec, "target $id")
    end
    _snapshot_require(any(spec["role"] == "evolved" for spec in values(required)), "target must require evolved authority")
    members = document["required_members"]
    _snapshot_require(members isa AbstractDict && !isempty(members) && all(_snapshot_text(id) && _snapshot_text(owner) for (id,owner) in members), "target member identities/owners required")
    rules = document["rules"]
    _snapshot_require(rules isa AbstractVector, "target rules must be an array")
    ids, outputs = Set{String}(), Set{String}()
    for rule in rules
        _snapshot_fields(rule, ("id", "version", "kind", "inputs", "outputs", "effect"), "target rule")
        _snapshot_require(_snapshot_text(rule["id"]) && !(rule["id"] in ids) && _snapshot_integer(rule["version"], 1), "rule id/version must be unique and explicit")
        push!(ids, rule["id"])
        _snapshot_require(rule["kind"] in ("derived", "reconstructed", "bootstrap") && _snapshot_text(rule["effect"]), "rule kind/effect required")
        inputs = rule["inputs"]
        _snapshot_require(inputs isa AbstractDict && !isempty(inputs), "rule inputs must be explicit")
        for (id,spec) in inputs
            _snapshot_require(_snapshot_text(id), "rule input id required")
            _snapshot_spec(spec, "rule input $id")
            _snapshot_require(!haskey(required, id) || spec == required[id], "rule input $id disagrees with target requirement")
        end
        _snapshot_strings(rule["outputs"], "rule outputs")
        for id in rule["outputs"]
            _snapshot_require(haskey(required, id) && !(id in outputs) && !haskey(inputs, id), "rule outputs must uniquely supply target requirements")
            _snapshot_require(rule["kind"] != "derived" || required[id]["role"] == "derived", "derived rules cannot manufacture authority/history/control")
            push!(outputs, id)
        end
    end
    # Cycles may describe alternative source representations; actual available
    # inputs must seed the plan. An unseeded cycle stays missing and is rejected.
end

"""
Target-owned, versioned compatibility, file inventory and payload requirements.
Rules describe permitted operations; assessment never executes those operations.
Do not construct this policy from an untrusted snapshot's own claims.
"""
struct SnapshotRecoveryContract
    _document::Dict{String,Any}
    function SnapshotRecoveryContract(; id, version=1, compatibility, required_payloads, required_members, rules=[])
        owned = _snapshot_plain(Dict("id" => id, "version" => version, "compatibility" => compatibility,
            "required_payloads" => required_payloads, "required_members" => required_members, "rules" => rules))
        _snapshot_contract(owned)
        return new(owned)
    end
end

"""Provisional metadata plan. All grades still require real adapters and byte/numerical validation."""
struct SnapshotRecoveryPlan
    scope::Symbol
    grade::Symbol
    contract_id::String
    contract_version::Int
    operations::Tuple
    reasons::Tuple
    unknown_provenance::Tuple
end

_snapshot_unknown(value) = value == "unknown"
_snapshot_unknown(value::AbstractDict) = any(_snapshot_unknown, values(value))
_snapshot_unknown(value::AbstractVector) = any(_snapshot_unknown, value)

"""
Assess only metadata. `nothing` means the new manifest is absent (legacy unassessed).
A present malformed/unsupported manifest is rejected, never retried as legacy.
No files are read, no adapter is selected, and no exact/bitwise claim is made.
"""
function assess_snapshot_recovery(input, contract::SnapshotRecoveryContract)
    target = _snapshot_plain(contract._document)
    _snapshot_contract(target)
    result(grade; operations=(), reasons=(), unknown=()) = SnapshotRecoveryPlan(
        :metadata_only, grade, target["id"], target["version"], Tuple(operations), Tuple(reasons), Tuple(unknown))
    input === nothing && return result(:legacy_unassessed; reasons=("new manifest absent; use an explicitly identified legacy adapter/policy",))
    input isa SnapshotManifest || input isa AbstractDict || return result(:rejected; reasons=("present manifest must be a metadata table",))
    document = try
        manifest = input isa SnapshotManifest ? input : SnapshotManifest(input)
        owned = snapshot_manifest_document(manifest)
        _snapshot_document(owned)
        owned
    catch error
        error isa ArgumentError || rethrow()
        return result(:rejected; reasons=(sprint(showerror, error),))
    end
    unknown = Tuple(sort!([key for (key,value) in document["provenance"] if _snapshot_unknown(value)]))
    for key in sort!(collect(keys(target["compatibility"])))
        document["compatibility"][key] == target["compatibility"][key] || return result(:rejected;
            reasons=("incompatible $key",), unknown=unknown)
    end
    members = document["members"]
    Set(keys(members)) == Set(keys(target["required_members"])) || return result(:rejected;
        reasons=("incomplete or unexpected member inventory",), unknown=unknown)
    for (id,owner) in target["required_members"]
        members[id]["owner"] == owner || return result(:rejected; reasons=("incompatible member owner $id",), unknown=unknown)
    end
    required = target["required_payloads"]
    available = Dict(id => _snapshot_payload_spec(payload) for (id,payload) in document["payloads"])
    for id in sort!(collect(keys(required)))
        if haskey(available, id) && available[id] != required[id]
            return result(:rejected; reasons=("incompatible required payload $id",), unknown=unknown)
        end
    end
    operations = String[]
    grade = :full_authoritative
    pending = collect(eachindex(target["rules"]))
    while !isempty(pending)
        progressed = false
        for index in copy(pending)
            rule = target["rules"][index]
            missing = filter(id -> !haskey(available, id), rule["outputs"])
            if isempty(missing)
                filter!(item -> item != index, pending)
                continue
            end
            # Never execute a multi-output repair over any already present state.
            length(missing) == length(rule["outputs"]) || continue
            all(haskey(available, id) for id in keys(rule["inputs"])) || continue
            all(available[id] == spec for (id,spec) in rule["inputs"]) || return result(:rejected;
                reasons=("incompatible inputs for rule $(rule["id"])",), unknown=unknown)
            for id in missing
                available[id] = required[id]
            end
            push!(operations, rule["id"] * "@" * string(rule["version"]))
            if rule["kind"] == "bootstrap"
                grade = :bootstrap
            elseif rule["kind"] == "reconstructed" && grade != :bootstrap
                grade = :reconstructed
            end
            filter!(item -> item != index, pending)
            progressed = true
        end
        progressed || break
    end
    missing = sort!([id for id in keys(required) if !haskey(available, id)])
    isempty(missing) || return result(:rejected; reasons=("missing required payloads: $(join(missing, ", "))",), unknown=unknown)
    return result(grade; operations=operations, unknown=unknown)
end
