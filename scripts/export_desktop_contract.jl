"""Export and verify `config/desktop_contract.json` from the canonical Julia module/config registry."""

using Simflow

const ROOT = abspath(joinpath(@__DIR__, ".."))
const TARGET_PATH = joinpath(ROOT, "config", "desktop_contract.json")

function main(args::Vector{String})
    check = false
    for arg in args
        if arg == "--check"
            check = true
        else
            error("usage: export_desktop_contract.jl [--check]")
        end
    end
    expected = replace(render_desktop_contract(desktop_contract_document()), "\r\n" => "\n")
    if check
        isfile(TARGET_PATH) &&
            replace(read(TARGET_PATH, String), "\r\n" => "\n") == expected ||
            error("generated desktop contract is stale: $TARGET_PATH; run python tools/run_stable.py scripts/export_desktop_contract.jl")
        println("Desktop contract is up to date: $TARGET_PATH")
        return nothing
    end
    mkpath(dirname(TARGET_PATH))
    open(TARGET_PATH, "w") do io
        write(io, expected)
    end
    println(TARGET_PATH)
    return nothing
end

main(collect(ARGS))
