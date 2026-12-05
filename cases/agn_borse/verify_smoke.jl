# Executes the real solver for all four small-grid configurations.
include(joinpath(@__DIR__,"run.jl"))
for model in ("hel2","uni"), amplitude in ("0","0.01")
    main(["--model=$model","--amplitude=$amplitude","--profile=smoke"])
end
