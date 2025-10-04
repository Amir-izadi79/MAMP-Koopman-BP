# Demo script for MAMP package
include("../src/MAMP.jl")

println("MAMP: Multi-Agent Motion Planning Demo")

# Run circle swap scenario
println("\n1. Circle Swap Scenario")
kbp1, scenario1 = run_simulation_scenario("circle_swap", n_agents=6, animate=true)

# Run obstacle field scenario  
println("\n2. Obstacle Field Scenario")
kbp2, scenario2 = run_simulation_scenario("obstacle_field", n_agents=6, animate=true)

println("\nDemo complete! Check generated files in current directory.")