"""
MAMP.jl - Multi-Agent Motion Planning with Koopman-Enhanced Belief Propagation

Author: Amir Mahdi Izadi
Date: $(Dates.now())
License: MIT
"""


module MAMP

using LinearAlgebra
using Random
using Plots
using Distributions
using Statistics
using Printf

export GaussianBeliefImproved, BeliefPropagationStateImproved, KoopmanEnhancedBPImproved
export Obstacle, ScenarioConfig, create_scenario, initialize_koopman_bp_improved
export run_koopman_enhanced_bp_improved!, run_simulation_scenario, run_batch_experiments
export create_trajectory_animation, create_comprehensive_visualization, analyze_performance

Random.seed!(42)

"""
Gaussian belief representation with mean and covariance
"""
mutable struct GaussianBeliefImproved
    mean::Vector{Float64}
    cov::Matrix{Float64}
end

"""
State for belief propagation algorithm
"""
mutable struct BeliefPropagationStateImproved
    beliefs::Matrix{GaussianBeliefImproved}  
    messages::Dict{String, GaussianBeliefImproved}
    iteration::Int
    convergence_history::Vector{Float64}
    momentum::Matrix{Vector{Float64}}  # Momentum tracking for stability
    damping_factor::Float64  # Adaptive damping for oscillation reduction
end

"""
Koopman-enhanced belief propagation structure
"""
mutable struct KoopmanEnhancedBPImproved
    bp_state::BeliefPropagationStateImproved
    koopman_op::Union{Matrix{Float64}, Nothing}
    obs_funcs::Vector{Function}
    warmup_iters::Int
    blend_factor::Float64
    trajectory_buffer::Vector{Vector{GaussianBeliefImproved}}
    learned::Bool
    blend_history::Vector{Float64}
    eigenvalue_history::Vector{Vector{ComplexF64}}  # Track eigenvalue evolution
end

"""
Obstacle representation
"""
struct Obstacle
    position::Vector{Float64}
    radius::Float64
    type::Symbol  # :circle, :rectangle
    dimensions::Union{Nothing, Vector{Float64}}  # For rectangles: [width, height]
end

"""
Simulation scenario configuration
"""
struct ScenarioConfig
    n_agents::Int
    n_timesteps::Int
    collision_threshold::Float64
    obstacles::Vector{Obstacle}
    initial_positions::Vector{Vector{Float64}}
    goals::Vector{Vector{Float64}}
    scenario_name::String
end

"""
Create different test scenarios with SIMPLIFIED configurations
"""
function create_scenario(scenario_type::String="circle_swap", n_agents::Int=6)
    if scenario_type == "circle_swap"
        # Original circle swap scenario
        initial_positions = Vector{Float64}[]
        goals = Vector{Float64}[]
        
        for i in 1:n_agents
            angle = 2π * (i-1) / n_agents  # Evenly spaced and circular arrangement
            pos = 6.0 * [cos(angle), sin(angle)] # Initial positions on a circle perimeter
            goal = 6.0 * [cos(angle + π), sin(angle + π)] # Opposite side goals
            push!(initial_positions, pos)
            push!(goals, goal)
        end
        
        return ScenarioConfig(n_agents, 20, 1.5, Obstacle[], 
                            initial_positions, goals, "Circle Swap")
    
    elseif scenario_type == "obstacle_field"
        # SIMPLIFIED: Just a few obstacles in the middle
        initial_positions = Vector{Float64}[]
        goals = Vector{Float64}[]
        
        # Agents start on left, goals on right
        for i in 1:n_agents
            y_pos = -3.0 + 6.0*(i-1)/(max(n_agents-1, 1))
            push!(initial_positions, [-6.0, y_pos])
            push!(goals, [6.0, y_pos])
        end
        
        # Just 3 simple obstacles in the middle
        obstacles = [
            Obstacle([0.0, 0.0], 1.0, :circle, nothing),
            Obstacle([0.0, 3.0], 0.8, :circle, nothing),
            Obstacle([0.0, -3.0], 0.8, :circle, nothing),
        ]
        
        return ScenarioConfig(n_agents, 30, 1.2, obstacles, 
                            initial_positions, goals, "Simple Obstacle Field")
    
    elseif scenario_type == "narrow_passage"
        # SIMPLIFIED: Just one central bottleneck
        initial_positions = Vector{Float64}[]
        goals = Vector{Float64}[]
        
        # Agents start on left, goals on right (simple line)
        for i in 1:n_agents
            y_pos = -2.0 + 4.0*(i-1)/(max(n_agents-1, 1))
            push!(initial_positions, [-5.0, y_pos])
            push!(goals, [5.0, y_pos])
        end
        
        # Just two obstacles creating a single narrow gap
        obstacles = [
            Obstacle([0.0, 1.5], 0.8, :circle, nothing),   # Top obstacle
            Obstacle([0.0, -1.5], 0.8, :circle, nothing),  # Bottom obstacle
            # This creates a 3-meter gap in the middle that all agents must pass through
        ]
        
        return ScenarioConfig(n_agents, 40, 1.0, obstacles,
                            initial_positions, goals, "Simple Bottleneck")
    
    elseif scenario_type == "dense_swarm"
        # Many agents in close proximity
        n_agents = max(n_agents, 12)  # Override for more agents
        initial_positions = Vector{Float64}[]
        goals = Vector{Float64}[]
        
        for i in 1:n_agents
            angle = 2π * (i-1) / n_agents
            # Tighter initial configuration
            pos = 4.0 * [cos(angle), sin(angle)]
            goal = 4.0 * [cos(angle + π), sin(angle + π)]
            push!(initial_positions, pos)
            push!(goals, goal)
        end
        
        return ScenarioConfig(n_agents, 30, 1.0, Obstacle[],
                            initial_positions, goals, "Dense Swarm")
    
    else
        error("Unknown scenario type: $scenario_type")
    end
end

"""
Initialize beliefs with momentum tracking and adaptive damping
"""
function initialize_beliefs_improved(scenario::ScenarioConfig)
    n_agents = scenario.n_agents
    n_timesteps = scenario.n_timesteps
    initial_positions = scenario.initial_positions
    
    beliefs = Matrix{GaussianBeliefImproved}(undef, n_agents, n_timesteps)
    momentum = Matrix{Vector{Float64}}(undef, n_agents, n_timesteps)
    
    for i in 1:n_agents
        for t in 1:n_timesteps
            if t == 1
                mean = vcat(initial_positions[i], [0.0, 0.0])
                cov = 0.5 * Matrix(I, 4, 4)
            else
                mean = zeros(4)
                cov = Matrix(I, 4, 4)
            end
            beliefs[i, t] = GaussianBeliefImproved(mean, cov)
            momentum[i, t] = zeros(4)
        end
    end
    
    return BeliefPropagationStateImproved(beliefs, Dict{String, GaussianBeliefImproved}(), 
                                          0, Float64[], momentum, 1.0)
end

"""
Initialize Koopman-enhanced BP system
"""
function initialize_koopman_bp_improved(scenario::ScenarioConfig; warmup=10)
    bp_state = initialize_beliefs_improved(scenario)
    obs_funcs = create_observable_functions_improved()
    
    return KoopmanEnhancedBPImproved(
        bp_state, nothing, obs_funcs, warmup, 0.1,
        Vector{Vector{GaussianBeliefImproved}}(), false, Float64[],
        Vector{ComplexF64}[]
    )
end

"""
Compute dynamics message with momentum and adaptive damping
"""
function compute_dynamics_message_improved(belief_prev::GaussianBeliefImproved, 
                                          momentum::Vector{Float64},
                                          damping::Float64,
                                          dt::Float64)
    # Adaptive damping based on convergence
    velocity_damping = 0.95 * damping
    
    A = [1 0 dt 0;
         0 1 0 dt;
         0 0 velocity_damping 0;
         0 0 0 velocity_damping]
    Q = 0.005 * Matrix(I, 4, 4)  # Process noise
    
    # Apply momentum with adaptive coefficient
    momentum_coef = 0.1 * (2.0 - damping)  # More momentum when less damping
    mean_with_momentum = belief_prev.mean + momentum_coef * momentum
    mean_pred = A * mean_with_momentum
    cov_pred = A * belief_prev.cov * A' + Q
    
    return GaussianBeliefImproved(mean_pred, cov_pred)
end

"""
Compute obstacle avoidance message
"""
function compute_obstacle_message(belief::GaussianBeliefImproved, 
                                 obstacle::Obstacle,
                                 safety_margin::Float64=1.0)
    pos = belief.mean[1:2]
    
    if obstacle.type == :circle
        dist = norm(pos - obstacle.position)
        effective_radius = obstacle.radius + safety_margin
        
        if dist < effective_radius * 2.0
            direction = (pos - obstacle.position) / (dist + 0.1)
            
            if dist < effective_radius
                strength = 3.5 * exp(-dist/effective_radius)
            else
                strength = 0.75 * exp(-dist/(2*effective_radius))
            end
            
            adjusted_mean = copy(belief.mean)
            adjusted_mean[1:2] += strength * direction * 0.3
            adjusted_mean[3:4] += strength * direction * 0.15
            
            uncertainty_factor = dist < effective_radius ? (1 + 0.1 * strength) : 1.0
            adjusted_cov = belief.cov * uncertainty_factor
            
            return GaussianBeliefImproved(adjusted_mean, adjusted_cov)
        end
        
    elseif obstacle.type == :rectangle
        # Simplified rectangle avoidance
        center = obstacle.position
        half_width = obstacle.dimensions[1] / 2
        half_height = obstacle.dimensions[2] / 2
        
        # Check if near rectangle
        dx = abs(pos[1] - center[1])
        dy = abs(pos[2] - center[2])
        
        if dx < half_width + safety_margin && dy < half_height + safety_margin
            # Compute repulsion direction
            if dx / half_width > dy / half_height
                direction = [sign(pos[1] - center[1]), 0.0]
            else
                direction = [0.0, sign(pos[2] - center[2])]
            end
            
            strength = 3.5 * exp(-min(dx, dy))
            
            adjusted_mean = copy(belief.mean)
            adjusted_mean[1:2] += strength * direction * 0.2
            
            return GaussianBeliefImproved(adjusted_mean, belief.cov * 1.05)
        end
    end
    
    return belief
end

"""
Enhanced collision avoidance message between agents with predictive avoidance
"""
function compute_collision_message_improved(b1::GaussianBeliefImproved, 
                                           b2::GaussianBeliefImproved, 
                                           threshold::Float64)
    pos1 = b1.mean[1:2]
    pos2 = b2.mean[1:2]
    vel1 = b1.mean[3:4]
    vel2 = b2.mean[3:4]
    
    current_dist = norm(pos1 - pos2)
    
    # Predict future positions for anticipatory avoidance
    dt = 0.5  # Look-ahead time
    future_pos1 = pos1 + vel1 * dt
    future_pos2 = pos2 + vel2 * dt
    future_dist = norm(future_pos1 - future_pos2)
    
    # Use minimum of current and predicted distance
    effective_dist = min(current_dist, future_dist)
    
    # Critical safety check - absolute minimum distance
    min_safe_dist = threshold * 0.8
    
    if current_dist < min_safe_dist
        # EMERGENCY AVOIDANCE - immediate strong repulsion
        direction = (pos1 - pos2) / (current_dist + 0.001)
        emergency_strength = 10.0 * (1.0 - current_dist / min_safe_dist)
        
        adjusted_mean = copy(b1.mean)
        adjusted_mean[1:2] += emergency_strength * direction * 0.5
        adjusted_mean[3:4] = 0.2 * adjusted_mean[3:4]  # Brake hard
        
        # Add strong lateral component to break deadlocks
        lateral_dir = [-direction[2], direction[1]]
        lateral_sign = sign(pos1[1] * direction[2] - pos1[2] * direction[1])
        adjusted_mean[3:4] += lateral_sign * lateral_dir * emergency_strength * 0.3
        
        return GaussianBeliefImproved(adjusted_mean, b1.cov * 1.5)
    
    elseif effective_dist < threshold * 5.0
        # Standard multi-zone avoidance
        direction = (pos1 - pos2) / (current_dist + 0.01)
        
        # Relative velocity for better prediction
        rel_vel = vel1 - vel2
        closing_speed = -dot(rel_vel, direction)
        
        # Adaptive strength based on distance AND closing speed
        if effective_dist < threshold
            base_strength = 8.0 * exp(-effective_dist/(threshold * 0.3))
        elseif effective_dist < threshold * 2.0
            base_strength = 4.0 * exp(-effective_dist/(threshold * 0.8))
        elseif effective_dist < threshold * 3.0
            base_strength = 1.5 * exp(-effective_dist/(threshold * 1.5))
        else
            base_strength = 0.3 * exp(-effective_dist/(threshold * 3.0))
        end
        
        # Increase strength if agents are approaching each other
        if closing_speed > 0
            strength = base_strength * (1 + 2 * closing_speed)
        else
            strength = base_strength
        end
        
        adjusted_mean = copy(b1.mean)
        
        # Position adjustment proportional to urgency
        adjusted_mean[1:2] += strength * direction * 0.5
        
        # Velocity adjustment for predictive avoidance
        adjusted_mean[3:4] += strength * direction * 0.4
        
        # Lateral movement for smooth avoidance
        if effective_dist < threshold * 2.5
            lateral_dir = [-direction[2], direction[1]]
            
            # Determine which way to go around (consistent for both agents)
            lateral_sign = sign(pos1[1] * pos2[2] - pos1[2] * pos2[1])
            if abs(lateral_sign) < 0.1  # Nearly collinear
                lateral_sign = sign(pos1[1] + pos1[2] - pos2[1] - pos2[2])
            end
            
            lateral_strength = strength * 0.4 * (1 - effective_dist / (threshold * 2.5))
            adjusted_mean[3:4] += lateral_sign * lateral_dir * lateral_strength
        end
        
        # Uncertainty increases with collision risk
        uncertainty_factor = 1 + 0.05 * strength
        adjusted_cov = b1.cov * uncertainty_factor
        
        return GaussianBeliefImproved(adjusted_mean, adjusted_cov)
    else
        return b1
    end
end

"""
Enhanced goal attraction with terminal cost
"""
function compute_goal_message_improved(belief::GaussianBeliefImproved, 
                                      goal::Vector{Float64}, 
                                      iteration::Int,
                                      max_iterations::Int)
    direction = goal - belief.mean[1:2]
    dist = norm(direction)
    
    # Progressive strengthening
    base_strength = 0.15 + 0.01 * min(iteration, 20)
    
    # Terminal cost boost in final iterations
    if iteration > max_iterations - 10
        terminal_boost = 1.5 * (iteration - (max_iterations - 10)) / 10
        base_strength *= (1 + terminal_boost)
    end
    
    adjusted_mean = copy(belief.mean)
    
    if dist > 0.5  
        adjusted_mean[1:2] += base_strength * direction / sqrt(dist + 1.0)
        desired_velocity = 0.5 * direction / (dist + 0.1)
        adjusted_mean[3:4] = 0.7 * adjusted_mean[3:4] + 0.3 * desired_velocity
    else  
        adjusted_mean[1:2] += 0.05 * direction
        adjusted_mean[3:4] *= 0.5  # Brake when close
    end
    
    confidence = exp(-dist/10.0)
    adjusted_cov = belief.cov * (1 - 0.2 * confidence)
    
    return GaussianBeliefImproved(adjusted_mean, adjusted_cov)
end

"""
Single iteration of belief propagation with all improvements
"""
function belief_propagation_iteration_improved!(bp_state::BeliefPropagationStateImproved, 
                                               scenario::ScenarioConfig,
                                               max_iterations::Int=60,
                                               dt::Float64=0.1)
    n_agents, n_timesteps = size(bp_state.beliefs)
    old_beliefs = deepcopy(bp_state.beliefs)
    
    # Update momentum
    for i in 1:n_agents
        for t in 1:n_timesteps
            if bp_state.iteration > 0
                bp_state.momentum[i, t] = bp_state.beliefs[i, t].mean - old_beliefs[i, t].mean
            end
        end
    end
    
    # Adaptive damping based on convergence history
    if length(bp_state.convergence_history) > 5
        recent_conv = bp_state.convergence_history[end-4:end]
        variance = var(recent_conv)
        if variance > 10.0  # High oscillation
            bp_state.damping_factor = max(0.8, bp_state.damping_factor * 0.95)
        else
            bp_state.damping_factor = min(1.0, bp_state.damping_factor * 1.02)
        end
    end
    
    # Forward dynamics with momentum and damping
    for i in 1:n_agents
        for t in 2:n_timesteps
            dynamics_msg = compute_dynamics_message_improved(
                bp_state.beliefs[i, t-1], 
                bp_state.momentum[i, t-1],
                bp_state.damping_factor,
                dt
            )
            bp_state.beliefs[i, t] = dynamics_msg
        end
    end
    
    # Obstacle avoidance - FIXED: Added safety_margin parameter
    for i in 1:n_agents
        for t in 1:n_timesteps
            for obstacle in scenario.obstacles
                bp_state.beliefs[i, t] = compute_obstacle_message(
                    bp_state.beliefs[i, t], obstacle, 1.0  # Added safety_margin
                )
            end
        end
    end
    
    # Collision avoidance between agents - ENHANCED MULTI-PASS with safety checks
    for collision_iter in 1:4  # More iterations for stronger avoidance
        for t in 1:n_timesteps
            # Create temporary storage for updated beliefs
            updated_beliefs = deepcopy(bp_state.beliefs[:, t])
            
            # First check for any violations
            min_dist = Inf
            for i in 1:n_agents
                for j in i+1:n_agents
                    dist = norm(bp_state.beliefs[i, t].mean[1:2] - bp_state.beliefs[j, t].mean[1:2])
                    min_dist = min(min_dist, dist)
                end
            end
            
            # Adaptive collision iterations based on proximity
            extra_iters = min_dist < scenario.collision_threshold ? 2 : 0
            
            for safety_iter in 1:(1 + extra_iters)
                for i in 1:n_agents
                    collision_adjusted = updated_beliefs[i]
                    
                    # Accumulate repulsion from ALL other agents
                    total_position_adj = zeros(2)
                    total_velocity_adj = zeros(2)
                    max_strength = 0.0
                    
                    for j in 1:n_agents
                        if i != j
                            # Get repulsion from agent j
                            repulsion = compute_collision_message_improved(
                                collision_adjusted,
                                updated_beliefs[j],
                                scenario.collision_threshold
                            )
                            
                            # Calculate adjustment
                            pos_adj = repulsion.mean[1:2] - collision_adjusted.mean[1:2]
                            vel_adj = repulsion.mean[3:4] - collision_adjusted.mean[3:4]
                            
                            # Accumulate adjustments
                            total_position_adj += pos_adj
                            total_velocity_adj += vel_adj
                            max_strength = max(max_strength, norm(pos_adj))
                        end
                    end
                    
                    # Apply accumulated adjustments with damping
                    if norm(total_position_adj) > 1e-6
                        # Normalize if adjustments are too large to maintain stability
                        if norm(total_position_adj) > 2.0
                            total_position_adj = 2.0 * total_position_adj / norm(total_position_adj)
                        end
                        if norm(total_velocity_adj) > 1.0
                            total_velocity_adj = 1.0 * total_velocity_adj / norm(total_velocity_adj)
                        end
                        
                        updated_beliefs[i].mean[1:2] += total_position_adj * 0.8
                        updated_beliefs[i].mean[3:4] += total_velocity_adj * 0.6
                        updated_beliefs[i].cov *= (1 + 0.02 * max_strength)
                    end
                end
            end
            
            # Final safety check - enforce minimum separation
            for i in 1:n_agents
                for j in i+1:n_agents
                    dist = norm(updated_beliefs[i].mean[1:2] - updated_beliefs[j].mean[1:2])
                    if dist < scenario.collision_threshold * 0.9
                        # Force separation
                        direction = (updated_beliefs[i].mean[1:2] - updated_beliefs[j].mean[1:2]) / (dist + 0.001)
                        separation = (scenario.collision_threshold * 0.95 - dist) / 2
                        updated_beliefs[i].mean[1:2] += direction * separation
                        updated_beliefs[j].mean[1:2] -= direction * separation
                    end
                end
            end
            
            # Update all beliefs simultaneously
            bp_state.beliefs[:, t] = updated_beliefs
        end
    end
    
    # Goal attraction with terminal cost
    for i in 1:n_agents
        for t in 1:n_timesteps
            goal_msg = compute_goal_message_improved(
                bp_state.beliefs[i, t], 
                scenario.goals[i],
                bp_state.iteration,
                max_iterations
            )
            bp_state.beliefs[i, t] = goal_msg
        end
    end
    
    # Compute convergence
    convergence = 0.0
    for i in 1:n_agents
        for t in 1:n_timesteps
            convergence += norm(bp_state.beliefs[i, t].mean - old_beliefs[i, t].mean)
        end
    end
    
    push!(bp_state.convergence_history, convergence)
    bp_state.iteration += 1
    
    return convergence
end

"""
Create extended observable functions for Koopman lifting
"""
function create_observable_functions_improved()
    observables = Function[]
    
    # State components
    for i in 1:4
        push!(observables, b -> b.mean[i])
    end
    
    # Covariance diagonals
    for i in 1:4
        push!(observables, b -> b.cov[i, i])
    end
    
    # Additional nonlinear observables
    push!(observables, b -> tr(b.cov))
    push!(observables, b -> log(det(b.cov) + 1e-6))
    push!(observables, b -> norm(b.mean[1:2])^2)
    push!(observables, b -> norm(b.mean[3:4])^2)
    push!(observables, b -> b.mean[1:2]' * b.mean[3:4])
    push!(observables, b -> b.mean[1]^2 + b.mean[2]^2)
    
    # Higher-order observables for better approximation
    push!(observables, b -> b.mean[1] * b.mean[3])  # x * vx
    push!(observables, b -> b.mean[2] * b.mean[4])  # y * vy
    push!(observables, b -> norm(b.mean[1:2])^3)    # Position cubed norm
    
    return observables
end

"""
Analyze Koopman eigenvalue structure
"""
function analyze_koopman_spectrum(K::Matrix{Float64})
    eigenvals = eigvals(K)
    eigenvecs = eigvecs(K)
    
    # Compute spectral properties
    spectral_radius = maximum(abs.(eigenvals))
    
    # Separate real and complex eigenvalues
    real_eigs = filter(λ -> abs(imag(λ)) < 1e-10, eigenvals)
    complex_pairs = filter(λ -> abs(imag(λ)) >= 1e-10, eigenvals)
    
    # Find dominant modes
    sorted_indices = sortperm(abs.(eigenvals), rev=true)
    dominant_eigs = eigenvals[sorted_indices[1:min(5, length(eigenvals))]]
    
    # Stability analysis
    stable_eigs = count(λ -> abs(λ) < 1.0, eigenvals)
    marginal_eigs = count(λ -> abs(abs(λ) - 1.0) < 0.05, eigenvals)
    unstable_eigs = count(λ -> abs(λ) > 1.0, eigenvals)
    
    println("\n" * "="^60)
    println("KOOPMAN OPERATOR SPECTRAL ANALYSIS")
    println("="^60)
    
    println("\n📊 Spectral Properties:")
    println("  • Dimension: $(size(K, 1))×$(size(K, 2))")
    println("  • Spectral radius: $(round(spectral_radius, digits=4))")
    println("  • Condition number: $(round(cond(K), digits=2))")
    
    println("\n🔬 Eigenvalue Distribution:")
    println("  • Stable (|λ| < 1): $stable_eigs")
    println("  • Marginal (|λ| ≈ 1): $marginal_eigs")
    println("  • Unstable (|λ| > 1): $unstable_eigs")
    println("  • Real eigenvalues: $(length(real_eigs))")
    println("  • Complex pairs: $(length(complex_pairs)÷2)")
    
    println("\n🎯 Dominant Modes:")
    for (i, λ) in enumerate(dominant_eigs)
        println("  $i. λ = $(round(real(λ), digits=3)) + $(round(imag(λ), digits=3))i, " *
                "|λ| = $(round(abs(λ), digits=3))")
    end
    
    # Create eigenvalue visualization
    p = scatter(real(eigenvals), imag(eigenvals),
                title="Koopman Eigenvalue Spectrum",
                xlabel="Real Part", ylabel="Imaginary Part",
                markersize=8, color=:red, label="Eigenvalues",
                size=(700, 700), legend=:topright,
                grid=true, gridalpha=0.3)
    
    # Add unit circle
    θ = LinRange(0, 2π, 100)
    plot!(p, cos.(θ), sin.(θ), color=:black, linestyle=:dash, 
          alpha=0.5, label="Unit Circle", linewidth=2)
    
    # Add stability regions
    plot!(p, 0.95*cos.(θ), 0.95*sin.(θ), color=:green, linestyle=:dot,
          alpha=0.3, label="Stable Region (ρ=0.95)", linewidth=1)
    
    # Highlight dominant eigenvalues
    scatter!(p, real(dominant_eigs), imag(dominant_eigs),
            markersize=12, color=:blue, marker=:star, 
            label="Dominant Modes", alpha=0.7)
    
    return eigenvals, p
end

"""
Learn Koopman operator with regularization options
"""
function learn_koopman_operator_improved(belief_trajectories, obs_funcs; 
                                        λ=1e-3, 
                                        stability_threshold=0.95,
                                        method=:ridge)
    X = []
    Y = []
    
    for trajectory in belief_trajectories
        for t in 1:length(trajectory)-1
            x_t = lift_to_observables_improved(trajectory[t], obs_funcs)
            x_tp1 = lift_to_observables_improved(trajectory[t+1], obs_funcs)
            
            push!(X, x_t)
            push!(Y, x_tp1)
        end
    end
    
    X = hcat(X...)
    Y = hcat(Y...)
    
    n_obs = size(X, 1)
    
    # Choose regularization method
    if method == :ridge
        # Ridge regression
        K = Y * X' * inv(X * X' + λ * I + 0.01 * Diagonal(ones(n_obs)))
    elseif method == :truncated_svd
        # Truncated SVD
        U, S, V = svd(X')
        keep = S .> λ * maximum(S)
        K = Y * V[:, keep] * Diagonal(1 ./ S[keep]) * U[:, keep]'
    else
        error("Unknown regularization method: $method")
    end
    
    # Ensure stability
    eigenvals = eigvals(K)
    max_eigenval = maximum(abs.(eigenvals))
    if max_eigenval > stability_threshold
        K = stability_threshold * K / max_eigenval
        println("  ⚠️ Koopman operator scaled for stability")
    end
    
    return K
end

"""
Run Koopman-enhanced belief propagation with all improvements
"""
function run_koopman_enhanced_bp_improved!(kbp::KoopmanEnhancedBPImproved, 
                                          scenario::ScenarioConfig,
                                          max_iters::Int=60;
                                          early_termination::Bool=true,
                                          analyze_spectrum::Bool=true)
    
    n_agents = scenario.n_agents
    n_timesteps = scenario.n_timesteps
    
    for iter in 1:max_iters
        if iter <= kbp.warmup_iters
            # Warmup phase: standard BP
            conv = belief_propagation_iteration_improved!(kbp.bp_state, scenario, max_iters)
            
            trajectory = [kbp.bp_state.beliefs[i, 1] for i in 1:n_agents]
            push!(kbp.trajectory_buffer, trajectory)
            
            # Learn Koopman operator after warmup
            if iter == kbp.warmup_iters && !kbp.learned
                println("\n🎓 Learning Koopman operator...")
                
                agent_trajectories = []
                for i in 1:n_agents
                    traj = [kbp.trajectory_buffer[t][i] for t in 1:length(kbp.trajectory_buffer)]
                    push!(agent_trajectories, traj)
                end
                
                kbp.koopman_op = learn_koopman_operator_improved(
                    agent_trajectories, kbp.obs_funcs, method=:ridge
                )
                kbp.learned = true
                
                # Analyze spectrum if requested
                if analyze_spectrum
                    eigenvals, spectrum_plot = analyze_koopman_spectrum(kbp.koopman_op)
                    push!(kbp.eigenvalue_history, eigenvals)
                    display(spectrum_plot)
                    savefig(spectrum_plot, "koopman_spectrum_$(scenario.scenario_name).png")
                end
                
                eigenvals = eigvals(kbp.koopman_op)
                println("✓ Koopman learned! Spectral radius: $(round(maximum(abs.(eigenvals)), digits=3))")
                kbp.blend_factor = 0.4  # Increased initial blend factor
            end
            
        else
            # Enhanced phase: BP + Koopman
            old_beliefs = deepcopy(kbp.bp_state.beliefs)
            conv = belief_propagation_iteration_improved!(kbp.bp_state, scenario, max_iters)
            
            # Apply Koopman predictions with sparse updates
            if iter % 2 == 0  # Sparse Koopman updates for efficiency
                for i in 1:n_agents
                    for t in 1:min(5, n_timesteps)
                        z = lift_to_observables_improved(old_beliefs[i, t], kbp.obs_funcs)
                        z_pred = kbp.koopman_op * z
                        
                        koopman_belief = reconstruct_belief_improved(z_pred, old_beliefs[i, t])
                        
                        # Enhanced adaptive blending
                        α = kbp.blend_factor * (1 + 0.5 * exp(-conv))
                        α = min(0.6, α)  # Allow stronger Koopman influence
                        
                        kbp.bp_state.beliefs[i, t].mean = 
                            (1-α) * kbp.bp_state.beliefs[i, t].mean + α * koopman_belief.mean
                        kbp.bp_state.beliefs[i, t].cov = 
                            (1-α) * kbp.bp_state.beliefs[i, t].cov + α * koopman_belief.cov
                    end
                end
            end
            
            # More aggressive adaptive blending
            if conv < 1.0
                kbp.blend_factor = min(0.6, kbp.blend_factor * 1.15)
            elseif conv > 10.0
                kbp.blend_factor = max(0.1, kbp.blend_factor * 0.9)
            end
            
            push!(kbp.blend_history, kbp.blend_factor)
        end
        
        # Progress reporting
        if iter % 5 == 0
            avg_dist = 0.0
            for i in 1:n_agents
                avg_dist += norm(kbp.bp_state.beliefs[i, 1].mean[1:2] - scenario.goals[i])
            end
            avg_dist /= n_agents
            
            println("Iter $iter: conv=$(round(conv, digits=2)), " *
                   "blend=$(round(kbp.blend_factor, digits=2)), " *
                   "avg_dist=$(round(avg_dist, digits=2)), " *
                   "damping=$(round(kbp.bp_state.damping_factor, digits=2))")
        end
        
        # Early termination conditions
        if early_termination
            all_close = true
            for i in 1:n_agents
                if norm(kbp.bp_state.beliefs[i, 1].mean[1:2] - scenario.goals[i]) > 0.5
                    all_close = false
                    break
                end
            end
            
            if all_close && conv < 5.0
                println("✓ Early termination: All agents at goals (iteration $iter)")
                break
            end
        end
        
        if conv < 0.01
            println("✓ Converged in $iter iterations!")
            break
        end
    end
    
    return kbp.bp_state.beliefs
end

"""
Lift belief to observable space
"""
function lift_to_observables_improved(belief::GaussianBeliefImproved, obs_funcs)
    return [f(belief) for f in obs_funcs]
end

"""
Reconstruct belief from Koopman prediction
"""
function reconstruct_belief_improved(z_pred::Vector{Float64}, original::GaussianBeliefImproved)
    pred_mean = z_pred[1:4]
    pred_variances = abs.(z_pred[5:8]) .+ 0.01
    pred_cov = Diagonal(pred_variances)
    
    final_mean = 0.8 * pred_mean + 0.2 * original.mean
    final_cov = 0.8 * Matrix(pred_cov) + 0.2 * original.cov
    
    return GaussianBeliefImproved(final_mean, final_cov)
end

"""
Create animated GIF of agent trajectories with obstacles
"""
function create_trajectory_animation(kbp::KoopmanEnhancedBPImproved,
                                    scenario::ScenarioConfig,
                                    output_filename::String="trajectories.gif";
                                    fps::Int=15,
                                    show_trails::Bool=true)
    
    n_agents = scenario.n_agents
    
    # Re-run simulation to capture all frames
    println("\n🎬 Generating animation...")
    
    kbp_anim = initialize_koopman_bp_improved(scenario, warmup=kbp.warmup_iters)
    frames = []
    
    # Capture initial state
    push!(frames, [kbp_anim.bp_state.beliefs[i, 1].mean[1:2] for i in 1:n_agents])
    
    # Run simulation and capture each iteration
    for iter in 1:60
        if iter <= kbp_anim.warmup_iters
            belief_propagation_iteration_improved!(kbp_anim.bp_state, scenario, 60)
            
            if iter == kbp_anim.warmup_iters && !kbp_anim.learned
                # Learn Koopman
                trajectory_buffer = []
                for t in 1:iter
                    push!(trajectory_buffer, [kbp_anim.bp_state.beliefs[i, 1] for i in 1:n_agents])
                end
                
                agent_trajectories = []
                for i in 1:n_agents
                    traj = [trajectory_buffer[t][i] for t in 1:length(trajectory_buffer)]
                    push!(agent_trajectories, traj)
                end
                
                kbp_anim.koopman_op = learn_koopman_operator_improved(agent_trajectories, kbp_anim.obs_funcs)
                kbp_anim.learned = true
                kbp_anim.blend_factor = 0.4
            end
        else
            old_beliefs = deepcopy(kbp_anim.bp_state.beliefs)
            conv = belief_propagation_iteration_improved!(kbp_anim.bp_state, scenario, 60)
            
            if kbp_anim.koopman_op !== nothing && iter % 2 == 0
                for i in 1:n_agents
                    for t in 1:min(5, scenario.n_timesteps)
                        z = lift_to_observables_improved(old_beliefs[i, t], kbp_anim.obs_funcs)
                        z_pred = kbp_anim.koopman_op * z
                        
                        koopman_belief = reconstruct_belief_improved(z_pred, old_beliefs[i, t])
                        
                        α = kbp_anim.blend_factor * (1 + 0.5 * exp(-conv))
                        α = min(0.6, α)
                        
                        kbp_anim.bp_state.beliefs[i, t].mean = 
                            (1-α) * kbp_anim.bp_state.beliefs[i, t].mean + α * koopman_belief.mean
                        kbp_anim.bp_state.beliefs[i, t].cov = 
                            (1-α) * kbp_anim.bp_state.beliefs[i, t].cov + α * koopman_belief.cov
                    end
                end
                
                if conv < 1.0
                    kbp_anim.blend_factor = min(0.6, kbp_anim.blend_factor * 1.15)
                elseif conv > 10.0
                    kbp_anim.blend_factor = max(0.1, kbp_anim.blend_factor * 0.9)
                end
            end
        end
        
        push!(frames, [kbp_anim.bp_state.beliefs[i, 1].mean[1:2] for i in 1:n_agents])
    end
    
    # Create animation
    colors = [:blue, :red, :green, :orange, :purple, :cyan, :brown, :pink, 
              :olive, :navy, :teal, :maroon]
    
    anim = @animate for (frame_idx, positions) in enumerate(frames)
        plot(xlim=(-8, 8), ylim=(-8, 8),
             aspect_ratio=:equal,
             title="$(scenario.scenario_name) - Iteration $(frame_idx-1)",
             xlabel="X (m)", ylabel="Y (m)",
             size=(800, 800),
             legend=(n_agents <= 6 ? :outertopright : false),
             background_color=:white,
             grid=true, gridalpha=0.2)
        
        # Draw obstacles
        for obs in scenario.obstacles
            if obs.type == :circle
                θ = LinRange(0, 2π, 50)
                obs_x = obs.position[1] .+ obs.radius * cos.(θ)
                obs_y = obs.position[2] .+ obs.radius * sin.(θ)
                plot!(obs_x, obs_y, fill=true, fillalpha=0.3, 
                     color=:gray, label="")
            elseif obs.type == :rectangle
                rect_x = [obs.position[1] - obs.dimensions[1]/2,
                         obs.position[1] + obs.dimensions[1]/2,
                         obs.position[1] + obs.dimensions[1]/2,
                         obs.position[1] - obs.dimensions[1]/2,
                         obs.position[1] - obs.dimensions[1]/2]
                rect_y = [obs.position[2] - obs.dimensions[2]/2,
                         obs.position[2] - obs.dimensions[2]/2,
                         obs.position[2] + obs.dimensions[2]/2,
                         obs.position[2] + obs.dimensions[2]/2,
                         obs.position[2] - obs.dimensions[2]/2]
                plot!(rect_x, rect_y, fill=true, fillalpha=0.3,
                     color=:gray, label="")
            end
        end
        
        # Draw goals
        for i in 1:n_agents
            scatter!([scenario.goals[i][1]], [scenario.goals[i][2]],
                    color=colors[mod1(i, length(colors))], 
                    marker=:star, markersize=15,
                    alpha=0.4, label="")
        end
        
        # Draw trails
        if show_trails && frame_idx > 1
            trail_length = min(15, frame_idx)
            for i in 1:n_agents
                trail_start = max(1, frame_idx - trail_length)
                trail_x = [frames[t][i][1] for t in trail_start:frame_idx]
                trail_y = [frames[t][i][2] for t in trail_start:frame_idx]
                
                plot!(trail_x, trail_y, 
                     color=colors[mod1(i, length(colors))],
                     alpha=0.4, linewidth=2, label="")
            end
        end
        
        # Draw agents
        for i in 1:n_agents
            scatter!([positions[i][1]], [positions[i][2]],
                    color=colors[mod1(i, length(colors))],
                    markersize=10,
                    markerstrokewidth=2, markerstrokecolor=:white,
                    label=(frame_idx == 1 && n_agents <= 6 ? "Agent $i" : ""))
        end
        
        # Status indicator
        if frame_idx <= kbp.warmup_iters + 1
            annotate!(-7, 7, text("Warmup Phase", 11, :gray, :left))
        else
            annotate!(-7, 7, text("Koopman-Enhanced", 11, :blue, :left))
        end
    end
    
    gif(anim, output_filename, fps=fps)
    println("✓ Animation saved as '$output_filename'")
    
    return anim
end

"""
Create comprehensive visualization dashboard
"""
function create_comprehensive_visualization(kbp::KoopmanEnhancedBPImproved, 
                                          scenario::ScenarioConfig)
    
    n_agents = scenario.n_agents
    
    # 1. Final positions plot
    p1 = plot(xlim=(-8, 8), ylim=(-8, 8), aspect_ratio=:equal,
              title="Final Agent Positions - $(scenario.scenario_name)",
              size=(600, 600), legend=:outertopright)
    
    colors = [:blue, :red, :green, :orange, :purple, :cyan, :brown, :pink,
              :olive, :navy, :teal, :maroon]
    
    # Draw obstacles
    for obs in scenario.obstacles
        if obs.type == :circle
            θ = LinRange(0, 2π, 50)
            obs_x = obs.position[1] .+ obs.radius * cos.(θ)
            obs_y = obs.position[2] .+ obs.radius * sin.(θ)
            plot!(p1, obs_x, obs_y, fill=true, fillalpha=0.3, 
                 color=:gray, label="")
        elseif obs.type == :rectangle
            rect_x = [obs.position[1] - obs.dimensions[1]/2,
                     obs.position[1] + obs.dimensions[1]/2,
                     obs.position[1] + obs.dimensions[1]/2,
                     obs.position[1] - obs.dimensions[1]/2,
                     obs.position[1] - obs.dimensions[1]/2]
            rect_y = [obs.position[2] - obs.dimensions[2]/2,
                     obs.position[2] - obs.dimensions[2]/2,
                     obs.position[2] + obs.dimensions[2]/2,
                     obs.position[2] + obs.dimensions[2]/2,
                     obs.position[2] - obs.dimensions[2]/2]
            plot!(p1, rect_x, rect_y, fill=true, fillalpha=0.3,
                 color=:gray, label="")
        end
    end
    
    for i in 1:n_agents
        initial_pos = scenario.initial_positions[i]
        final_pos = kbp.bp_state.beliefs[i, 1].mean[1:2]
        
        plot!(p1, [initial_pos[1], final_pos[1]], [initial_pos[2], final_pos[2]],
              color=colors[mod1(i, length(colors))], linewidth=2, alpha=0.6, label="")
        
        scatter!(p1, [initial_pos[1]], [initial_pos[2]], 
                color=colors[mod1(i, length(colors))],
                markersize=8, marker=:circle, 
                label=(n_agents <= 8 ? "Agent $i" : ""))
        scatter!(p1, [final_pos[1]], [final_pos[2]],
                color=colors[mod1(i, length(colors))], 
                marker=:square, markersize=10, label="")
        scatter!(p1, [scenario.goals[i][1]], [scenario.goals[i][2]],
                color=colors[mod1(i, length(colors))], 
                marker=:star, markersize=12, alpha=0.5, label="")
    end
    
    # 2. Multi-scale convergence plot
    p2 = plot(kbp.bp_state.convergence_history,
              title="Convergence History",
              xlabel="Iteration", ylabel="Belief Change",
              linewidth=2, color=:blue, label="Convergence",
              yscale=:log10, size=(600, 400),
              legend=:topright)
    
    vline!(p2, [kbp.warmup_iters], color=:red, linestyle=:dash,
           linewidth=2, label="Koopman Learned")
    
    # Add blend history on same plot (normalized for visibility)
    if !isempty(kbp.blend_history)
        # Normalize blend history to match convergence scale
        max_conv = maximum(kbp.bp_state.convergence_history)
        min_conv = minimum(kbp.bp_state.convergence_history[kbp.bp_state.convergence_history .> 0])
        normalized_blend = kbp.blend_history .* (max_conv / maximum(kbp.blend_history))
        
        plot!(p2, kbp.warmup_iters+1:length(kbp.blend_history)+kbp.warmup_iters,
              normalized_blend, color=:green, linewidth=2,
              label="Blend Factor (scaled)", linestyle=:dash)
    end
    
    # 3. Goal achievement bar chart
    p3 = plot(title="Distance to Goals", xlabel="Agent", ylabel="Distance (m)",
              size=(600, 400), legend=false)
    
    distances = Float64[]
    for i in 1:n_agents
        dist = norm(kbp.bp_state.beliefs[i, 1].mean[1:2] - scenario.goals[i])
        push!(distances, dist)
    end
    
    bar!(p3, 1:n_agents, distances, 
         color=colors[1:min(n_agents, length(colors))],
         alpha=0.7, ylims=(0, maximum(distances)*1.2))
    hline!(p3, [0.5], color=:red, linestyle=:dash, linewidth=2, alpha=0.5)
    
    # 4. Performance metrics
    p4 = plot(title="Performance Metrics", size=(600, 400),
              showaxis=false, grid=false, legend=false)
    
    metrics_text = """
    Scenario: $(scenario.scenario_name)
    Agents: $(n_agents)
    Iterations: $(length(kbp.bp_state.convergence_history))
    
    Goal Achievement:
    • Mean dist: $(round(mean(distances), digits=3)) m
    • Max dist: $(round(maximum(distances), digits=3)) m
    • Success rate: $(round(100*count(d -> d < 0.5, distances)/n_agents, digits=1))%
    
    Convergence:
    • Initial: $(round(kbp.bp_state.convergence_history[1], digits=2))
    • Final: $(round(kbp.bp_state.convergence_history[end], digits=2))
    • Reduction: $(round((1 - kbp.bp_state.convergence_history[end]/kbp.bp_state.convergence_history[1])*100, digits=1))%
    """
    
    annotate!(p4, 0.5, 0.5, text(metrics_text, 10, :left))
    
    combined = plot(p1, p2, p3, p4,
                   layout=@layout([a{0.5w,0.5h} b{0.5w,0.5h}; 
                                   c{0.5w,0.5h} d{0.5w,0.5h}]),
                   size=(1200, 1000),
                   plot_title="Koopman-Enhanced BP Results: $(scenario.scenario_name)")
    
    return combined
end

"""
Comprehensive performance analysis
"""
function analyze_performance(kbp::KoopmanEnhancedBPImproved, scenario::ScenarioConfig)
    println("\n" * "="^60)
    println("COMPREHENSIVE PERFORMANCE ANALYSIS")
    println("="^60)
    
    n_agents = scenario.n_agents
    
    # Goal achievement analysis
    distances = Float64[]
    for i in 1:n_agents
        dist = norm(kbp.bp_state.beliefs[i, 1].mean[1:2] - scenario.goals[i])
        push!(distances, dist)
    end
    
    println("\n📍 Goal Achievement:")
    println("  • Mean distance: $(round(mean(distances), digits=3)) m")
    println("  • Std deviation: $(round(std(distances), digits=3)) m")
    println("  • Min/Max: $(round(minimum(distances), digits=3)) / $(round(maximum(distances), digits=3)) m")
    println("  • Success rate (< 0.5m): $(round(100*count(d -> d < 0.5, distances)/n_agents, digits=1))%")
    
    # Convergence analysis
    conv_history = kbp.bp_state.convergence_history
    println("\n📈 Convergence Analysis:")
    println("  • Total iterations: $(length(conv_history))")
    println("  • Initial convergence: $(round(conv_history[1], digits=2))")
    println("  • Final convergence: $(round(conv_history[end], digits=2))")
    println("  • Reduction: $(round((1 - conv_history[end]/conv_history[1])*100, digits=1))%")
    
    if length(conv_history) > 20
        # Find convergence rate
        mid_point = length(conv_history) ÷ 2
        early_mean = mean(conv_history[1:10])
        late_mean = mean(conv_history[mid_point:mid_point+10])
        conv_rate = log(late_mean / early_mean) / mid_point
        println("  • Convergence rate: $(round(conv_rate, digits=4))")
    end
    
    # Collision safety
    min_dist = Inf
    for i in 1:n_agents
        for j in i+1:n_agents
            pos_i = kbp.bp_state.beliefs[i, 1].mean[1:2]
            pos_j = kbp.bp_state.beliefs[j, 1].mean[1:2]
            dist = norm(pos_i - pos_j)
            min_dist = min(min_dist, dist)
        end
    end
    
    println("\n🛡️ Safety Metrics:")
    println("  • Min agent separation: $(round(min_dist, digits=2)) m")
    println("  • Safety margin: $(round(min_dist/scenario.collision_threshold, digits=2))x threshold")
    
    # Koopman contribution
    if kbp.koopman_op !== nothing
        eigenvals = eigvals(kbp.koopman_op)
        println("\n🔬 Koopman Contribution:")
        println("  • Learned at iteration: $(kbp.warmup_iters)")
        println("  • Spectral radius: $(round(maximum(abs.(eigenvals)), digits=4))")
        println("  • Average blend factor: $(round(mean(kbp.blend_history), digits=3))")
        println("  • Final blend factor: $(round(kbp.blend_factor, digits=3))")
    end
    
    # Computational efficiency
    println("\n⚡ Efficiency Metrics:")
    println("  • Warmup iterations: $(kbp.warmup_iters)")
    println("  • Total iterations: $(length(conv_history))")
    println("  • Iterations after Koopman: $(length(conv_history) - kbp.warmup_iters)")
    
    if kbp.learned
        pre_koopman_conv = conv_history[1:kbp.warmup_iters]
        post_koopman_conv = conv_history[kbp.warmup_iters+1:end]
        
        if !isempty(post_koopman_conv)
            speedup = mean(diff(pre_koopman_conv)) / mean(diff(post_koopman_conv))
            println("  • Convergence speedup: $(round(abs(speedup), digits=2))x")
        end
    end
end

"""
Run complete simulation with specified scenario
"""
function run_simulation_scenario(scenario_type::String="circle_swap"; 
                               n_agents::Int=6,
                               analyze::Bool=true,
                               animate::Bool=true)
    
    println("\n" * "="^60)
    println("KOOPMAN-ENHANCED BELIEF PROPAGATION")
    println("="^60)
    
    # Create scenario
    scenario = create_scenario(scenario_type, n_agents)
    println("\n🎯 Running scenario: $(scenario.scenario_name)")
    println("  • Agents: $(scenario.n_agents)")
    println("  • Obstacles: $(length(scenario.obstacles))")
    println("  • Timesteps: $(scenario.n_timesteps)")
    
    # Initialize and run
    kbp = initialize_koopman_bp_improved(scenario, warmup=10)
    final_beliefs = run_koopman_enhanced_bp_improved!(
        kbp, scenario, 60, 
        early_termination=true, 
        analyze_spectrum=analyze
    )
    
    # Analysis
    if analyze
        analyze_performance(kbp, scenario)
    end
    
    # Visualization
    viz = create_comprehensive_visualization(kbp, scenario)
    display(viz)
    savefig(viz, "results_$(scenario.scenario_name).png")
    
    # Animation
    if animate
        anim = create_trajectory_animation(kbp, scenario, 
                                          "animation_$(scenario.scenario_name).gif",
                                          fps=15, show_trails=true)
    end
    
    return kbp, scenario
end

"""
Run experiments across different scenarios
"""
function run_batch_experiments()
    scenarios = ["circle_swap", "obstacle_field", "narrow_passage", "dense_swarm"]
    results = Dict()
    
    println("\n" * "="^60)
    println("RUNNING BATCH EXPERIMENTS")
    println("="^60)
    
    for scenario_type in scenarios
        println("\n\n🔬 Testing: $scenario_type")
        
        # Determine agent count based on scenario
        n_agents = scenario_type == "dense_swarm" ? 12 : 6
        
        kbp, scenario = run_simulation_scenario(
            scenario_type, 
            n_agents=n_agents,
            analyze=true,
            animate=true
        )
        
        results[scenario_type] = (kbp=kbp, scenario=scenario)
    end
    
    # Comparative analysis
    println("\n\n" * "="^60)
    println("COMPARATIVE ANALYSIS")
    println("="^60)
    
    println("\n📊 Success Rates:")
    for (name, (kbp, scenario)) in results
        distances = Float64[]
        for i in 1:scenario.n_agents
            dist = norm(kbp.bp_state.beliefs[i, 1].mean[1:2] - scenario.goals[i])
            push!(distances, dist)
        end
        success_rate = round(100*count(d -> d < 0.5, distances)/scenario.n_agents, digits=1)
        println("  • $name: $success_rate%")
    end
    
    println("\n⏱️ Convergence Speed:")
    for (name, (kbp, scenario)) in results
        iters = length(kbp.bp_state.convergence_history)
        println("  • $name: $iters iterations")
    end
    
    return results
end
end

# ============================================
# EXECUTION
# ============================================

# Run single scenario with detailed analysis
println("\n🚀 Starting Enhanced Koopman-BP Simulation...")

# Test different scenarios
# scenario_type = "circle_swap"      # Original scenario - no obstacles
# scenario_type = "obstacle_field"   # Navigate around 3 obstacles
# scenario_type = "narrow_passage"    # Pass through bottleneck
# scenario_type = "dense_swarm"       # Many agents, no obstacles

scenario_type = "circle_swap"  # Test the simplified bottleneck

kbp_result, scenario_result = run_simulation_scenario(
    scenario_type,
    n_agents=6,
    analyze=true,
    animate=true
)

# Uncomment to run all scenarios
# results = run_batch_experiments()

println("\n✅ Enhanced simulation complete!")
println("   • Results saved: results_$(scenario_result.scenario_name).png")
println("   • Animation saved: animation_$(scenario_result.scenario_name).gif")
println("   • Spectrum analysis: koopman_spectrum_$(scenario_result.scenario_name).png")
