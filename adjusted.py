## x˙=αx(1−Kx​)−βxy-hx


import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint

# -------------------------------
# Lotka–Volterra Model Definition
# -------------------------------

def lotka_volterra(state, t, alpha, beta, delta, gamma, k, h):
    x, y = state
    dxdt = alpha * x * (1 - x / k) - beta * x * y - h * x
    dydt = delta * x * y - gamma * y
    return [dxdt, dydt]


# -------------------------------------------
# Simulation + Plotting Function
# -------------------------------------------

def simulate_lv(alpha=0.631, beta=0.037, delta=0.105, gamma=2.492, k=100,
                h=0.01, x0=22, y0=20, t_max=50, num_points=1000):
    
    # Time array
    t = np.linspace(0, t_max, num_points)
    
    # Initial state
    init_state = [x0, y0]
    
    # Solve ODE
    sol = odeint(lotka_volterra, init_state, t, args=(alpha, beta, delta, gamma, k, h))
    x = sol[:, 0]
    y = sol[:, 1]
    
    # -------------------------
    # Plot 1: Time Series
    # -------------------------
    plt.figure(figsize=(12, 5))
    plt.plot(t, x, label="Rats (x)")
    plt.plot(t, y, label="Owls (y)")
    plt.xlabel("Time / Years")
    plt.ylabel("Population / 000s")
    plt.title("Adjusted Lotka–Volterra Time Plot")
    plt.legend()
    plt.grid(True)
    plt.show()
    
    # -------------------------
    # Plot 2: Phase Plane
    # -------------------------
    plt.figure(figsize=(6, 6))
    plt.plot(x, y)
    plt.xlabel("Rat Population (x) / 000s")
    plt.ylabel("Owl Population (y) / 000s")
    plt.title("Adjusted Phase Plane (Owls vs Rats)")
    plt.grid(True)
    plt.show()


# -------------------------------------------
# Example Usage
# -------------------------------------------

simulate_lv(
    alpha=2.8, ## growth term in absence of predators
    beta=1.5,  ## death of rats caused by owls 
    delta=0.086, 
    gamma=0.93,  
    k=110,
    h=0.5,
    x0=30, 
    y0=2.9,  
    t_max=35,
)