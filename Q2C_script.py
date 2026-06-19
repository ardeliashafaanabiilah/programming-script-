"""
Q2C - Kinetic Simulation with Non-Competitive Allosteric Inhibition
UAS BISB211605 Systems Biology

Pathway:
  X --[v1]--> A --[v2]--> B --[v3]--> P
                 --[v4]--> Byproduct

Rate laws:
  v1 = (V1max * X) / [(Km1 + X) * (1 + P/Ki)]  <- non-competitive inhibition by P
  v2 = k2 * A
  v3 = k3 * B
  v4 = k4 * A

ODEs (from stoichiometric matrix):
  d[A]/dt = v1 - v2 - v4
  d[B]/dt = v2 - v3
  d[P]/dt = v3
"""

import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ============================================================
# PARAMETERS (given in exam)
# ============================================================
V1max = 5.0   # max rate of v1
Km1   = 2.0   # Michaelis constant for v1
Ki    = 3.0   # inhibition constant
X     = 10.0  # external substrate (constant)
k2    = 1.0   # A -> B
k3    = 0.8   # B -> P
k4    = 0.3   # A -> Byproduct

# ============================================================
# ODE SYSTEM
# ============================================================
def system(t, y):
    A, B, P = y
    v1 = (V1max * X) / ((Km1 + X) * (1 + P / Ki))
    v2 = k2 * A
    v3 = k3 * B
    v4 = k4 * A
    dAdt = v1 - v2 - v4
    dBdt = v2 - v3
    dPdt = v3
    return [dAdt, dBdt, dPdt]

# ============================================================
# INITIAL CONDITIONS & INTEGRATION
# ============================================================
y0 = [0.0, 0.0, 0.0]   # A=0, B=0, P=0 at t=0
t_span = (0, 60)
t_eval = np.linspace(0, 60, 1000)

sol = solve_ivp(system, t_span, y0, t_eval=t_eval, method="RK45", rtol=1e-8, atol=1e-10)
t = sol.t
A, B, P = sol.y

# Compute flux rates over time
v1_arr = (V1max * X) / ((Km1 + X) * (1 + P / Ki))
v2_arr = k2 * A
v3_arr = k3 * B
v4_arr = k4 * A

# ============================================================
# STEADY-STATE VALUES
# ============================================================
print("=" * 50)
print("SIMULATION RESULTS")
print("=" * 50)
print(f"\nSteady-state concentrations (at t = {t[-1]:.0f}):")
print(f"  [A]_ss = {A[-1]:.4f}")
print(f"  [B]_ss = {B[-1]:.4f}")
print(f"  [P]_ss = {P[-1]:.4f}")
print(f"\nSteady-state flux rates:")
print(f"  v1 (with inhibition)    = {v1_arr[-1]:.4f}")
print(f"  v1 (without inhibition) = {V1max*X/(Km1+X):.4f}")
print(f"  v2 = {v2_arr[-1]:.4f}")
print(f"  v3 = {v3_arr[-1]:.4f}")
print(f"  v4 = {v4_arr[-1]:.4f}")
print(f"\nInhibition effect: v1 reduced by {((V1max*X/(Km1+X) - v1_arr[-1])/(V1max*X/(Km1+X))*100):.1f}%")

# ============================================================
# FIGURE
# ============================================================
fig = plt.figure(figsize=(12, 8))
fig.patch.set_facecolor('#f8f9fa')
gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.35)

colors = {'A': '#2196F3', 'B': '#FF5722', 'P': '#4CAF50'}

# --- Panel 1: Metabolite concentrations ---
ax1 = fig.add_subplot(gs[0, :])
ax1.plot(t, A, color=colors['A'], lw=2.5, label='[A] - Intermediate A')
ax1.plot(t, B, color=colors['B'], lw=2.5, label='[B] - Intermediate B')
ax1.plot(t, P, color=colors['P'], lw=2.5, label='[P] - Product P')
# Steady-state dashed lines
for val, col, lbl in [(A[-1], colors['A'], f"[A]_ss={A[-1]:.3f}"),
                       (B[-1], colors['B'], f"[B]_ss={B[-1]:.3f}"),
                       (P[-1], colors['P'], f"[P]_ss={P[-1]:.2f}")]:
    ax1.axhline(val, linestyle='--', color=col, alpha=0.4, lw=1.2)
ax1.set_xlabel("Time (a.u.)")
ax1.set_ylabel("Concentration (a.u.)")
ax1.set_title("Metabolite Concentrations Over Time\n(With Non-Competitive Feedback Inhibition of v1 by P)", fontsize=11, fontweight='bold')
ax1.legend(loc='center right', fontsize=9)
ax1.set_facecolor('white')
ax1.grid(alpha=0.3)

# --- Panel 2: Flux rates ---
ax2 = fig.add_subplot(gs[1, 0])
ax2.plot(t, v1_arr, color='#9C27B0', lw=2.2, label='v1 (inhibited)')
ax2.plot(t, v2_arr, color=colors['A'],  lw=2.2, label='v2 (A→B)')
ax2.plot(t, v3_arr, color=colors['B'],  lw=2.2, label='v3 (B→P)')
ax2.plot(t, v4_arr, color='#FF9800',    lw=2.2, label='v4 (A→Bypass)', linestyle='--')
v1_uninhibited = V1max * X / (Km1 + X)
ax2.axhline(v1_uninhibited, linestyle=':', color='#9C27B0', alpha=0.5, lw=1.5, label=f'v1 (no inhibition) = {v1_uninhibited:.2f}')
ax2.set_xlabel("Time (a.u.)")
ax2.set_ylabel("Flux rate (a.u.)")
ax2.set_title("Reaction Flux Rates Over Time", fontsize=10, fontweight='bold')
ax2.legend(fontsize=8)
ax2.set_facecolor('white')
ax2.grid(alpha=0.3)

# --- Panel 3: v1 inhibition vs P concentration ---
ax3 = fig.add_subplot(gs[1, 1])
P_range = np.linspace(0, max(P)*1.1, 300)
v1_vs_P = (V1max * X) / ((Km1 + X) * (1 + P_range / Ki))
ax3.plot(P_range, v1_vs_P, color='#9C27B0', lw=2.5)
ax3.scatter([P[-1]], [v1_arr[-1]], color='red', zorder=5, s=60, label=f'Steady state\nP={P[-1]:.1f}, v1={v1_arr[-1]:.3f}')
ax3.axhline(v1_uninhibited, linestyle='--', color='gray', lw=1.2, label=f'Uninhibited v1 = {v1_uninhibited:.2f}')
ax3.set_xlabel("[P] concentration")
ax3.set_ylabel("v1 rate")
ax3.set_title("v1 Inhibition by Product P\n(Non-Competitive)", fontsize=10, fontweight='bold')
ax3.legend(fontsize=8)
ax3.set_facecolor('white')
ax3.grid(alpha=0.3)

fig.suptitle("Q2C — Systems Biology Kinetic Model\nPathway: X → A → B → P  |  Feedback Inhibition: P ⊣ v1",
             fontsize=12, fontweight='bold', y=1.01)

plt.savefig("/mnt/user-data/outputs/Q2C_final.png", dpi=150, bbox_inches='tight')
print("\nFigure saved.")
