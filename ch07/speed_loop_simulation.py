"""Chapter 7: PI speed loop of a brushed DC wheel drive, simulated (Section 7.10).

A 40 kg laboratory robot, maxon RE 40 (24 V) with a 19:1 planetary gearhead and a Cytron MD20A
driver: step to the speed for 0.5 m/s, then a 1:12 ramp at t = 0.6 s. Motor data from the
manufacturer's datasheet cited in Chapter 7. Python 3 standard library only.
"""
import math

RPM = 2 * math.pi / 60; g = 9.81
r_w = 0.075                                  # wheel radius (m)
n_w_ramp = 0.5 / r_w / RPM                   # wheel speed at 0.5 m/s (r/min)
R, L, kt = 0.299, 0.0824e-3, 0.0302          # RE 40 24 V: resistance, inductance, torque constant
ke = kt
J_m, J_g = 142e-7, 9.4e-7                    # rotor and gearhead inertia (kg m^2)
G19, eta2 = 169 / 9, 0.81                    # gear ratio and efficiency
Vmax, I_LIM = 24.0, 20.0                     # supply voltage, driver continuous current

def p(label, value, unit="", fmt="{:.4g}"):
    print(f"{label:<45s} {fmt.format(value):>12s} {unit}")

m_lab = 40.0
J_w = 0.5 * 1.2 * r_w**2
J_Ls = (m_lab / 2) * r_w**2 + J_w
J_tot = J_m + J_g + J_Ls / G19**2
tau_mech = R * J_tot / kt**2
tau_c = 0.05                                 # chosen closed-loop time constant (s)
Kp = tau_mech * ke / tau_c; Ki = Kp / tau_mech
T_dist_m = m_lab * g * math.sin(math.atan(1 / 12)) / 2 * r_w / (G19 * eta2)
p("Total inertia at motor shaft", J_tot, "kg m^2"); p("Mechanical time constant", tau_mech, "s")
p("Kp", Kp, "V s/rad"); p("Ki", Ki, "V/rad"); p("Ramp disturbance at motor", T_dist_m, "N m")

w_ref = n_w_ramp * G19 * RPM
dt = 1e-5; t = w = i = integ = 0.0; log = []; peak_i = 0.0
while t < 1.2:
    e = w_ref - w
    u = Kp * e + Ki * integ
    u_sat = max(-Vmax, min(Vmax, u))
    if i > I_LIM:                            # driver current limit
        u_sat = min(u_sat, R * I_LIM + ke * w)
    if u == u_sat:
        integ += e * dt                      # conditional integration (anti-windup)
    i += (u_sat - R * i - ke * w) / L * dt
    TL = T_dist_m if t >= 0.6 else 0.0
    w += (kt * i - TL) / J_tot * dt
    peak_i = max(peak_i, abs(i))
    if int(round(t / dt)) % 100 == 0:
        log.append((t, w / RPM, i, u_sat))
    t += dt
p("Speed reference", w_ref / RPM, "r/min"); p("Peak current", peak_i, "A")
p("Time to 63% of reference", next(tt for tt, n_, *_ in log if n_ >= 0.632 * w_ref / RPM) * 1000, "ms")
dip = min(n_ for tt, n_, *_ in log if tt >= 0.6)
p("Speed dip after ramp entry", 100 * (w_ref / RPM - dip) / (w_ref / RPM), "%")
p("Speed at 1.2 s", log[-1][1], "r/min"); p("Current at 1.2 s", log[-1][2], "A")
