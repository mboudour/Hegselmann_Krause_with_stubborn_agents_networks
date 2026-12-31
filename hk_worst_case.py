"""Check of the construction in the proof of 'No tolerance or horizon is safe'.

A clique of k regular agents at 9/10, all joined to one stubborn agent at 0, and a regular agent
at -1/2 joined to one clique member; confidence bound 1. While the clique is above 1/2 all its
members share one opinion u(t+1) = k u(t)/(k+1). The script prints, for several tolerances theta
with k = ceil(9/(10 theta)), the stopping time of the tolerance rule and the freezing time.
"""
import math

def times(k, theta, u0=0.9, b=-0.5):
    u, t, t_stop = u0, 0, None
    while u + abs(b) > 1.0:          # edge to the attached agent still inactive
        step = u / (k + 1)
        if t_stop is None and step <= theta:
            t_stop = t
        u -= step
        t += 1
    return t_stop, t                  # t = first time the attached agent is heard (freezing time)

for theta in [1e-2, 1e-3, 1e-4, 1e-5]:
    k = math.ceil(0.9 / theta)
    print(f"theta={theta:g}  k={k}  tolerance stop={times(k, theta)[0]}  freezing time={times(k, theta)[1]}  k*ln(9/5)={k*math.log(1.8):.0f}")
