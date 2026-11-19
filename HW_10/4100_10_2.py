import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import poisson

rng = np.random.default_rng(2026)

lam = 12
mu = 3
rho = lam / mu
T = 500

t = 0
n = 0
time_in_state = {}

while t < T:
    rate = lam + n * mu
    dt = rng.exponential(1 / rate)
    dt = min(dt, T - t)

    time_in_state[n] = time_in_state.get(n, 0) + dt
    t += dt

    if t >= T:
        break

    if rng.random() < lam / rate:
        n += 1
    else:
        n -= 1

states = np.arange(max(15, max(time_in_state)) + 1)
simulated = np.array([time_in_state.get(k, 0) / T for k in states])
theoretical = poisson.pmf(states, rho)

difference = np.abs(simulated - theoretical)
max_difference = difference.max()
time_average = np.sum(states * simulated)

print('Largest difference:', max_difference)
print('State with largest difference:', states[np.argmax(difference)])
print('Time average:', time_average)
print('Theoretical mean:', rho)

c = 0
while poisson.sf(c, rho) > 0.01:
    c += 1

print('Smallest fleet size:', c)
print('P(X > c):', poisson.sf(c, rho))

plt.bar(states - 0.2, simulated, width=0.4, label='Simulation')
plt.bar(states + 0.2, theoretical, width=0.4, label='Poisson(4)')
plt.xlabel('Number of bikes out')
plt.ylabel('Fraction of time / Probability')
plt.xticks(states)
plt.legend()
plt.tight_layout()
plt.savefig('4100_10_2.png', dpi=180)
plt.show()
