import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import expm

rng = np.random.default_rng(2026)

N = 10000
# States: A, S, L, D, R
rates = np.array([[0, 2, 1, 1, 0],
                  [2, 0, 1, 0, 0],
                  [0, 1, 0, 1, 2]])
Q = rates[:, :3] - np.diag(rates.sum(axis=1))
r = rates[:, 3:].sum(axis=1)

exit_times = np.zeros(N)
lost = np.zeros(N, dtype=bool)

for i in range(N):
    t = 0
    state = 0
    while state < 3:
        rate = rates[state].sum()
        t += rng.exponential(1 / rate)
        state = rng.choice(5, p=rates[state] / rate)
    exit_times[i] = t
    lost[i] = state == 3

print('Mean exit time:', exit_times.mean())
print('Theoretical mean:', 25 / 26)
print('Standard deviation:', exit_times.std(ddof=1))
print('Theoretical standard deviation:', np.sqrt(605) / 26)
print('Fraction lost:', lost.mean())
print('Theoretical fraction lost:', 8 / 13)

mu1 = np.linalg.eigvals(Q).real.max()
print('Slowest eigenvalue:', mu1)

t = np.linspace(0, exit_times.max(), 300)
P = np.array([expm(s * Q)[0] for s in t])
density = P @ r
survival = P.sum(axis=1)

plt.hist(exit_times, bins=40, density=True, alpha=0.6, label='Simulation')
plt.plot(t, density, label='Exact density')
plt.xlabel('Exit time (days)')
plt.ylabel('Probability density')
plt.legend()
plt.tight_layout()
plt.savefig('4100_11_2_1.png', dpi=180)
plt.show()
plt.close()

sorted_times = np.sort(exit_times)
simulated = 1 - np.searchsorted(sorted_times, t, side='right') / N
positive = simulated > 0

plt.semilogy(t[positive], simulated[positive], label='Simulation')
plt.semilogy(t, survival, label='Exact survival')
plt.semilogy(t, np.exp(mu1 * t), '--', label='Slowest decay')
plt.xlabel('Time (days)')
plt.ylabel('P(exit time > t)')
plt.legend()
plt.tight_layout()
plt.savefig('4100_11_2.png', dpi=180)
plt.show()
