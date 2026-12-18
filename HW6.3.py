import numpy as np
import matplotlib.pyplot as plt

# Part A: linear congruential generator, x_new = (a*x + c) mod m
# constants from Newman
a = 1664525
c = 1013904223
m = 4294967296
x = 1

def lcg():
    global x
    x = (a * x + c) % m
    return x / m

for i in range(5):
    print(lcg())

# Part B: Gaussian random numbers (Box-Muller method)
def gaussian():
    r = np.sqrt(-2 * np.log(1 - lcg()))
    theta = 2 * np.pi * lcg()
    return r * np.cos(theta), r * np.sin(theta)

N = 10000
g = []
for i in range(N // 2):
    g1, g2 = gaussian()
    g.append(g1)
    g.append(g2)

print("mean =", np.mean(g), " std =", np.std(g))

xvals = np.linspace(-4.5, 4.5, 200)
unit_gaussian = np.exp(-xvals**2 / 2) / np.sqrt(2 * np.pi)

plt.hist(g, bins=50, density=True, label="10,000 generated values")
plt.plot(xvals, unit_gaussian, "r-", label="unit Gaussian")
plt.yscale("log")
plt.ylim(1e-5, 10)
plt.xlabel("value")
plt.ylabel("probability density")
plt.minorticks_on()
plt.legend(loc="upper right")
plt.show()

# Part C: power spectrum, using the Fourier sum from HW3
def power_spectrum(y):
    n = np.arange(N)
    power = []
    for k in range(0, N // 2 + 1):
        C_k = np.sum(y * np.exp(-2j * np.pi * k * n / N))
        power.append(abs(C_k)**2)
    return np.array(power)

k_values = np.arange(0, N // 2 + 1)
power_g = power_spectrum(np.array(g))
print("average power =", np.mean(power_g[1:]))

plt.plot(k_values[1:], power_g[1:], label="Gaussian random numbers")
plt.plot(k_values[1:], N * np.ones(N // 2), "r-", label=r"expected: $P = N$ (flat, $k^0$)")
plt.xscale("log")
plt.yscale("log")
plt.xlabel("k")
plt.ylabel(r"$P(k) = |C_k|^2$")
plt.legend()
plt.show()

# Part D: random walk, each value = previous value + next Gaussian number
walk = [g[0]]
for i in range(1, N):
    walk.append(walk[i-1] + g[i])

plt.plot(walk)
plt.xlabel("iteration i")
plt.ylabel("position")
plt.minorticks_on()
plt.show()

# Part E: power spectrum of the random walk
power_w = power_spectrum(np.array(walk))

# fit a straight line to log P vs log k for k = 1 to 1000
slope, intercept = np.polyfit(np.log10(k_values[1:1001]), np.log10(power_w[1:1001]), 1)
print("slope =", slope)

# k^-2 line, with its height set by the average of P*k^2
height = np.mean(power_w[1:1001] * k_values[1:1001]**2)

plt.plot(k_values[1:], power_w[1:], label="random walk")
plt.plot(k_values[1:], height / k_values[1:]**2, "r-", label=r"expected scaling: $k^{-2}$")
plt.xscale("log")
plt.yscale("log")
plt.xlabel("k")
plt.ylabel(r"$P(k) = |C_k|^2$")
plt.legend()
plt.show()
