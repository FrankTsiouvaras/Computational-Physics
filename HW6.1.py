import numpy as np
import matplotlib.pyplot as plt
import corner
from numpy.random import random, normal

# HW2 data
data = np.loadtxt("smf_cosmos.dat")
logM = data[:, 0]
n    = data[:, 1]
err  = data[:, 2]

# Schechter function and chi^2 from HW2
def schechter(logM, phi, logMstar, alpha):
    x = 10**(logM - logMstar)
    return phi * x**(alpha + 1) * np.exp(-x) * np.log(10)

def chi2(phi, logMstar, alpha):
    model = schechter(logM, phi, logMstar, alpha)
    return np.sum(((n - model) / err)**2)

# Metropolis chain: steps along the eigenvectors of the covariance C
gamma = 1.4

def mcmc(theta, N, C):
    lam, vec = np.linalg.eigh(C)
    chain = np.empty([N, 3])
    old = chi2(theta[0], theta[1], theta[2])
    accepted = 0

    for i in range(N):
        dphi = normal(size=3) * np.sqrt(lam) * gamma
        theta_new = theta + vec @ dphi
        new = chi2(theta_new[0], theta_new[1], theta_new[2])

        if new < old or random() < np.exp(-(new - old) / 2):
            theta = theta_new
            old = new
            accepted = accepted + 1

        chain[i] = theta

    print("acceptance fraction =", accepted / N)
    return chain

# burn-in: start with guesses for sigma, run until sigma and C settle, then fix C
sigma_guess = np.array([1e-3, 0.1, 0.1])
burn_chain = mcmc(np.array([0.005, 10.5, -1.2]), 20000, np.diag(sigma_guess**2))
C = np.cov(burn_chain[10000:].T)
print("sigma from burn-in =", np.sqrt(np.diag(C)))

# run 10 independent chains from random starting points
N = 100000
burn = 5000
chains = []
for c in range(10):
    start = np.array([0.001 + 0.004 * random(), 10.0 + 1.5 * random(), -1.5 + 1.0 * random()])
    chains.append(mcmc(start, N, C))

# combine the chains without the early steps
samples = np.concatenate([chain[burn:] for chain in chains])
print("mean =", np.mean(samples, axis=0))
print("std  =", np.std(samples, axis=0))

# convergence test (Notes4 p. 25): sigma of the chain means / sigma in each chain < 0.1
sigma_a = np.array([np.std(chain[burn:], axis=0) for chain in chains])
mean_a = np.array([np.mean(chain[burn:], axis=0) for chain in chains])
sigma_mean = np.std(mean_a, axis=0)
ratio = sigma_mean / sigma_a
print("largest ratio for each parameter =", np.max(ratio, axis=0))

# first 1000 steps of each chain
names = [r"$\phi^*$", r"$\log_{10} M^*$", r"$\alpha$"]
plt.figure(figsize=(8, 8))
for k in range(3):
    plt.subplot(3, 1, k + 1)
    for chain in chains:
        plt.plot(chain[:1000, k])
    plt.ylabel(names[k])
    plt.minorticks_on()
plt.xlabel("step i")
plt.tight_layout()
plt.show()

# corner plot with the HW2 gradient descent best fit in red
best = [0.0027026, 10.97623, -1.00939]
corner.corner(samples, labels=names, truths=best, truth_color="red",
              levels=(0.68, 0.95), bins=40, show_titles=True, title_fmt=".4f")
plt.show()
