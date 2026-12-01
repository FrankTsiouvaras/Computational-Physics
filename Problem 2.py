import numpy as np
import matplotlib.pyplot as plt

# constants
e = 1.602e-19
q = -e
eps0 = 8.854e-12
M = 100
target = 1e-10

# (a) cloud-in-cell charge assignment
data = np.loadtxt("particles.dat")
rho = np.zeros((M, M))

for xp, yp in data:
    i = int(np.floor(xp - 0.5))
    j = int(np.floor(yp - 0.5))
    dx = xp - (i + 0.5)
    dy = yp - (j + 0.5)
    rho[i, j] += q * (1 - dx) * (1 - dy)
    rho[i + 1, j] += q * dx * (1 - dy)
    rho[i, j + 1] += q * (1 - dx) * dy
    rho[i + 1, j + 1] += q * dx * dy

plt.figure()
plt.imshow(rho.T, origin="lower", extent=[0, M, 0, M])
plt.colorbar(label="charge per cell (C)")
plt.xlabel("x")
plt.ylabel("y")
plt.title("Charge density (cloud-in-cell)")
plt.minorticks_on()
plt.savefig("prob2a_density.png", dpi=150)

# source term a^2 rho / eps0 (cell area a^2 = 1, so this is charge in cell / eps0)
s = rho / eps0

# (b) Jacobi relaxation
phi = np.zeros((M + 2, M + 2))
phinew = np.zeros((M + 2, M + 2))
iterations = 0
delta = 1.0

while delta > target:
    phinew[1:-1, 1:-1] = 0.25 * (phi[2:, 1:-1] + phi[:-2, 1:-1]
                                 + phi[1:-1, 2:] + phi[1:-1, :-2] + s)
    delta = np.max(abs(phinew - phi))
    phi, phinew = phinew, phi
    iterations += 1

print("Jacobi iterations:", iterations)

plt.figure()
plt.imshow(phi[1:-1, 1:-1].T, origin="lower", extent=[0, M, 0, M])
plt.colorbar(label="potential (V)")
plt.xlabel("x")
plt.ylabel("y")
plt.title(f"Potential, Jacobi relaxation\n{iterations} iterations")
plt.minorticks_on()
plt.savefig("prob2b_potential.png", dpi=150)

# (c) Gauss-Seidel overrelaxation (red-black ordering)
X, Y = np.meshgrid(np.arange(M + 2), np.arange(M + 2), indexing="ij")
red = ((X + Y) % 2 == 0)[1:-1, 1:-1]
black = ~red

def gauss_seidel(omega):
    phi = np.zeros((M + 2, M + 2))
    iterations = 0
    delta = 1.0
    while delta > target and iterations < 100000:
        old = phi.copy()
        for cells in (red, black):
            new = 0.25 * (phi[2:, 1:-1] + phi[:-2, 1:-1]
                          + phi[1:-1, 2:] + phi[1:-1, :-2] + s)
            inner = phi[1:-1, 1:-1]
            inner[cells] = (1 + omega) * new[cells] - omega * inner[cells]
        delta = np.max(abs(phi - old))
        iterations += 1
    return iterations, phi

# golden ratio search for the omega that minimizes the number of iterations
z = (1 + np.sqrt(5)) / 2
x1 = 0.0
x4 = 0.99
x2 = x4 - (x4 - x1) / z
x3 = x1 + (x4 - x1) / z
f2 = gauss_seidel(x2)[0]
f3 = gauss_seidel(x3)[0]
history = [(x2 + x3) / 2]

while x4 - x1 > 0.001:
    if f2 < f3:
        x4, x3, f3 = x3, x2, f2
        x2 = x4 - (x4 - x1) / z
        f2 = gauss_seidel(x2)[0]
    else:
        x1, x2, f2 = x2, x3, f3
        x3 = x1 + (x4 - x1) / z
        f3 = gauss_seidel(x3)[0]
    history.append((x2 + x3) / 2)
    print(f"step {len(history) - 1}: omega = {history[-1]:.4f}")

omega_best = (x1 + x4) / 2
iters_best, phi_gs = gauss_seidel(omega_best)
print(f"optimal omega = {omega_best:.3f}, iterations = {iters_best}")
print("max difference Jacobi vs Gauss-Seidel:", np.max(abs(phi - phi_gs)))

plt.figure()
plt.plot(range(len(history)), history, "o-")
plt.xlabel("golden ratio search step")
plt.ylabel("omega")
plt.title("Convergence of omega")
plt.minorticks_on()
plt.savefig("prob2c_omega.png", dpi=150)

plt.figure()
plt.imshow(phi_gs[1:-1, 1:-1].T, origin="lower", extent=[0, M, 0, M])
plt.colorbar(label="potential (V)")
plt.xlabel("x")
plt.ylabel("y")
plt.title(f"Potential, Gauss-Seidel\nomega = {omega_best:.3f}, {iters_best} iterations")
plt.minorticks_on()
plt.savefig("prob2c_potential.png", dpi=150)

plt.show()
