import numpy as np
import matplotlib.pyplot as plt

# constants
M = 9.109e-31
hbar = 1.0546e-34
L = 1e-8
N = 1000
a = L / N
h = 1e-18

# initial wavefunction
x0 = L / 2
sigma = 1e-10
kappa = 5e10

x = np.linspace(a, L - a, N - 1)
psi = np.exp(-(x - x0)**2 / (2 * sigma**2)) * np.exp(1j * kappa * x)

# matrix coefficients
a1 = 1 + h * 1j * hbar / (2 * M * a**2)
a2 = -h * 1j * hbar / (4 * M * a**2)
b1 = 1 - h * 1j * hbar / (2 * M * a**2)
b2 = h * 1j * hbar / (4 * M * a**2)

# build matrix A (once)
A = np.zeros((N - 1, N - 1), complex)
for i in range(N - 1):
    A[i, i] = a1
    if i > 0:
        A[i, i - 1] = a2
    if i < N - 2:
        A[i, i + 1] = a2

# one Crank-Nicolson step
def step(psi):
    v = np.zeros(N - 1, complex)
    for i in range(N - 1):
        if i > 0:
            left = psi[i - 1]
        else:
            left = 0
        if i < N - 2:
            right = psi[i + 1]
        else:
            right = 0
        v[i] = b1 * psi[i] + b2 * (left + right)
    return np.linalg.solve(A, v)

# repeated steps
nsteps = 1000
plot_every = 250
norm0 = np.sum(abs(psi)**2) * a

plt.figure(figsize=(9, 5))
plt.plot(x, psi.real, label="t = 0")
for n in range(1, nsteps + 1):
    psi = step(psi)
    if n % plot_every == 0:
        plt.plot(x, psi.real, label=f"t = {n*h:.2e} s")

norm1 = np.sum(abs(psi)**2) * a
print("relative change in total probability:", (norm1 - norm0) / norm0)

plt.xlabel("x (m)")
plt.ylabel("Re psi")
plt.title("Crank-Nicolson: real part of psi")
plt.legend()
plt.savefig("ex9_8a.png", dpi=150)
plt.show()





import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# constants
M = 9.109e-31
hbar = 1.0546e-34
L = 1e-8
N = 1000
a = L / N
h = 1e-18

# initial wavefunction
x0 = L / 2
sigma = 1e-10
kappa = 5e10

x = np.linspace(a, L - a, N - 1)
psi = np.exp(-(x - x0)**2 / (2 * sigma**2)) * np.exp(1j * kappa * x)

# matrix coefficients
a1 = 1 + h * 1j * hbar / (2 * M * a**2)
a2 = -h * 1j * hbar / (4 * M * a**2)
b1 = 1 - h * 1j * hbar / (2 * M * a**2)
b2 = h * 1j * hbar / (4 * M * a**2)

# build matrix A (once)
A = np.zeros((N - 1, N - 1), complex)
for i in range(N - 1):
    A[i, i] = a1
    if i > 0:
        A[i, i - 1] = a2
    if i < N - 2:
        A[i, i + 1] = a2

# one Crank-Nicolson step
def step(psi):
    v = np.zeros(N - 1, complex)
    for i in range(N - 1):
        if i > 0:
            left = psi[i - 1]
        else:
            left = 0
        if i < N - 2:
            right = psi[i + 1]
        else:
            right = 0
        v[i] = b1 * psi[i] + b2 * (left + right)
    return np.linalg.solve(A, v)

# animation
steps_per_frame = 10
nframes = 400

fig = plt.figure(figsize=(9, 5))
line, = plt.plot(x, psi.real)
plt.xlim(0, L)
plt.ylim(-1, 1)
plt.xlabel("x (m)")
plt.ylabel("Re psi")
title = plt.title("t = 0 s")

def update(frame):
    global psi
    for k in range(steps_per_frame):
        psi = step(psi)
    line.set_ydata(psi.real)
    title.set_text(f"t = {(frame + 1) * steps_per_frame * h:.2e} s")
    return line, title

anim = FuncAnimation(fig, update, frames=nframes, interval=30)
plt.show()
# anim.save("ex9_8b.mp4", fps=30)















