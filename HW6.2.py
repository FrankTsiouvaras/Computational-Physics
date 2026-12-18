import numpy as np
import matplotlib.pyplot as plt
from random import random, randrange

# constants
L = 50
Tmax = 10.0
Tmin = 1e-3

# simulated annealing: T = Tmax * exp(-t/tau)
def anneal(tau):
    grid = np.zeros([L, L], int)      # 0 = empty, otherwise the number of the dimer there
    dimers = 0
    label = 0
    t = 0
    T = Tmax

    while T > Tmin:
        T = Tmax * np.exp(-t / tau)
        t = t + 1

        # pick a random cell and a random neighbor
        i = randrange(L)
        j = randrange(L)
        di, dj = [(0, 1), (0, -1), (1, 0), (-1, 0)][randrange(4)]
        i2 = i + di
        j2 = j + dj

        # only continue if the neighbor is on the lattice
        if 0 <= i2 < L and 0 <= j2 < L:

            # both empty: always add a dimer
            if grid[i, j] == 0 and grid[i2, j2] == 0:
                label = label + 1
                grid[i, j] = label
                grid[i2, j2] = label
                dimers = dimers + 1

            # same dimer on both: remove it with probability exp(-1/T)
            elif grid[i, j] == grid[i2, j2]:
                if random() < np.exp(-1 / T):
                    grid[i, j] = 0
                    grid[i2, j2] = 0
                    dimers = dimers - 1

        # save a copy of the early state
        if t == 1000:
            early = grid.copy()

    return early, grid, dimers

early, grid, dimers = anneal(10000)
print("early state: dimers =", np.count_nonzero(early) // 2)
print("final state: dimers =", dimers, "out of", L * L // 2)
print("fraction of lattice covered =", 2 * dimers / L**2)

# draw each dimer as a line between its two cells
def draw(grid):
    for i in range(L):
        for j in range(L):
            if grid[i, j] > 0:
                if j + 1 < L and grid[i, j] == grid[i, j + 1]:
                    plt.plot([j, j + 1], [i, i], "b-", linewidth=3)
                if i + 1 < L and grid[i, j] == grid[i + 1, j]:
                    plt.plot([j, j], [i, i + 1], "b-", linewidth=3)
    plt.xlabel("column j")
    plt.ylabel("row i")
    plt.axis("square")
    plt.minorticks_on()

plt.figure(figsize=(13, 6.5))
plt.subplot(1, 2, 1)
draw(early)
plt.title("early state (step 1000)")
plt.subplot(1, 2, 2)
draw(grid)
plt.title("final state")
plt.tight_layout()
plt.show()

# how the answer depends on the cooling schedule (average of 5 runs each, takes about a minute)
print("tau   average dimers   fraction covered")
for tau in [1000, 10000, 100000, 1000000]:
    results = []
    for run in range(5):
        early, grid, dimers = anneal(tau)
        results.append(dimers)
    print(tau, " ", np.mean(results), " ", 2 * np.mean(results) / L**2)
