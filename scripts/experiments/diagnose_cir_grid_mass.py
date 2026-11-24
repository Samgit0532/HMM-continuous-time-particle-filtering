"""Inspect CIR transition mass loss at the upper boundary of a filtering grid."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.evaluation.cir_grid_reference import _transition_matrix


def mass_diagnostics(*, upper=8.0, n_grid=1001, alpha=0.5, beta=0.2,
                     sigma=np.sqrt(0.05), dt=0.2, interior_states=(1.0, 2.0, 4.0)):
    grid = np.linspace(0.0, upper, n_grid)
    weights = np.full(n_grid, grid[1] - grid[0])
    weights[[0, -1]] *= 0.5
    column_mass = weights @ _transition_matrix(grid, alpha, beta, sigma, dt)
    worst = int(np.argmax(np.abs(column_mass - 1)))
    result = dict(upper=upper, n_grid=n_grid,
                  max_transition_mass_error=float(abs(column_mass[worst] - 1)),
                  worst_previous_state=float(grid[worst]),
                  mass_at_upper=float(column_mass[-1]))
    for state in interior_states:
        if state <= upper:
            result[f'mass_at_{state:g}'] = float(np.interp(state, grid, column_mass))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--uppers', type=float, nargs='+', default=[8., 10., 12.])
    parser.add_argument('--n-grid', type=int, default=1001)
    parser.add_argument('--output', default='results/grid_mass_diagnostic.csv')
    args = parser.parse_args()
    if args.n_grid < 3 or any(u <= 4 for u in args.uppers):
        parser.error('Use at least three nodes and upper bounds greater than 4')
    rows = [mass_diagnostics(upper=u, n_grid=args.n_grid) for u in args.uppers]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print('Saved to', output)


if __name__ == '__main__':
    main()
