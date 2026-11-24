"""CLI for a single neural-filter comparison."""
import argparse
from scripts.evaluation.filter_metrics import compare_neural


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--experiment-id', default='seed_42_R_0.01')
    parser.add_argument('--N', type=int, default=1000)
    parser.add_argument('--filter-seed', type=int, default=123)
    parser.add_argument('--substeps', type=int, default=20)
    parser.add_argument('--method', choices=['lamperti', 'lognormal', 'both'], default='both')
    args = parser.parse_args()
    methods = ('lamperti', 'lognormal') if args.method == 'both' else (args.method,)
    for row in compare_neural(args.checkpoint, args.experiment_id, N=args.N,
                              filter_seed=args.filter_seed, substeps=args.substeps,
                              methods=methods):
        runtime = '' if row['method'] == 'bootstrap' else f" runtime={row['runtime_s']:.3f}s"
        print(f"{row['method']:10s} RMSE={row['rmse']:.5f} mean_ESS={row['mean_ess']:.1f}{runtime}")


if __name__ == '__main__':
    main()
