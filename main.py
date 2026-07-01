"""
CLI entry point.

Usage:
    python main.py                       
    python main.py --model logistic_regression
    python main.py --model decision_tree --refresh-data
"""
from src.train import parse_args, run_all_models, run_training

if __name__ == "__main__":
    args = parse_args()
    if args.model == "all":
        run_all_models()
    else:
        run_training(args.model, force_refresh=args.refresh_data)
