#!/usr/bin/env python3
import argparse, pandas as pd
from models import baseline, advanced, common, recommendations

def main():
    ap = argparse.ArgumentParser(description="NT Tourism – Sentiment & Recommendations")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("baseline", help="Run the classic TF-IDF + LR pipeline")
    p1.add_argument("--in", dest="in_csv", default="nt_reviews_clean.csv")

    p2 = sub.add_parser("advanced", help="Run calibrated baselines (+ optional SBERT)")
    p2.add_argument("--in", dest="in_csv", default="nt_reviews_clean.csv")
    p2.add_argument("--use-sbert", action="store_true")
    p2.add_argument("--n-splits", type=int, default=5)
    p2.add_argument("--n-repeats", type=int, default=3)

    # NEW: full pipeline (compare -> pick best -> produce CSVs)
    p3 = sub.add_parser("full", help="Compare models, pick best, and produce recommendation CSVs")
    p3.add_argument("--in", dest="in_csv", default="nt_reviews_clean.csv")
    p3.add_argument("--n-splits", type=int, default=5)
    p3.add_argument("--n-repeats", type=int, default=5)
    p3.add_argument("--outdir", default="artifacts")

    # Keep the explicit “produce” only if you want to run a fixed model
    p4 = sub.add_parser("produce", help="Generate recommendation CSVs for NT Government")
    p4.add_argument("--in", dest="in_csv", default="nt_reviews_clean.csv")
    p4.add_argument("--outdir", default="artifacts")

    args = ap.parse_args()
    df = pd.read_csv(args.in_csv)

    if args.cmd == "baseline":
        summary_df, takeaway = baseline.run(df)

    elif args.cmd == "advanced":
        summary_df, takeaway = advanced.run(
            df,
            use_sbert=args.use_sbert,
            n_splits=args.n_splits,
            n_repeats=args.n_repeats
        )

    elif args.cmd == "full":
        # 1) Run the advanced comparison
        cmp_df, _ = advanced.run(df, n_splits=args.n_splits, n_repeats=args.n_repeats)
        # 2) Pick best by macro_f1_mean
        best_name = cmp_df.sort_values("macro_f1_mean", ascending=False).iloc[0]["model"]
        print(f"[FULL] Best model from comparison: {best_name}")

        # 3) Train that best model on all data and produce the CSVs
        summary_df, takeaway = recommendations.produce_with_best_model(
            df, best_name=best_name, outdir=args.outdir
        )

        # For the report, prepend a line about the winner
        takeaway = f"Best model: {best_name}. " + takeaway

    else:  # produce (fixed, simple path)
        summary_df, takeaway = recommendations.produce_main(df, outdir=args.outdir)

    # pretty print + report
    common.pretty_print(summary_df, title="Results")
    common.write_report(summary_df, takeaway, outdir="artifacts")

if __name__ == "__main__":
    main()
