import os, numpy as np

def ensure_dir(p): os.makedirs(p, exist_ok=True)

def banded_predict(proba, classes, tau_pos=0.55, tau_neg=0.45, margin=0.06):
    i_pos, i_neg = classes.index("pos"), classes.index("neg")
    p_pos, p_neg = proba[:, i_pos], proba[:, i_neg]
    out = []
    for a,b in zip(p_pos, p_neg):
        if b >= tau_neg and (a <= b - margin): out.append("neg")
        elif a >= tau_pos and (b <= a - margin): out.append("pos")
        else: out.append("neu")
    return np.array(out)

def pretty_print(df, title="Results"):
    print("\n" + title)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

def write_report(df, takeaway, outdir="artifacts"):
    ensure_dir(outdir)
    path = os.path.join(outdir, "REPORT.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Model Comparison (Repeated Stratified CV)\n\n")
        f.write("Metric: **Macro-F1** (mean ± std) across classes {neg, neu, pos}.\n\n")
        try:
            f.write(df.to_markdown(index=False, floatfmt=".3f"))
        except Exception:
            f.write(df.to_string(index=False))
        f.write("\n\n**Takeaway**\n\n")
        f.write(takeaway + "\n")
    print(f"[OK] Wrote judge-friendly report -> {path}")
