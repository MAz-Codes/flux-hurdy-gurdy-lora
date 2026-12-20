"""Export ai-toolkit's loss log (output/<run>/loss_log.db, SQLite) to CSV and a plot.

Usage: python scripts/export_loss.py <run_name>
Writes output/<run>/loss.csv (step, wall_time_s, lr, loss, loss_ema50) and
figures/train_loss_<run>.{png,pdf}. Without the SQLite log (clean checkout) it plots the committed loss.csv.
"""
import csv, os, sqlite3, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def savefig(fig, path, **kw):
    """Save without tool metadata (no Software, Creator, Producer or date)."""
    md = {"Software": None} if path.endswith(".png") else {"Creator": None, "Producer": None, "CreationDate": None}
    fig.savefig(path, metadata=md, **kw)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main(run):
    db = os.path.join(ROOT, "output", run, "loss_log.db")
    out = os.path.join(ROOT, "output", run, "loss.csv")
    if not os.path.exists(db):  # clean checkout: the SQLite log is not committed, loss.csv is
        rows = [{k: (float(v) if v not in ("", None) else None) for k, v in r.items()} for r in csv.DictReader(open(out))]
        return plot(run, rows, out)
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    t = dict(con.execute("select step, wall_time from steps"))
    m = {}
    for step, key, val in con.execute("select step, key, value_real from metrics"):
        m.setdefault(step, {})[key] = val
    steps = sorted(m)
    t0 = t[steps[0]]
    rows, ema = [], None
    for s in steps:
        loss = m[s].get("loss/loss")
        if loss is not None:
            ema = loss if ema is None else ema + (loss - ema) * 2 / 51
        rows.append(dict(step=s, wall_time_s=round(t[s] - t0, 2), lr=m[s].get("learning_rate"),
                         loss=loss, loss_ema50=None if ema is None else round(ema, 5)))
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    plot(run, rows, out)


def plot(run, rows, out):
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.plot([r["step"] for r in rows], [r["loss"] for r in rows], lw=0.6, color="#b0b0b0", label="loss per step")
    ax.plot([r["step"] for r in rows], [r["loss_ema50"] for r in rows], lw=1.6, color="#1f4e79", label="EMA (span 50)")
    ax.set_xlabel("training step"); ax.set_ylabel("flow-matching loss")
    ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        savefig(fig, os.path.join(ROOT, "figures", f"train_loss_{run}.{ext}"), dpi=300)
    print(f"{out}: {len(rows)} steps, final EMA {rows[-1]['loss_ema50']}, wall {rows[-1]['wall_time_s']:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1])
