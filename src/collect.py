"""Copy the Autofit session outputs that the write-up uses into results/autofit/.

For each session: the HTML report, report_facts.json, a CSV of every
experiment, and the train.py and TabPFN seed of each final-model member. The
home folder is written as ~ in the copies.
"""
import csv
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "autofit"
SESSIONS = Path.home() / ".autofit" / "sessions"
LABELS = {"8cde6d": "A_unsteered", "2c123d": "B_steered", "6c6ccd": "C_original_table"}


def scrub(text):
    return text.replace(str(Path.home()), "~")


def collect(session, label):
    work = SESSIONS / session / "work"
    exp_dir = max(work.glob("experiments_*"), key=lambda p: p.stat().st_mtime)
    dest = OUT / f"{session}_{label}"
    dest.mkdir(parents=True, exist_ok=True)

    report = ROOT / f"autofit-report-{session}.html"
    (dest / "report.html").write_text(scrub(report.read_text()))
    facts_text = scrub((exp_dir / "report_facts.json").read_text())
    (dest / "report_facts.json").write_text(facts_text)

    facts = json.loads(facts_text)
    with (dest / "experiments.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["number", "name", "status", "roc_auc", "change", "beats_baseline",
                    "description"])
        for e in facts["experiments"]:
            w.writerow([e["number"], e["name"], e["status"], e["score"],
                        e["change_text"], e["beats_baseline"], e["description"]])

    final = json.loads((exp_dir / "final_model.json").read_text())
    members = list(final.get("weights") or {}) or [final["best"]]
    (dest / "final_model.json").write_text(json.dumps(
        {"best": final["best"], "weights": final.get("weights")}, indent=2) + "\n")
    for name in members:
        script = dest / "scripts" / name / "train.py"
        script.parent.mkdir(parents=True, exist_ok=True)
        script.write_text(scrub((exp_dir / name / "train.py").read_text()))
        # Autofit seeds TabPFN per experiment and keeps the seed out of train.py.
        params = json.loads((exp_dir / name / "result.json").read_text())["params"]["model"]
        (script.parent / "seed.json").write_text(
            json.dumps({"random_state": params["random_state"]}) + "\n")
    print(f"{session} -> {dest.relative_to(ROOT)} ({len(members)} scripts)")


if __name__ == "__main__":
    if OUT.exists():
        shutil.rmtree(OUT)
    for session, label in LABELS.items():
        collect(session, label)
