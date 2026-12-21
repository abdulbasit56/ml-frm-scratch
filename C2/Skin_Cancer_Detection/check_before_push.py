#!/usr/bin/env python3
"""Run inside your GitHub repo folder before `git add .` / push.

    python check_before_push.py

Checks only (changes nothing): finals files present, app.py at repo root,
Streamlit URL placeholder replaced, large .npy arrays git-ignored,
README figure links resolve.
"""
import re
import sys
from pathlib import Path

root = Path.cwd()
problems, warnings, ok = [], [], []

required = [
    "app.py", "requirements.txt", "README.md", ".gitignore",
    "cv_utils.py", "make_folds.py", "baseline_cv.py", "pca_analysis.py",
    "pca_downstream.py", "kmeans_analysis.py", "ensemble.py",
    "splits_cv/folds.npz", "results/final_test.csv",
]
for rel in required:
    (ok if (root / rel).exists() else problems).append(
        f"{'found' if (root / rel).exists() else 'MISSING'}: {rel}")

# If app.py is nested, Streamlit Cloud (pointing at old path) may break.
if not (root / "app.py").exists():
    nested = [str(p.relative_to(root)) for p in root.rglob("app.py")
              if ".git" not in p.parts]
    if nested:
        problems.append(f"app.py is nested at {nested} - copy contents, "
                        "not the extracted folder itself")

readme = root / "README.md"
if readme.exists():
    text = readme.read_text(encoding="utf-8", errors="ignore")
    if "YOUR_STREAMLIT_URL" in text:
        problems.append("README still contains YOUR_STREAMLIT_URL "
                        f"({text.count('YOUR_STREAMLIT_URL')}x) - paste your "
                        "real Streamlit link back before pushing")
    else:
        ok.append("README: no YOUR_STREAMLIT_URL placeholder")
    for img in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text):
        if img.startswith(("http://", "https://")):
            continue
        if not (root / img).exists():
            problems.append(f"README figure link broken: {img}")

gitignore = ""
if (root / ".gitignore").exists():
    gitignore = (root / ".gitignore").read_text(errors="ignore")
for p in sorted(root.rglob("*.npy")):
    if ".git" in p.parts:
        continue
    rel = str(p.relative_to(root)).replace("\\", "/")
    size_mb = p.stat().st_size / 1e6
    ignored = rel in gitignore or "*.npy" in gitignore
    if size_mb > 10 and not ignored:
        problems.append(f"large file NOT git-ignored ({size_mb:.0f} MB): {rel}")
    elif size_mb > 10:
        ok.append(f"large file git-ignored ({size_mb:.0f} MB): {rel}")

if not (root / ".git").exists():
    warnings.append("no .git folder here - are you in the repo root? "
                    "(fine if the project is a subfolder of the repo)")

for line in ok:
    print("  OK   ", line)
for line in warnings:
    print("  WARN ", line)
for line in problems:
    print("  FIX  ", line)
print()
if problems:
    print(f"{len(problems)} thing(s) to fix before pushing.")
    sys.exit(1)
print("All clear - safe to: git add .  &&  git status  (eyeball it)  &&  "
      'git commit -m "Final project: grouped K-fold, PCA, K-means, ensemble"'
      "  &&  git push")
