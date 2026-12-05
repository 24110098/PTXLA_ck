from pathlib import Path

root = Path("cnmc-all-classification")
files = [
    "pyproject.toml", "README.md", ".gitignore",
    "src/cnmc_all/__init__.py", "src/cnmc_all/config.py", "src/cnmc_all/data.py",
    "src/cnmc_all/eda.py", "src/cnmc_all/preprocessing.py", "src/cnmc_all/segmentation.py",
    "src/cnmc_all/features.py", "src/cnmc_all/models.py", "src/cnmc_all/visualization.py",
    "src/cnmc_all/cnn.py",
    "src/cnmc_all/deep/__init__.py", "src/cnmc_all/deep/dataset.py", "src/cnmc_all/deep/backbones.py",
    "src/cnmc_all/deep/explain.py", "src/cnmc_all/deep/training.py", "src/cnmc_all/deep/experiments.py",
    "notebooks/main.ipynb", "notebooks/02_backbone_ablation.ipynb",
    "tests/test_basic.py", "tests/test_deep.py",
    "data/.gitkeep", "models/.gitkeep", "reports/figures/.gitkeep", "reports/histories/.gitkeep", "docs/.gitkeep",
]
for f in files:
    p = root / f
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        p.write_text("{}" if f.endswith(".ipynb") else "")

(root / ".gitignore").write_text("data/*\n!data/.gitkeep\nmodels/*\n!models/.gitkeep\n__pycache__/\n*.pyc\n.venv/\n.ipynb_checkpoints/\n")
print("Da tao xong", root)