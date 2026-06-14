from pathlib import Path

ROOT = Path(__file__).parent.parent


def test_src_packages_exist():
    for pkg in ["data", "models", "training", "eval"]:
        assert (ROOT / "src" / pkg / "__init__.py").exists(), f"src/{pkg}/__init__.py missing"


def test_wiki_directories_exist():
    for d in ["concepts", "data", "experiments", "decisions"]:
        assert (ROOT / "wiki" / d).is_dir(), f"wiki/{d}/ missing"


def test_data_directories_exist():
    assert (ROOT / "data" / "raw").is_dir()
    assert (ROOT / "data" / "processed").is_dir()
