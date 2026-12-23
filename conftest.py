import pytest
GATES = {"rebuild": "--run-rebuild"}

def pytest_addoption(parser):
    parser.addoption("--run-rebuild", action="store_true",
                     help="rebuild the h = 1 dataset from spei_6.nc and compare (needs the raw files)")

def pytest_collection_modifyitems(config, items):
    for item in items:
        for marker, option in GATES.items():
            if marker in item.keywords and not config.getoption(option):
                item.add_marker(pytest.mark.skip(reason=f"not run by default: use {option}"))
