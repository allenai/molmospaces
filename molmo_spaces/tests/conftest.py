import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--num-workers",
        type=int,
        default=4,
        help="Number of parallel workers for datagen tests",
    )
    parser.addoption(
        "--push-wandb",
        action="store_true",
        help="Whether or not to push the results to wandb",
    )
    parser.addoption(
        "--ik-hold",
        action="store_true",
        help="If set, requests the IK test to wait at the target position (see if jitters)",
    )
    parser.addoption(
        "--generate-test-data",
        action="store_true",
        help="If set, each test will regenerate its own test data so it can be updated upstream",
    )
    parser.addoption(
        "--dry-run",
        action="store_true",
        help="If set, the actual tests won't run, only the last stage after all tests should finish",
    )
    parser.addoption(
        "--log",
        type=str,
        default="none",
        help="The log level used for the internal loggers",
    )


@pytest.fixture
def num_workers(request):
    return request.config.getoption("--num-workers")


@pytest.fixture
def push_wandb(request):
    return request.config.getoption("--push-wandb")


@pytest.fixture
def ik_hold(request):
    return request.config.getoption("--ik-hold")


@pytest.fixture
def generate_test_data(request):
    return request.config.getoption("--generate-test-data")


@pytest.fixture
def dry_run(request):
    return request.config.getoption("--dry-run")


@pytest.fixture
def log(request):
    return request.config.getoption("--log")
