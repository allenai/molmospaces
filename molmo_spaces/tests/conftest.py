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


@pytest.fixture
def num_workers(request):
    return request.config.getoption("--num-workers")


@pytest.fixture
def push_wandb(request):
    return request.config.getoption("--push-wandb")


@pytest.fixture
def ik_hold(request):
    return request.config.getoption("--ik-hold")
