import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from model import predict, train


@pytest.fixture(scope="module")
def trained():
    return train()


def test_accuracy_is_reasonable(trained):
    _, _, metrics = trained
    assert metrics["r2"] > 0.8
    assert metrics["mae"] < 1.2


def test_newer_car_costs_more(trained):
    model, cols, _ = trained
    args = dict(present_price=8.0, kms=30000, owner=0, fuel="Petrol", seller="Dealer", transmission="Manual")
    old = predict(model, cols, year=2008, **args)
    new = predict(model, cols, year=2017, **args)
    assert new > old


def test_pricier_model_costs_more(trained):
    model, cols, _ = trained
    args = dict(year=2014, kms=30000, owner=0, fuel="Petrol", seller="Dealer", transmission="Manual")
    cheap = predict(model, cols, present_price=4.0, **args)
    dear = predict(model, cols, present_price=15.0, **args)
    assert dear > cheap
