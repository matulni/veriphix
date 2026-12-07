from __future__ import annotations

from math import isclose
from typing import TYPE_CHECKING

import pytest
from graphix import BasicStates, Circuit
from stim import PauliString

from tests.test_secrets import ALL_FLAGS
from veriphix import FK12, Client, ObservableEstimation, VerificationProtocol

if TYPE_CHECKING:
    from graphix import Pattern
    from numpy.random import Generator

    from veriphix.blind import SecretFlags


def generate_hadamard_pattern() -> Pattern:
    """Pattern of a single-qubit circuit, with two output nodes."""
    circuit = Circuit(1)
    circuit.h(0)
    return circuit.transpile().pattern


class TestVBOE:
    @pytest.mark.parametrize("flags", ALL_FLAGS)
    @pytest.mark.parametrize(
        ("input_state", "string"), [(BasicStates.ZERO, PauliString("X")), (BasicStates.PLUS, PauliString("Z"))]
    )
    def test_deterministic_OE(
        self, input_state: BasicStates, string: PauliString, fx_rng: Generator, flags: SecretFlags
    ) -> None:
        "test OE in deterministic cases"

        client = Client(flags)
        protocol = VerificationProtocol(n_comp=20, n_test=10, strategy=FK12())

        pattern = generate_hadamard_pattern()
        task = ObservableEstimation(pattern, observable=string, eps=1e-3)
        print(task.pattern)
        input_state = [input_state for _ in pattern.input_nodes]  # PLUS
        outcome = client.run_protocol(task, protocol, input_state, rng=fx_rng)
        assert protocol.decide(outcome, threshold=0)

        oe_result = task.aggregate_computation_results(outcome)
        assert isclose(oe_result, 1.0)

    @pytest.mark.parametrize("flags", ALL_FLAGS)
    def test_probabilistic_OE(self, fx_rng: Generator, flags: SecretFlags) -> None:
        "test OE in deterministic cases"

        client = Client(flags)
        protocol = VerificationProtocol(n_comp=500, n_test=10, strategy=FK12())

        pattern = generate_hadamard_pattern()
        task = ObservableEstimation(pattern, observable=PauliString("X"), eps=1e-3)
        print(task.pattern)
        input_state = [BasicStates.PLUS for _ in pattern.input_nodes]  # PLUS
        outcome = client.run_protocol(task, protocol, input_state, rng=fx_rng)
        assert protocol.decide(outcome, threshold=0)

        oe_result = task.aggregate_computation_results(outcome)
        # a bit ad-hoc por now
        assert isclose(oe_result, 0, abs_tol=0.11)


# TODO
# test undeterministic but approx

# hadamard, plus, 0
# check multiple Z in the string
