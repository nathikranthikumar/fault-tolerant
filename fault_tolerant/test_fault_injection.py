import torch

from fault_tolerant.fault_injection import ActuatorFaultInjector


def test_fault_injection():
    device = torch.device("cpu")

    injector = ActuatorFaultInjector(
        num_envs=1,
        device=device
    )

    limits = torch.tensor(
        [20, 55, 55] * 4,
        dtype=torch.float32,
        device=device
    )

    joints = [0, 1, 2]

    # Test 1: Weak60 torque scaling.
    torque = torch.full((1, 12), 10.0)

    result = injector.apply_torque_fault(
        torque, "weak", joints, 0.6, 0, limits
    )

    assert torch.allclose(
        result[0, joints],
        torch.tensor([6.0, 6.0, 6.0])
    )
    print("PASS: Weak60 scales selected torques to 60%.")

    # Test 2: Weak30 torque scaling.
    result = injector.apply_torque_fault(
        torque, "weak", joints, 0.3, 0, limits
    )

    assert torch.allclose(
        result[0, joints],
        torch.tensor([3.0, 3.0, 3.0])
    )
    print("PASS: Weak30 scales selected torques to 30%.")

    # Test 3: Dead actuator produces zero torque.
    result = injector.apply_torque_fault(
        torque, "dead", joints, 0.0, 0, limits
    )

    assert torch.all(result[0, joints] == 0.0)
    print("PASS: Dead actuators produce zero torque.")

    # Test 4: Healthy actuators remain unchanged.
    result = injector.apply_torque_fault(
        torque, "healthy", joints, 1.0, 0, limits
    )

    assert torch.equal(result, torque)
    print("PASS: Healthy torque remains unchanged.")

    # Test 5: Noisy torque remains within physical limits.
    torch.manual_seed(123)

    result = injector.apply_torque_fault(
        torque, "noisy", joints, 0.05, 0, limits
    )

    assert torch.all(result[0, joints] <= limits[joints])
    assert torch.all(result[0, joints] >= -limits[joints])

    # Unselected actuators must remain unchanged.
    unaffected = [3, 4, 5, 6, 7, 8, 9, 10, 11]

    assert torch.equal(
        result[0, unaffected],
        torque[0, unaffected]
    )
    print("PASS: Noisy torque is limited and affects only selected joints.")

    # Test 6: Stuck-at-zero desired-action command.
    first_action = torch.full((1, 12), 0.25)

    first_result = injector.apply_stuck_command(
        first_action, joints, 0
    )

    assert torch.all(
        first_result[0, joints] == 0.0
    )

    print("PASS: Stuck actuators receive zero desired-action commands.")

    # Test 7: Unaffected actuators remain unchanged.
    unaffected = [3, 4, 5, 6, 7, 8, 9, 10, 11]

    assert torch.equal(
        first_result[0, unaffected],
        first_action[0, unaffected]
    )

    # The original input tensor must not be modified.
    assert torch.all(first_action == 0.25)

    print("PASS: Stuck command affects only selected actuators.")

    # Test 8: Every leg mapping is valid.
    expected_legs = {
        "FL": [0, 1, 2],
        "FR": [3, 4, 5],
        "RL": [6, 7, 8],
        "RR": [9, 10, 11],
    }

    assert injector.LEG_JOINTS == expected_legs

    print("PASS: All four A1 leg mappings are correct.")

    # Test 9: Fault sampling returns supported conditions.
    allowed = {
        ("healthy", 1.0),
        ("weak", 0.6),
        ("weak", 0.3),
        ("dead", 0.0),
        ("stuck", 1.0),
        ("noisy", 0.05),
    }

    for _ in range(100):
        assert injector.sample_fault() in allowed

        sampled_leg = injector.sample_leg_failure()

        assert sampled_leg in expected_legs.values()

    print("PASS: Fault and leg sampling return valid conditions.")

    print("\nALL FAULT-INJECTION UNIT TESTS PASSED.")


if __name__ == "__main__":
    test_fault_injection()
