import torch

from fault_tolerant.fault_injection import ActuatorFaultInjector


def main():

    device = "cuda" if torch.cuda.is_available() else "cpu"

    injector = ActuatorFaultInjector(
        num_envs=1,
        device=device
    )

    actions = torch.tensor(
        [[
            1.0, 0.5, -0.5,
            0.2, 0.3, 0.4,
            0.5, 0.6, 0.7,
            0.8, 0.9, 1.0
        ]],
        dtype=torch.float32,
        device=device
    )

    joints = [0, 1, 2]

    print("\n========================================")
    print("FAULT INJECTOR TEST")
    print("========================================")

    print("\nOriginal:")
    print(actions.cpu().numpy())

    # -----------------------------------------
    # Healthy
    # -----------------------------------------

    result = injector.apply(
        actions,
        "healthy",
        joints,
        severity=1.0,
        env_id=0
    )

    print("\nHealthy:")
    print(result.cpu().numpy())

    # -----------------------------------------
    # Weak
    # -----------------------------------------

    result = injector.apply(
        actions,
        "weak",
        joints,
        severity=0.5,
        env_id=0
    )

    print("\nWeak 50%:")
    print(result.cpu().numpy())

    # -----------------------------------------
    # Dead
    # -----------------------------------------

    result = injector.apply(
        actions,
        "dead",
        joints,
        severity=0.0,
        env_id=0
    )

    print("\nDead:")
    print(result.cpu().numpy())

    # -----------------------------------------
    # Noisy
    # -----------------------------------------

    result = injector.apply(
        actions,
        "noisy",
        joints,
        severity=0.5,
        env_id=0
    )

    print("\nNoisy:")
    print(result.cpu().numpy())

    # -----------------------------------------
    # Stuck
    # -----------------------------------------

    injector.reset()

    first_action = torch.tensor(
        [[
            0.7, 0.6, 0.5,
            0.1, 0.2, 0.3,
            0.4, 0.5, 0.6,
            0.7, 0.8, 0.9
        ]],
        dtype=torch.float32,
        device=device
    )

    result1 = injector.apply(
        first_action,
        "stuck",
        joints,
        severity=1.0,
        env_id=0
    )

    print("\nStuck - first action:")
    print(result1.cpu().numpy())

    second_action = torch.tensor(
        [[
            -1.0, -1.0, -1.0,
            0.1, 0.2, 0.3,
            0.4, 0.5, 0.6,
            0.7, 0.8, 0.9
        ]],
        dtype=torch.float32,
        device=device
    )

    result2 = injector.apply(
        second_action,
        "stuck",
        joints,
        severity=1.0,
        env_id=0
    )

    print("\nStuck - second action:")
    print(result2.cpu().numpy())

    print("\n========================================")
    print("TEST COMPLETE")
    print("========================================")


if __name__ == "__main__":
    main()
