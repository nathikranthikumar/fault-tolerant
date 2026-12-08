import random
import torch


class ActuatorFaultInjector:
    """
    Structured actuator fault injection for the Unitree A1.

    Joint indices:
        FL: 0, 1, 2
        FR: 3, 4, 5
        RL: 6, 7, 8
        RR: 9, 10, 11

    Fault definitions:
        healthy: no modification
        weak:    scale nominal actuator torque by alpha
        dead:    set actuator torque to zero
        stuck:   set affected desired-action commands to zero;
                 the PD controller remains active
        noisy:   add Gaussian torque noise, sigma = severity * torque_limit

    The active stuck-at-zero implementation is handled by
    LeggedRobot.step(), not by this class's legacy helper method.

    For noisy faults, severity=0.05 means 5% of the corresponding
    actuator torque limit.
    """

    LEG_JOINTS = {
        "FL": [0, 1, 2],
        "FR": [3, 4, 5],
        "RL": [6, 7, 8],
        "RR": [9, 10, 11],
    }

    def __init__(self, num_envs, device):
        self.num_envs = num_envs
        self.device = device
        self.num_actions = 12


    def reset(self, env_ids=None):
        """
        Retained for compatibility with the environment reset interface.

        The active stuck-at-zero model has no persistent command state
        to clear between episodes.
        """
        pass

    @staticmethod
    def _indices(fault_joints):
        if torch.is_tensor(fault_joints):
            fault_joints = fault_joints.detach().cpu().tolist()

        indices = [
            int(joint)
            for joint in fault_joints
            if 0 <= int(joint) < 12
        ]

        if not indices:
            raise ValueError(
                "A fault must specify at least one valid joint index."
            )

        return indices

    def sample_fault(self):
        """
        Sample one of six training conditions.

        The two weak conditions represent different torque
        effectiveness levels.
        """
        conditions = [
            ("healthy", 1.0),
            ("weak", 0.6),
            ("weak", 0.3),
            ("dead", 0.0),
            ("stuck", 1.0),
            ("noisy", 0.05),
        ]

        return random.choice(conditions)

    def sample_leg_failure(self):
        """Select one leg and return its three actuator indices."""
        leg_name = random.choice(list(self.LEG_JOINTS.keys()))
        return self.LEG_JOINTS[leg_name].copy()

    def sample_independent_joints(self):
        """Uniformly sample three distinct actuators from all 12 joints."""
        return random.sample(range(self.num_actions), 3)

    def apply_stuck_command(
        self,
        actions,
        fault_joints,
        env_id,
    ):
        """
        Set the desired-action commands of affected actuators to zero.

        The PD controller remains active. This is a zero-command
        actuator fault, not a mechanical joint lock.
        """
        modified_actions = actions.clone()
        joints = self._indices(fault_joints)

        modified_actions[:, joints] = 0.0

        return modified_actions

    def apply_torque_fault(
        self,
        torques,
        fault_type,
        fault_joints,
        severity,
        env_id,
        torque_limits,
    ):
        """
        Apply physical actuator faults to already-computed PD torques.

        torques:       shape (1, 12)
        torque_limits: shape (12,)
        """
        if fault_type not in ("healthy", "weak", "dead", "noisy"):
            raise ValueError(
                f"Unsupported torque fault type: {fault_type}"
            )

        modified_torques = torques.clone()

        if fault_type == "healthy":
            return modified_torques

        joints = self._indices(fault_joints)

        if torch.is_tensor(severity):
            severity = float(severity.detach().item())
        else:
            severity = float(severity)

        limits = torque_limits[joints].view(1, -1)
        selected = modified_torques[:, joints]

        if fault_type == "weak":
            # alpha is the remaining torque effectiveness.
            selected = severity * selected

        elif fault_type == "dead":
            selected = torch.zeros_like(selected)

        elif fault_type == "noisy":
            # Independent Gaussian disturbance at each physics step.
            sigma = severity * limits
            noise = torch.randn_like(selected) * sigma
            selected = selected + noise

        # Enforce the physical actuator torque limits.
        selected = torch.maximum(
            torch.minimum(selected, limits),
            -limits,
        )

        modified_torques[:, joints] = selected

        return modified_torques
