import torch
import random

class ActuatorFaultInjector:
    """
    Structured actuator failure injection
    for Unitree A1 fault-tolerant locomotion.

    A1:
    4 legs × 3 joints = 12 actuators

    Fault types:
        healthy
        weak
        dead
        stuck
        noisy
    """
    def __init__(self, num_envs, device):

        self.num_envs = num_envs
        self.device = device

        self.num_actions = 12

        self.previous_actions = torch.zeros(
            num_envs,
            self.num_actions,
            device=device
        )
        self.stuck_actions = torch.zeros(
            num_envs,
            self.num_actions,
            device=device
        )
        self.stuck_active = torch.zeros(
            num_envs,
            self.num_actions,
            dtype=torch.bool,
            device=device
        )

    def reset(self, env_ids=None):

        if env_ids is None:

            self.previous_actions.zero_()
            self.stuck_actions.zero_()
            self.stuck_active.zero_()

        else:

            self.previous_actions[env_ids] = 0
            self.stuck_actions[env_ids] = 0
            self.stuck_active[env_ids] = False

    def sample_fault(self):

        fault_types = [

            "healthy",
            "weak",
            "dead",
            "stuck",
            "noisy"

        ]

        return random.choice(fault_types)

    def sample_leg_failure(self):

        """
        Select failed leg.

        A1 joint indexing:

        FL:
        0 1 2

        FR:
        3 4 5

        RL:
        6 7 8

        RR:
        9 10 11
        """
        legs = {

            "FL":[0,1,2],

            "FR":[3,4,5],

            "RL":[6,7,8],

            "RR":[9,10,11]
        }

        leg = random.choice(
            list(legs.keys())
        )

        return legs[leg]

    def apply(
            self,
            actions,
            fault_type,
            fault_joints,
            severity=0.5,
            env_id=0
    ):

        modified_actions = actions.clone()
        original_actions = actions.clone()

        if isinstance(fault_joints, torch.Tensor):
            fault_joints = fault_joints.tolist()

        # Healthy
        if fault_type == "healthy":
            pass

        # Weak actuator
        elif fault_type == "weak":
            modified_actions[:, fault_joints] *= severity

        # Dead actuator
        elif fault_type == "dead":
            modified_actions[:, fault_joints] = 0.0

        # Stuck actuator
        elif fault_type == "stuck":

            for joint in fault_joints:

                if not self.stuck_active[env_id, joint]:

                    self.stuck_actions[env_id, joint] = actions[0, joint]

                    self.stuck_active[env_id, joint] = True

                modified_actions[:, joint] = (
                    self.stuck_actions[env_id, joint]
                )

        # Noisy actuator
        elif fault_type == "noisy":
            noise = torch.randn_like(
                modified_actions[:, fault_joints]
            )

            modified_actions[:, fault_joints] += (
                severity * noise
            )

        else:
            raise ValueError(
                f"Unknown fault type: {fault_type}"
            )

        modified_actions = torch.nan_to_num(
            modified_actions,
            nan=0.0,
            posinf=1.0,
            neginf=-1.0
        )

        modified_actions = torch.clamp(
            modified_actions,
            -1.0,
            1.0
        )

        self.previous_actions[
            env_id:env_id + 1
        ].copy_(modified_actions)
        if fault_type == "dead":
            print(
                "DEAD CHECK | joints:",
                fault_joints,
                "| before:",
                original_actions[0, fault_joints].detach().cpu().tolist(),
                "| after:",
                modified_actions[0, fault_joints].detach().cpu().tolist()
            )
        return modified_actions
