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


    def reset(self, env_ids=None):

        if env_ids is None:

            self.previous_actions.zero_()

        else:

            self.previous_actions[env_ids] = 0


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


        # --------------------
        # Healthy
        # --------------------

        if fault_type=="healthy":

            return modified_actions



        # --------------------
        # Weak actuator
        # Torque reduction
        # --------------------

        elif fault_type=="weak":

            modified_actions[:,fault_joints] *= severity



        # --------------------
        # Dead actuator
        # No torque
        # --------------------

        elif fault_type=="dead":

            modified_actions[:,fault_joints]=0



        # --------------------
        # Stuck actuator
        # Hold previous command
        # --------------------

        elif fault_type=="stuck":

            modified_actions[:,fault_joints] = (
                self.previous_actions[env_id:env_id+1,fault_joints]
            )



        # --------------------
        # Noisy actuator
        # --------------------

        elif fault_type=="noisy":

            noise=torch.randn_like(
                modified_actions[:,fault_joints]
            )

            modified_actions[:,fault_joints] += (
                severity*noise
            )



        self.previous_actions[env_id:env_id+1] = modified_actions


        return modified_actions
