from legged_gym.envs import *
from legged_gym.utils import task_registry, get_args

from fault_tolerant.fault_injection import ActuatorFaultInjector
from fault_tolerant.fault_scheduler import FaultScheduler


def main():

    args=get_args()
    print("="*60)
    print("sim_device         :", args.sim_device)
    print("pipeline           :", args.pipeline)
    print("rl_device          :", args.rl_device)
    print("headless           :", args.headless)
    print("="*60)

    args.task="a1"


    env, env_cfg = task_registry.make_env(
        name="a1",
        args=args
    )


    runner, train_cfg = task_registry.make_alg_runner(
        env=env,
        name="a1",
        args=args
    )


    print(
    "FAULT TOLERANT PPO TRAINING"
    )


    injector = ActuatorFaultInjector(
        env.num_envs,
        env.device
    )


    scheduler = FaultScheduler()


    # Standard PPO training

    runner.learn(
        num_learning_iterations=5000,
        init_at_random_ep_len=True
    )



if __name__=="__main__":

    main()
