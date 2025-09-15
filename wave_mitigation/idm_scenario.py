import dataclasses, jax
from waymax import config as wconfig
from waymax import dataloader, env, dynamics, visualization, agents
import mediapy
import jax
import os
from waymax import datatypes
import joblib
import tensorflow as tf
from . import utils
from . import i24_visualization
from jax import numpy as jnp
from waymax.agents import IDMRoutePolicy
from waymax.agents import sim_agent

# 2) Control mask: control all vehicles that are valid in the current step.
def control_all_valid(_state):
    # shape (..., N); bool mask
    return _state.log_trajectory.valid[..., _state.timestep].astype(bool)

class IDMVariableHZActor(IDMRoutePolicy):
    def __init__(self, dt, **kwargs):
        super().__init__(**kwargs)
        self.dt = dt

    def update_trajectory(
        self, state: datatypes.SimulatorState
    ) -> datatypes.TrajectoryUpdate:
        """Returns a trajectory update of shape (..., num_objects, 1)."""
        # new_speed = (..., num_objects), new_valid = (..., num_objects)
        new_speed, new_valid = self.update_speed(state, dt=self.dt)
        next_traj = self._get_next_trajectory_by_projection(
            state.log_trajectory,
            state.current_sim_trajectory,
            new_speed,
            new_valid,
            dt=self.dt,
        )

        return datatypes.TrajectoryUpdate(
            x=next_traj.x,
            y=next_traj.y,
            yaw=next_traj.yaw,
            vel_x=next_traj.vel_x,
            vel_y=next_traj.vel_y,
            valid=next_traj.valid,
        )

# 3) Built-in IDM policy (defaults: desired_vel=30 m/s, etc.)
idm = IDMRoutePolicy(is_controlled_func=control_all_valid,
    desired_vel=35.0,       # tweak to taste (m/s)
    safe_time_headway=0.0,  # s
    min_spacing=2.0,        # m
    max_accel=2.0,          # m/s^2
    max_decel=2.0,          # m/s^2
    delta=4.0,
)


def idmPlayback(scenario_path, burn_in_period=600):
    with tf.device('/CPU:0'):
        state = utils.getSimulatorStateFromFile(scenario_path)
        #state = datatypes.update_state_by_log(state, num_steps=burn_in_period)

        # 4) Run the rollout with StateDynamics (required for SimAgentActor policies).
        dyn = dynamics.StateDynamics()
        our_env = env.MultiAgentEnvironment(
            dynamics_model=dyn,
            config=dataclasses.replace(
                wconfig.EnvironmentConfig(),
                max_num_objects=1015,
                init_steps=burn_in_period,
                controlled_object=wconfig.ObjectType.VALID,
            ),
        )
        actors = [idm]
        #jit_step = our_env.step
        #jit_select_action_list = [actor.select_action for actor in actors]
        jit_step = jax.jit(our_env.step)
        jit_select_action_list = [jax.jit(actor.select_action) for actor in actors]
        '''
        def step_once(state, _):
            # select actions for all actors, step dynamics once
            outputs = [jit_select_action({}, state, None, None) for jit_select_action in jit_select_action_list]
            action = agents.merge_actions(outputs)
            next_state = jit_step(state, action)
            print("stepped!")
            return next_state, None

        final_state, _ = jax.lax.scan(step_once, init=state, xs=None, length=state.remaining_timesteps)  # returns only last
        '''
        states = [our_env.reset(state)]
        for i in range(burn_in_period):      # number of future steps in the log
            current_state = states[0]
            outputs = [jit_select_action({}, current_state, None, None) for jit_select_action in jit_select_action_list]
            action = agents.merge_actions(outputs)
            next_state = jit_step(current_state, action)
            states[0] = next_state
        current_state = states[0]
        return current_state

def idmPlaybackStandalone(scenario_path, result_folder, burn_in_period=600):
    os.makedirs(result_folder, exist_ok=True)
    image_path = os.path.join(result_folder, os.path.basename(scenario_path+".png"))
    current_state = idmPlayback(scenario_path, burn_in_period)
    print("Saving data...")
    valid_agents = utils.extractValidAgentsFromWaymaxTrajectory(current_state["sim_trajectory"])
    print("Valid check done!")
    i24_visualization.plotTimeSpaceOverTrajectory(current_state["roadgraph_points"], current_state["sim_trajectory"], valid_agents, figure_path=image_path)

if __name__ == "__main__":
    with tf.device('/CPU:0'):
        dir_path = "subsets_tf/"
        results_path = "i24_results_diagram_idm/"
        jobs = 12
        entries = [os.path.join(dir_path, entry) for entry in os.listdir(dir_path)]
        joblib.Parallel(n_jobs=jobs)(joblib.delayed(idmPlaybackStandalone)(entry, results_path) for entry in entries)
        #rawPlayback("subsets_tf/-1_309712.3695_1669823699.9.tfrecord", "i24_result/")

