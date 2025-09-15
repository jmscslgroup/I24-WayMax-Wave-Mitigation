import tensorflow as tf
import numpy as np
from waymax.dataloader import womd_factories, womd_utils
import sys
sys.path.append(".")
from i24_to_waymax import dict_to_tf

def ensureNoTrafficLights(example_all: dict, time_key="all"):
    """
    Ensures traffic_light_state/<time_key>/* keys exist with zero lights.
    T is the number of timesteps in your aggregated 'all' axis.
    """
    T = example_all[f"state/{time_key}/x"].shape[1]
    prefix = f"traffic_light_state/{time_key}"
    # minimal fields Waymax expects
    example_all[f"{prefix}/x"]     = np.zeros((16, T), dtype=np.float32)
    example_all[f"{prefix}/y"]     = np.zeros((16, T), dtype=np.float32)
    example_all[f"{prefix}/z"]     = np.zeros((16, T), dtype=np.float32)
    example_all[f"{prefix}/state"] = np.zeros((16, T), dtype=np.int64)   # enum ints
    example_all[f"{prefix}/valid"] = np.zeros((16, T), dtype=np.int64)
    example_all[f"{prefix}/id"] = np.zeros((16, T), dtype=np.int64)   # 0/1 mask

    return example_all

def getSimulatorStateFromFile(scenario_path, compression_type="GZIP"):
    raw = dict_to_tf.parseTFFile(scenario_path)
    example_np = {k: v.numpy() for k, v in raw.items()}       # to NumPy
    # Aggregate past/current/future → all (if needed)
    example_np = womd_utils.aggregate_time_tensors(example_np)
    example_np = ensureNoTrafficLights(example_np)
    state = womd_factories.simulator_state_from_womd_dict(example_np, time_key="all")
    return state

def extractValidAgentsFromWaymaxTrajectory(traj):
    print("Entering!")
    valid_sum = tf.reduce_sum(traj["valid"].astype(int), axis=1)
    condition = tf.where(valid_sum > 0)
    return np.array(tf.reshape(condition, -1))

def extractAgentTrajectoryFromWaymaxTrajectory(traj, agent_id):
    agent_traj = {}
    for key in traj.keys():
        agent_traj[key] = traj[key][agent_id, traj["valid"][agent_id, :]]
    return agent_traj


    