import mediapy
import os
from waymax import datatypes
import joblib
import tensorflow as tf
from . import utils
from . import i24_visualization

def rawPlayback(scenario_path, result_folder):
    state = utils.getSimulatorStateFromFile(scenario_path)
    state = datatypes.update_state_by_log(state, num_steps=10)
    # Single frame (initial state). Set use_log_traj=True to draw the ground-truth bbox history
    img0 = i24_visualization.i24_plot_simulator_state(state)
    os.makedirs(result_folder, exist_ok=True)
    img_path = os.path.join(result_folder, "first_image.png")
    video_path = os.path.join(result_folder, "video.mp4")
    mediapy.write_image(img_path, img0)

    # Log playback (advance the state by following the recorded trajectories)
    imgs = []
    cur = state
    for _ in range(state.remaining_timesteps):      # number of future steps in the log
        cur = datatypes.update_state_by_log(cur, num_steps=1)
        imgs.append(i24_visualization.i24_plot_simulator_state(cur))

    mediapy.write_video(video_path, imgs, fps=10)                # WOMD/Waymax are at 10 Hz

def timespacePlayback(scenario_path, result_folder):
    with tf.device('/CPU:0'):
        state = utils.getSimulatorStateFromFile(scenario_path)
        state = datatypes.update_state_by_log(state, num_steps=state.remaining_timesteps)
        os.makedirs(result_folder, exist_ok=True)
        image_path = os.path.join(result_folder, os.path.basename(scenario_path+".png"))
        i24_visualization.plotTimeSpaceOverTrajectory(state["roadgraph_points"], state["sim_trajectory"], utils.extractValidAgentsFromWaymaxTrajectory(state["sim_trajectory"]), figure_path=image_path)

if __name__ == "__main__":
    with tf.device('/CPU:0'):
        dir_path = "subsets_tf/"
        results_path = "i24_results_diagram_playback/"
        jobs = 12
        entries = [os.path.join(dir_path, entry) for entry in os.listdir(dir_path)]
        joblib.Parallel(n_jobs=jobs)(joblib.delayed(timespacePlayback)(entry, results_path) for entry in entries)
        #rawPlayback("subsets_tf/-1_309712.3695_1669823699.9.tfrecord", "i24_result/")

