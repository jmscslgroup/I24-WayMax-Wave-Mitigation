from waymax import config as waymax_config
from waymax import datatypes
from waymax.env.wrappers import brax_wrapper
from waymax.utils import geometry
from waymax.visualization import color
from waymax.visualization import utils
from waymax.visualization.viz import *
from . import utils as i24_utils
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable

def coloredLine(x, y, c, ax, **lc_kwargs):
    """
    Plot a line with a color specified along the line by a third value.

    It does this by creating a collection of line segments. Each line segment is
    made up of two straight lines each connecting the current (x, y) point to the
    midpoints of the lines connecting the current point with its two neighbors.
    This creates a smooth line with no gaps between the line segments.

    Parameters
    ----------
    x, y : array-like
        The horizontal and vertical coordinates of the data points.
    c : array-like
        The color values, which should be the same size as x and y.
    ax : Axes
        Axis object on which to plot the colored line.
    **lc_kwargs
        Any additional arguments to pass to matplotlib.collections.LineCollection
        constructor. This should not include the array keyword argument because
        that is set to the color argument. If provided, it will be overridden.

    Returns
    -------
    matplotlib.collections.LineCollection
        The generated line collection representing the colored line.
    """

    # Default the capstyle to butt so that the line segments smoothly line up
    default_kwargs = {"capstyle": "butt"}
    default_kwargs.update(lc_kwargs)

    # Compute the midpoints of the line segments. Include the first and last points
    # twice so we don't need any special syntax later to handle them.
    x = np.asarray(x)
    y = np.asarray(y)
    x_midpts = np.hstack((x[0], 0.5 * (x[1:] + x[:-1]), x[-1]))
    y_midpts = np.hstack((y[0], 0.5 * (y[1:] + y[:-1]), y[-1]))

    # Determine the start, middle, and end coordinate pair of each line segment.
    # Use the reshape to add an extra dimension so each pair of points is in its
    # own list. Then concatenate them to create:
    # [
    #   [(x1_start, y1_start), (x1_mid, y1_mid), (x1_end, y1_end)],
    #   [(x2_start, y2_start), (x2_mid, y2_mid), (x2_end, y2_end)],
    #   ...
    # ]
    coord_start = np.column_stack((x_midpts[:-1], y_midpts[:-1]))[:, np.newaxis, :]
    coord_mid = np.column_stack((x, y))[:, np.newaxis, :]
    coord_end = np.column_stack((x_midpts[1:], y_midpts[1:]))[:, np.newaxis, :]
    segments = np.concatenate((coord_start, coord_mid, coord_end), axis=1)

    lc = LineCollection(segments, **default_kwargs)
    lc.set_array(c)  # set the colors of each segment

    return ax.add_collection(lc)

def i24_plot_simulator_state(
    state: datatypes.SimulatorState,
    batch_idx: int = -1,
    highlight_obj: waymax_config.ObjectType = waymax_config.ObjectType.SDC,
) -> np.ndarray:
    if batch_idx > -1:
        if len(state.shape) != 1:
            raise ValueError('Expecting one batch dimension, got %s' % len(state.shape))
        state = _index_pytree(state, batch_idx)
    if state.shape:
        raise ValueError('Expecting 0 batch dimension, got %s' % len(state.shape))
    min_x, max_x = float(state['roadgraph_points']['x'].min()), float(state['roadgraph_points']['x'].max())
    min_y, max_y = float(state['roadgraph_points']['y'].min()), float(state['roadgraph_points']['y'].max())
    origin_x, origin_y = (min_x + max_x) / 2.0, (min_y + max_y) / 2.0
    x_length, y_length = max_x - min_x, max_y - min_y

    back_x, front_x = (x_length / 2.0) + 100.0, (x_length / 2.0) + 100.0
    back_y, front_y = (y_length / 2.0) + 50.0, (y_length / 2.0) + 50.0

    viz_config = utils.VizConfig()
    viz_config.back_x, viz_config.front_x = back_x, front_x
    viz_config.back_y, viz_config.front_y = back_y, front_y
    viz_config.px_per_meter = 4
    viz_config.show_agent_id = False
    viz_config.center_agent_idx = -1
    viz_config.verbose = True
    fig, ax = utils.init_fig_ax(viz_config)

    # 1. Plots trajectory.
    traj = state.sim_trajectory
    indices = np.arange(traj.num_objects) if viz_config.show_agent_id else None
    is_controlled = datatypes.get_control_mask(
        state.object_metadata, highlight_obj
    )
    plot_trajectory(
        ax, traj, is_controlled, time_idx=state.timestep, indices=indices
    )  # pytype: disable=wrong-arg-types  # jax-ndarray

    # 2. Plots road graph elements.
    plot_roadgraph_points(ax, state.roadgraph_points, verbose=False)

    ax.axis((
        origin_x - viz_config.back_x,
        origin_x + viz_config.front_x,
        origin_y - viz_config.back_y,
        origin_y + viz_config.front_y,
    ))

    return utils.img_from_fig(fig)

def plotTimeSpaceOverTrajectory(roadgraph, traj, agents, linewidth=1.0, alpha=0.5, westbound=True, figure_path=None):
    vmin, vmax = 0.0, 40.0
    cmap = LinearSegmentedColormap.from_list("red_to_green", ["#b30000", "#00a65a"])
    norm = Normalize(vmin=vmin, vmax=vmax, clip=True)
    """
    Draws each vehicle trajectory as a thin line: time (x) vs distance s (y).
    """
    roadgraph_x_values = roadgraph["x"][roadgraph["valid"]]
    roadgraph_x_min, roadgraph_x_max = roadgraph_x_values.min(), roadgraph_x_values.max()
    timestamp_values = traj["timestamp_micros"][traj["valid"]]
    timestamp_min, timestamp_max = timestamp_values.min() / 1000000.0, timestamp_values.max() / 1000000.0
    fig, ax = plt.subplots(figsize=(16, 12))
    for agent_id in agents:
        traj_agent = i24_utils.extractAgentTrajectoryFromWaymaxTrajectory(traj, agent_id)
        traj_agent_timestamp = np.array(traj_agent["timestamp_micros"]) / 1000000.0
        traj_agent_x = np.array(traj_agent["x"])
        traj_agent_speed = np.abs(np.array(traj_agent["vel_x"]))
        if westbound:
            traj_agent_x = (traj_agent_x - roadgraph_x_max) * -1
        else:
            traj_agent_x = (traj_agent_x - roadgraph_x_min)
        if len(traj_agent["x"]) == 0:
            continue
        coloredLine(traj_agent_timestamp, traj_agent_x, traj_agent_speed, ax, cmap=cmap, norm=norm, linewidth=linewidth, alpha=alpha)
        ax.plot(traj_agent_timestamp, traj_agent_x, lw=linewidth, alpha=alpha)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Distance along road s (m)")
    ax.set_title("Time–Space Diagram (lines)")
    roadgraph_x_min, roadgraph_x_max = 0, roadgraph_x_max - roadgraph_x_min
    ax.set_ylim(roadgraph_x_min, roadgraph_x_max)
    ax.set_xlim(timestamp_min, timestamp_max)
    ax.grid(True, ls=":", alpha=0.4)
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=0.02)
    cbar.set_label("Speed (m/s)")
    # optional ticks at key thresholds
    cbar.set_ticks([vmin, (vmin+vmax)/2, vmax])
    if figure_path is None:
        plt.show()
    else:
        plt.savefig(figure_path)