import os
import joblib
import numpy
from cbor2 import dumps, loads
import base64
from . import inception_to_compressed

def getInfoAndID(path):
    id = os.path.splitext(os.path.basename(path))[0]
    info = id.split("_")
    #Info: [direction, start x, start time]
    info[0] = int(info[0])
    info[1] = float(info[1])
    info[2] = float(info[2])
    return id, info

def build_westbound_roadgraph(
    x_min_m: float,
    x_max_m: float,
    sample_step_m: float = 2.0,
    n_lanes: int = 4,
    lane_width_m: float = 12.0,
    add_centerlines: bool = True,
    add_edges: bool = False,
    shoulder_width_m: float = 0.0,
):

    """
    Returns a dict suitable for your TFExample writer under 'roadgraph':
      { 'xyz': [P,3], 'dir': [P,3], 'type': [P], 'id': [P], 'valid': [P] }
    All directions point strictly west: dir = (-1, 0, 0).
    Types are set to 0 (UNKNOWN), which is safe for Waymax.
    """
    total_lane_w = n_lanes * lane_width_m                  # roadway width (lanes only)
    min_data_y = 0
    max_data_y = total_lane_w + (1 * shoulder_width_m) # northmost shoulder goes past our polylines by default

    xs = numpy.arange(x_min_m, x_max_m + 1e-9, sample_step_m)

    xyz_list, dir_list, type_list, id_list = [], [], [], []

    # Helper to append a straight polyline at fixed y
    def add_polyline_at_y(y_const):
        start_idx = len(id_list)
        for x in xs:
            xyz_list.append([x, y_const, 0.0])
            dir_list.append([-1.0, 0.0, 0.0])          # strictly westbound
            type_list.append(0)                        # UNKNOWN (safe default)
            id_list.append(start_idx)                  # same id for one polyline segment
        # If you prefer each point to have a unique id, use:
        # id_list[-len(xs):] = list(range(start_idx, start_idx + len(xs)))

    # 1) Lane centerlines (even # of lanes is symmetric about y=0)
    if add_centerlines:
        # Offsets: [-1.5, -0.5, +0.5, +1.5] * lane_w for n_lanes=4
        offsets = (numpy.arange(n_lanes) + 0.5) * lane_width_m
        for y0 in offsets:
            add_polyline_at_y(float(y0))

    # 2) Roadway edges (shoulders)
    if add_edges:
        half_w = total_lane_w / 2.0
        y_left  =  half_w + shoulder_width_m
        y_right = -half_w - shoulder_width_m
        max_data_y = max_data_y + shoulder_width_m # Add the right shoulder
        add_polyline_at_y(float(y_left))
        add_polyline_at_y(float(y_right))

    xyz = numpy.asarray(xyz_list, dtype=numpy.float32)
    direc = numpy.asarray(dir_list, dtype=numpy.float32)
    types = numpy.asarray(type_list, dtype=numpy.int64)
    # Give each point a unique id (int64). If you want per-polyline ids, adjust above instead.
    ids = numpy.arange(len(xyz_list), dtype=numpy.int64)
    valid = numpy.ones((len(xyz_list),), dtype=numpy.int64)

    return {
        "xyz": xyz,          # [P,3]
        "dir": direc,        # [P,3]  (-1,0,0) for west
        "type": types,       # [P]    0=UNKNOWN (fine for Waymax)
        "id": ids,           # [P]
        "valid": valid,       # [P],
        "min_data_y": min_data_y,
        "max_data_y": max_data_y
    }

def build_eastbound_roadgraph(
    x_min_m: float,
    x_max_m: float,
    sample_step_m: float = 2.0,
    n_lanes: int = 4,
    lane_width_m: float = 12.0,
    add_centerlines: bool = True,
    add_edges: bool = False,
    shoulder_width_m: float = 0.0,
):
    total_lane_w = n_lanes * lane_width_m
    min_data_y = -total_lane_w - (1 * shoulder_width_m) # Southernmost shoulder goes negative by default
    max_data_y = 0

    xs = numpy.arange(x_min_m, x_max_m + 1e-9, sample_step_m)

    xyz_list, dir_list, type_list, id_list = [], [], [], []

    def add_polyline_at_y(y_const):
        start_idx = len(id_list)
        for x in xs:
            xyz_list.append([x, y_const, 0.0])
            dir_list.append([+1.0, 0.0, 0.0])          # strictly eastbound
            type_list.append(0)                        # UNKNOWN is fine
            id_list.append(start_idx)                  # per-polyline id

    # Lane centerlines (even # lanes symmetric about y=0)
    if add_centerlines:
        #offsets = (numpy.arange(n_lanes) - (n_lanes - 1) / 2.0) * lane_width_m
        offsets = (-numpy.arange(n_lanes) + 0.5) * lane_width_m
        for y0 in offsets:
            add_polyline_at_y(float(y0))

    # Road edges (optionally add shoulders)
    if add_edges:
        half_w = total_lane_w / 2.0
        y_top  =  half_w + shoulder_width_m
        y_bot  = -half_w - shoulder_width_m
        min_data_y = min_data_y - shoulder_width_m # Incorporate southernmost shoulder
        add_polyline_at_y(float(y_top))
        add_polyline_at_y(float(y_bot))

    xyz  = numpy.asarray(xyz_list, dtype=numpy.float32)
    dire = numpy.asarray(dir_list, dtype=numpy.float32)
    rtype= numpy.asarray(type_list, dtype=numpy.int64)
    rids = numpy.arange(len(xyz_list), dtype=numpy.int64)    # unique per point
    valid= numpy.ones((len(xyz_list),), dtype=numpy.int64)

    return {
        "xyz": xyz, 
        "dir": dire, 
        "type": rtype, 
        "id": rids, 
        "valid": valid,
        "min_data_y": min_data_y,
        "max_data_y": max_data_y
    }

def generateRoadGraph(start_x, x_window, lanes, lane_size, shoulder_size, direction):
    if direction == 1:
        return build_eastbound_roadgraph(start_x, start_x + x_window, 2.0, lanes, lane_size, shoulder_width_m=shoulder_size)
    return build_westbound_roadgraph(start_x, start_x + x_window, 2.0, lanes, lane_size, shoulder_width_m=shoulder_size)

def createBlankDict(id, agent_count, time_origin, start_x, direction):
    #timestamp_window = 300
    x_window = 1609.344 # one mile
    timestamp_window = 300
    #x_window = 3218.688 # two miles
    end_x = start_x + x_window if direction == 1 else start_x - x_window
    time_increment = 0.1 # 10 hz
    lanes = 4
    lane_size = 3.6576 # 12 feet lanes
    shoulder_size = 3.048 # 10 foot shoulder
    # We take our last timestamp and throw it out so we can do velocity and whatnot
    timestamps_us = (numpy.round(numpy.arange(time_origin, time_origin + timestamp_window, time_increment), decimals=1) * 1000000).astype(int)
    timestamp_count = len(timestamps_us)
    scenario = {
        # identifiers
        "scenario_id": id,
        "sdc_track_index": 0,                 # pick any valid agent index as ego
        "current_time_index": 0,             # Beginning!

        # time grid
        "timestamps_us": timestamps_us,

        # per-agent time series (all float32 unless noted)
        "ids":      numpy.zeros(agent_count).astype(int),
        "types":    numpy.ones(agent_count).astype(int),  # 1 = VEHICLE
        "is_sdc":   numpy.zeros(agent_count).astype(int),
        "objects_of_interest":   numpy.zeros(agent_count).astype(int),
        "tracks_to_predict":   numpy.zeros(agent_count).astype(int),
        "x":        numpy.zeros((agent_count, timestamp_count)),
        "y":        numpy.zeros((agent_count, timestamp_count)),
        "vx":       numpy.zeros((agent_count, timestamp_count)),
        "vy":       numpy.zeros((agent_count, timestamp_count)),
        "yaw":      numpy.zeros((agent_count, timestamp_count)),
        "length":   numpy.zeros((agent_count, timestamp_count)),  # constant over time is fine
        "width":    numpy.zeros((agent_count, timestamp_count)),
        "height":   numpy.zeros((agent_count, timestamp_count)),
        "valid":    numpy.zeros((agent_count, timestamp_count)).astype(int),

        # minimal roadgraph (static)
        "roadgraph": generateRoadGraph(start_x, x_window, lanes, lane_size, shoulder_size, direction),
        "current_total_vehicles": 0 # internal use
    }
    return scenario


def updateJsonWithEntry(new_json, entry, eps=1e-1):
    if len(entry["timestamp"]) == 0:
        return
    new_id = new_json["current_total_vehicles"]
    T = len(new_json["timestamps_us"])
    new_json["ids"][new_id] = new_id
    new_json["length"][new_id] = numpy.repeat(entry["length"], T)
    new_json["width"][new_id] = numpy.repeat(entry["width"], T)
    new_json["height"][new_id] = numpy.repeat(entry["height"], T)
    new_json["current_total_vehicles"] = new_json["current_total_vehicles"] + 1
    current_timestamp_index = 0
    for i, timestamp_us in enumerate(new_json["timestamps_us"]):
        if ((len(entry["timestamp"]) - 1) <= current_timestamp_index):
            return
        timestamp_normal = round(timestamp_us / 1000000.0, 1)
        entry_current_timestamp = entry["timestamp"][current_timestamp_index] + entry["origin_timestamp"]
        if (entry_current_timestamp - timestamp_normal) > eps:
            #print("WayMax timestamp too low ", entry_current_timestamp, timestamp_normal)
            continue
        while (abs(entry_current_timestamp - timestamp_normal) > eps):
            current_timestamp_index = current_timestamp_index + 1
            if ((len(entry["timestamp"]) - 1) <= current_timestamp_index):
                return
            entry_current_timestamp = entry["timestamp"][current_timestamp_index] + entry["origin_timestamp"]
            #print("Entry timestamp too low ", entry_current_timestamp, timestamp_normal)
            continue
        #print("Valid!")
        x, y = entry["x_position"][current_timestamp_index], entry["y_position"][current_timestamp_index]
        x2, y2 = entry["x_position"][current_timestamp_index + 1], entry["y_position"][current_timestamp_index + 1]
        t, t2 = entry["timestamp"][current_timestamp_index], entry["timestamp"][current_timestamp_index + 1]
        vx, vy = (x2 - x) / (t2 - t), (y2 - y) / (t2 - t)
        yaw = numpy.arctan2(vy, vx)
        new_json["x"][new_id][i], new_json["y"][new_id][i] = x, y
        new_json["vx"][new_id][i], new_json["vy"][new_id][i] = vx, vy
        new_json["yaw"][new_id][i] = yaw
        new_json["valid"][new_id][i] = 1
        #print(x, y, x2, y2, t, t2, vx, vy, yaw)

def dumpJSONList(l):
    return l
    #return base64.b64encode(dumps(l)).decode("ascii")

def restoreJSONList(l):
    return l
    #return loads(base64.b64decode(l.encode("ascii")))

def postProcessJSON(new_json):
    new_json["timestamps_us"] = (new_json["timestamps_us"].tolist())
    new_json["ids"] = (new_json["ids"].tolist())
    new_json["types"] = (new_json["types"].tolist())
    new_json["is_sdc"] = (new_json["is_sdc"].tolist())
    new_json["objects_of_interest"] = (new_json["objects_of_interest"].tolist())
    new_json["tracks_to_predict"] = (new_json["tracks_to_predict"].tolist())
    new_json["x"] = (new_json["x"].tolist())
    new_json["y"] = (new_json["y"].tolist())
    new_json["vx"] = (new_json["vx"].tolist())
    new_json["vy"] = (new_json["vy"].tolist())
    new_json["yaw"] = (new_json["yaw"].tolist())
    new_json["length"] = (new_json["length"].tolist())
    new_json["width"] = (new_json["width"].tolist())
    new_json["height"] = (new_json["height"].tolist())
    new_json["valid"] = (new_json["valid"].tolist())
    new_json["roadgraph"]["xyz"] = (new_json["roadgraph"]["xyz"].tolist())
    new_json["roadgraph"]["dir"] = (new_json["roadgraph"]["dir"].tolist())
    new_json["roadgraph"]["type"] = (new_json["roadgraph"]["type"].tolist())
    new_json["roadgraph"]["id"] = (new_json["roadgraph"]["id"].tolist())
    new_json["roadgraph"]["valid"] = (new_json["roadgraph"]["valid"].tolist())

def reversePostProcessJSON(new_json):
    new_json["timestamps_us"] = new_json["timestamps_us"]
    new_json["ids"] = new_json["ids"]
    new_json["types"] = restoreJSONList(new_json["types"])
    new_json["is_sdc"] = restoreJSONList(new_json["is_sdc"])
    new_json["objects_of_interest"] = restoreJSONList(new_json["objects_of_interest"])
    new_json["tracks_to_predict"] = restoreJSONList(new_json["tracks_to_predict"])
    new_json["x"] = restoreJSONList(new_json["x"])
    new_json["y"] = restoreJSONList(new_json["y"])
    new_json["vx"] = restoreJSONList(new_json["vx"])
    new_json["vy"] = restoreJSONList(new_json["vy"])
    new_json["yaw"] = restoreJSONList(new_json["yaw"])
    new_json["length"] = restoreJSONList(new_json["length"])
    new_json["width"] = restoreJSONList(new_json["width"])
    new_json["height"] = restoreJSONList(new_json["height"])
    new_json["valid"] = restoreJSONList(new_json["valid"])
    new_json["roadgraph"]["xyz"] = restoreJSONList(new_json["roadgraph"]["xyz"])
    new_json["roadgraph"]["dir"] = restoreJSONList(new_json["roadgraph"]["dir"])
    new_json["roadgraph"]["type"] = restoreJSONList(new_json["roadgraph"]["type"])
    new_json["roadgraph"]["id"] = restoreJSONList(new_json["roadgraph"]["id"])
    new_json["roadgraph"]["valid"] = restoreJSONList(new_json["roadgraph"]["valid"])

def convertInterpToDict(path):
    feet_to_meters = 0.3048
    #max_agents = 5000
    max_agents = 1015
    folder_path = "subsets_dict/"
    os.makedirs(folder_path, exist_ok=True)
    data = inception_to_compressed.loadJSONFile(path)
    id, info = getInfoAndID(path)
    new_json = createBlankDict(id, max_agents, info[2], info[1] * feet_to_meters, info[0])
    for entry in data:
        updateJsonWithEntry(new_json, entry)
    postProcessJSON(new_json)
    final_path = os.path.join(folder_path, os.path.basename(path))
    inception_to_compressed.saveJSONFile(final_path, new_json)    

if __name__ == "__main__":
    dir_path = "subsets_interp/"
    jobs = 1
    entries = [os.path.join(dir_path, entry) for entry in os.listdir(dir_path)]
    joblib.Parallel(n_jobs=jobs)(joblib.delayed(convertInterpToDict)(entry) for entry in entries)