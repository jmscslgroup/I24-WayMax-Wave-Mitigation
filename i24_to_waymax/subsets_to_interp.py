import os
import joblib
import numpy
from . import inception_to_compressed

'''
[
    "_id",
    "timestamp",
    "x_position",
    "y_position",
    "starting_x",
    "ending_x",
    "length",
    "width",
    "height",
    "direction",
    "first_timestamp",
    "last_timestamp",
    "coarse_vehicle_class"
]
'''


def getInfoAndID(path):
    id = os.path.splitext(os.path.basename(path))[0]
    info = id.split("_")
    #Info: [direction, start x, start time]
    info[0] = int(info[0])
    info[1] = float(info[1])
    info[2] = float(info[2])
    return id, info

def interpolateJSONEntry(entry, info):
    timestamp_window = 300
    x_window = 5280 # one mile
    #x_window = 10560 # two miles
    time_increment = 0.1 # 10 hz
    first_timestamp = round(max(entry["first_timestamp"], info[2]) - info[2], 1)
    last_timestamp = round(min(entry["last_timestamp"], info[2] + timestamp_window) - info[2], 1)
    timestamp = numpy.round(numpy.arange(first_timestamp, last_timestamp + time_increment, time_increment), decimals=1)
    entry_timestamp = numpy.array(entry["timestamp"]) - info[2]
    x_position = numpy.interp(timestamp, entry_timestamp, entry["x_position"])
    y_position = numpy.interp(timestamp, entry_timestamp, entry["y_position"])
    starting_x = x_position[0]
    ending_x = x_position[-1]
    length = entry["length"]
    width = entry["width"]
    height = entry["height"]
    direction = entry["direction"]
    coarse_vehicle_class = entry["coarse_vehicle_class"]
    new_entry = {}
    new_entry["_id"] = entry["_id"]
    new_entry["timestamp"] = timestamp.tolist()
    new_entry["x_position"] = x_position.tolist()
    new_entry["y_position"] = y_position.tolist()
    new_entry["starting_x"] = starting_x
    new_entry["ending_x"] = ending_x
    new_entry["length"] = length
    new_entry["width"] = width
    new_entry["height"] = height
    new_entry["direction"] = direction
    new_entry["first_timestamp"] = first_timestamp
    new_entry["last_timestamp"] = last_timestamp
    new_entry["origin_timestamp"] = info[2]
    new_entry["coarse_vehicle_class"] = coarse_vehicle_class
    return new_entry
    
def convertJSONToInterpolated(path):
    folder_path = "subsets_interp/"
    os.makedirs(folder_path, exist_ok=True)
    data = inception_to_compressed.loadJSONFile(path)
    id, info = getInfoAndID(path)
    new_json = []
    for entry in data:
        new_json.append(interpolateJSONEntry(entry, info))
    final_path = os.path.join(folder_path, os.path.basename(path))
    inception_to_compressed.saveJSONFile(final_path, new_json)

if __name__ == "__main__":
    dir_path = "subsets/"
    jobs = 32
    entries = [os.path.join(dir_path, entry) for entry in os.listdir(dir_path)]
    print(entries)
    joblib.Parallel(n_jobs=jobs)(joblib.delayed(convertJSONToInterpolated)(entry) for entry in entries)