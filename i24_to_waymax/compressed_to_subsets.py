import os
import numpy
from . import inception_to_compressed

feet_to_meters = 0.3048

def convertEntryToMeters(entry):
    new_entry = {}
    for key in inception_to_compressed.desired_keys:
        if (key == "x_position") or (key == "y_position"):
            new_entry[key] = [value * feet_to_meters for value in entry[key]]
        elif (key == "starting_x") or (key == "ending_x") or (key == "length") or (key == "width") or (key == "height"):
            new_entry[key] = entry[key] * feet_to_meters
        else:
            new_entry[key] = entry[key]
    return new_entry

def xRegionOverlaps(region_start_x, region_end_x, x_steps, direction):
    #print(region_start_x, region_end_x, direction)
    #if direction == -1:
    #region_start_x, region_end_x = region_end_x, region_start_x
    for x in x_steps:
        if (x >= region_start_x) and (x <= region_end_x):
            return True
    return False

def yRegionValid(y_steps, direction):
    #min_lateral = 0.0 if direction == -1 else -20.7264
    #max_lateral = 20.7264 if direction == -1 else 0.0
    #min_lateral = 0.0 if direction == -1 else -68.0
    #max_lateral = 68.0 if direction == -1 else 0.0
    min_lateral = 0.0 if direction == -1 else -150.0
    max_lateral = 150.0 if direction == -1 else 0.0
    return (min(y_steps) >= min_lateral) and (max(y_steps) <= max_lateral)

def isLongEnough(entry):
    return (entry["last_timestamp"] - entry["first_timestamp"]) > 15.0

def selectRegion(data, start_time, end_time, start_x, end_x, direction):
    new_data = []
    for entry in data:
        #if (entry["first_timestamp"] >= start_time) and (entry["last_timestamp"] <= end_time) and (entry["starting_x"] >= start_x) and (entry["ending_x"] <= end_x) and (entry["direction"] == direction):
        if (entry["first_timestamp"] >= start_time) and (entry["last_timestamp"] <= end_time) \
        and (entry["direction"] == direction) \
        and isLongEnough(entry) \
        and xRegionOverlaps(start_x, end_x, entry["x_position"], direction) \
        and yRegionValid(entry["y_position"], direction):
            entry = convertEntryToMeters(entry)
            new_data.append(entry)
    return new_data

def createRegions(target_dir, data):
    timestamp_window = 300
    x_window = 5280 # one mile
    #x_window = 10560 # two miles
    start_timestamp = 1669820390.8
    end_timestamp = start_timestamp + timestamp_window # Five minutes in both directions
    #start_timestamp = 1669809599.9
    #end_timestamp = 1669823990.78
    start_x = 309712.3695
    #end_x = 331860.5676
    end_x = start_x + x_window
    # Westbound
    direction_options = [-1]


    os.makedirs(target_dir, exist_ok=True)
    for current_direction in direction_options:
        for start_x_current in numpy.arange(start_x, end_x, x_window):
            end_x_current = start_x_current + x_window
            for start_time_current in numpy.arange(start_timestamp, end_timestamp, timestamp_window):
                end_time_current = start_time_current + timestamp_window
                region = selectRegion(data, start_time_current, end_time_current, start_x_current, end_x_current, current_direction)
                path = os.path.join(target_dir, f"{current_direction}_{start_x_current}_{start_time_current}.json")
                print(path)
                if len(region) > 0:
                    print(path, "selected!")
                    inception_to_compressed.saveJSONFile(path, region)

if __name__ == "__main__":
    original_data = inception_to_compressed.loadEncodedJSONFile("11-30-2022/compressed_new.json")
    createRegions("subsets/", original_data)