from cbor2 import dumps, loads
import joblib
import base64
import json

desired_keys = [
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

def convertJSONRecord(entry):
    new_entry = {}
    for key in desired_keys:
        value = None
        if key == "_id":
            value = entry[key]["$oid"]
        else:
            value = base64.b64encode(dumps(entry[key])).decode("ascii")
        new_entry[key] = value
    return new_entry

def decodeJSONRecord(entry):
    new_entry = {}
    for key in entry:
        value = None
        if key == "_id":
            value = entry[key]
        else:
            value = loads(base64.b64decode(entry[key].encode("ascii")))
        new_entry[key] = value
    return new_entry

def convertJSONFile(path, jobs=32):
    json_data = loadJSONFile(path)
    results = joblib.Parallel(n_jobs=jobs)(joblib.delayed(convertJSONRecord)(json_data[i]) for i in range(len(json_data)))
    return results

def saveJSONFile(path, json_data):
    with open(path, "w+") as f:
        json.dump(json_data, f)

def loadJSONFile(path):
    with open(path, "r") as f:
        return json.load(f)

def loadEncodedJSONFile(path, jobs=32):
    encoded_data = loadJSONFile(path)
    unencoded_data = joblib.Parallel(n_jobs=jobs)(joblib.delayed(decodeJSONRecord)(encoded_data[i]) for i in range(len(encoded_data)))
    return unencoded_data

if __name__ == "__main__":
    data = convertJSONFile("11-30-2022/6386d89efb3ff533c12df167__post10.json")
    saveJSONFile("11-30-2022/compressed_new.json", data)