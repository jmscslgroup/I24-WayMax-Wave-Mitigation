import os, math
import numpy as np
import joblib
import json
import tensorflow as tf
from . import interp_to_dict

def varlen_features_description():
    STATE_FLOATS = ["x","y","z","velocity_x","velocity_y","yaw","length","width","height"]
    SPLITS = ["past","current","future"]  # include the ones you actually wrote
    desc = {
        "scenario/id": tf.io.FixedLenFeature([], tf.string),
        "sdc_track_index": tf.io.FixedLenFeature([], tf.string),
        "current_time_index": tf.io.FixedLenFeature([], tf.string),

        # time stamps per split (variable-length 1D)
        "state/past/timestamp_micros":    tf.io.FixedLenFeature([], tf.string),
        "state/current/timestamp_micros": tf.io.FixedLenFeature([], tf.string),
        "state/future/timestamp_micros":  tf.io.FixedLenFeature([], tf.string),

        # agent metadata (variable N)
        "state/id":   tf.io.FixedLenFeature([], tf.string),
        "state/type": tf.io.FixedLenFeature([], tf.string),
        "state/tracks_to_predict": tf.io.FixedLenFeature([], tf.string),
        "state/objects_of_interest": tf.io.FixedLenFeature([], tf.string),
        "state/is_sdc": tf.io.FixedLenFeature([], tf.string),


        # roadgraph (variable P)
        "roadgraph_samples/xyz":  tf.io.FixedLenFeature([], tf.string),  # flat len = 3P
        "roadgraph_samples/dir":  tf.io.FixedLenFeature([], tf.string),  # flat len = 3P
        "roadgraph_samples/type": tf.io.FixedLenFeature([], tf.string),    # len = P
        "roadgraph_samples/id":   tf.io.FixedLenFeature([], tf.string),    # len = P
        "roadgraph_samples/valid": tf.io.FixedLenFeature([], tf.string),    # len = P (optional)
    }
    # per-split state fields (variable N×Tsplit flattened)
    for split in SPLITS:
        for k in STATE_FLOATS:
            desc[f"state/{split}/{k}"] = tf.io.FixedLenFeature([], tf.string)
        desc[f"state/{split}/valid"] = tf.io.FixedLenFeature([], tf.string)
    return desc

def parseTFFile(path, compression_type="GZIP"):
    raw = next(iter(tf.data.TFRecordDataset(path, compression_type=compression_type)))
    original_example = tf.io.parse_single_example(raw, varlen_features_description())
    STATE_FLOATS = ["x","y","z","velocity_x","velocity_y","yaw","length","width","height"]
    SPLITS = ["past","current","future"]  # include the ones you actually wrote
    key_type_table = {
        "scenario/id": np.bytes_,
        "sdc_track_index": np.int64,
        "current_time_index": np.int64,

        # time stamps per split (variable-length 1D)
        "state/past/timestamp_micros":    np.int64,
        "state/current/timestamp_micros": np.int64,
        "state/future/timestamp_micros":  np.int64,

        # agent metadata (variable N)
        "state/id":   np.int64,
        "state/type": np.int64,
        "state/tracks_to_predict": np.int64,
        "state/objects_of_interest": np.int64,
        "state/is_sdc": np.int64,

        # roadgraph (variable P)
        "roadgraph_samples/xyz":  tf.io.FixedLenFeature([], np.float32),  # flat len = 3P
        "roadgraph_samples/dir":  tf.io.FixedLenFeature([], np.float32),  # flat len = 3P
        "roadgraph_samples/type": tf.io.FixedLenFeature([], np.int64),    # len = P
        "roadgraph_samples/id":   tf.io.FixedLenFeature([], np.int64),    # len = P
        "roadgraph_samples/valid": tf.io.FixedLenFeature([], np.int64),    # len = P (optional
    }
    for split in SPLITS:
        for k in STATE_FLOATS:
            key_type_table[f"state/{split}/{k}"] = tf.io.FixedLenFeature([], np.float32)
        key_type_table[f"state/{split}/valid"] = tf.io.FixedLenFeature([], np.int64)
    new_example = {}
    for key, value in key_type_table.items():
        if "yaw" in key:
            vel_yaw_key, bbox_yaw_key = key.replace("yaw", "vel_yaw"), key.replace("yaw", "bbox_yaw")
            new_example[vel_yaw_key], new_example[bbox_yaw_key] = tf.io.parse_tensor(original_example[key], key_type_table[key]), tf.io.parse_tensor(original_example[key], key_type_table[key])
        else:
            new_example[key] = tf.io.parse_tensor(original_example[key], key_type_table[key])
    agent_N = new_example["state/id"].shape[0]
    for split in SPLITS:
        key = f"state/{split}/timestamp_micros"
        new_example[key] = tf.tile(tf.expand_dims(new_example[key], axis=0), multiples=[agent_N, 1])
    return new_example

# ---------- TF Example helpers ----------
#def _float_feature(a):  return tf.train.Feature(float_list=tf.train.FloatList(value=np.asarray(a, dtype=np.float32).ravel()))
#def _int64_feature(a):  return tf.train.Feature(int64_list=tf.train.Int64List(value=np.asarray(a, dtype=np.int64).ravel()))
#def _bytes_feature(s):  return tf.train.Feature(bytes_list=tf.train.BytesList(value=[s if isinstance(s, bytes) else str(s).encode()]))
def _tensor_bytes_feature(arr, dtype):
    t = tf.convert_to_tensor(arr, dtype=dtype)
    b = tf.io.serialize_tensor(t).numpy()          # includes dtype + shape metadata
    return tf.train.Feature(bytes_list=tf.train.BytesList(value=[b]))

def _float_feature(a):  return _tensor_bytes_feature(a, np.float32)
def _int64_feature(a):  return _tensor_bytes_feature(a, np.int64)
def _bytes_feature(a):  return _tensor_bytes_feature(a, np.bytes_)

def sliceTime(arr, idxs):
    """Take time indices from a [N,T] or [T] array."""
    a = np.asarray(arr)
    if a.ndim == 2:  # [N,T]
        return a[:, idxs]
    elif a.ndim == 1:  # [T]
        return a[idxs]
    else:
        raise ValueError(f"Unexpected ndim {a.ndim} for time-sliced array.")

def addStateSplit(feats, name, arr, past_idx, curr_idx, fut_idx, is_bool=False):
    caster = _int64_feature if is_bool else _float_feature
    feats[f"state/past/{name}"]    = caster(sliceTime(arr, past_idx))
    feats[f"state/current/{name}"] = caster(sliceTime(arr, curr_idx))
    if len(fut_idx) > 0:
        feats[f"state/future/{name}"] = caster(sliceTime(arr, fut_idx))

def inspectFeatureDict(f):
    bad = []
    for k, v in f.items():
        if not isinstance(k, str):
            bad.append((k, type(k), "KEY_NOT_STR"))
        if not isinstance(v, tf.train.Feature):
            bad.append((k, type(v), "VALUE_NOT_FEATURE"))
    if bad:
        for k, t, why in bad[:10]:
            print(f"[BAD] {k!r}: {t}  ({why})")
        raise TypeError("Feature dict has invalid entries (see [BAD] above).")
    print("✅ All keys are str and all values are tf.train.Feature")

def createWOMDFeaturePack(scn):
    with tf.device('/CPU:0'):
        # Unpack basics
        t0   = 10
        ids  = np.asarray(scn["ids"],   dtype=np.int64)
        types = np.asarray(scn["types"], dtype=np.int64)
        T    = np.array(scn["timestamps_us"]).shape[0]
        N    = ids.shape[0]

        # Indices for WOMD splits (10/1/≤80)
        past_len, fut_len = t0, T-(t0 + 1)
        assert t0 >= past_len, "Need ≥10 past frames before current_time_index"
        past_idx = np.arange(t0 - past_len, t0, dtype=int)
        curr_idx = np.array([t0], dtype=int)
        fut_end  = min(T, t0 + 1 + fut_len)
        fut_idx  = np.arange(t0 + 1, fut_end, dtype=int)

        # Build feature dict
        f = {}
        # scenario/meta
        f["scenario/id"]         = _bytes_feature(scn["scenario_id"])
        f["sdc_track_index"]     = _int64_feature([int(scn["sdc_track_index"])])
        f["current_time_index"]  = _int64_feature([t0])

        # time stamps (store per split; Waymax loaders accept this layout)
        stamps = np.asarray(scn["timestamps_us"], dtype=np.int64)
        stamps = stamps - stamps[0]
        f["state/past/timestamp_micros"]    = _int64_feature(stamps[past_idx])
        f["state/current/timestamp_micros"] = _int64_feature(stamps[curr_idx])
        if len(fut_idx) > 0:
            f["state/future/timestamp_micros"] = _int64_feature(stamps[fut_idx])

        # per-agent static
        f["state/id"]   = _int64_feature(ids)
        f["state/type"] = _int64_feature(types)
        f["state/is_sdc"] = _int64_feature(scn["is_sdc"])
        f["state/objects_of_interest"] = _int64_feature(scn["objects_of_interest"])
        f["state/tracks_to_predict"] = _int64_feature(scn["tracks_to_predict"])

        # per-agent, per-time (add all required fields)
        addStateSplit(f, "x",         scn["x"],       past_idx, curr_idx, fut_idx)
        addStateSplit(f, "y",         scn["y"],       past_idx, curr_idx, fut_idx)
        # z=0 everywhere (if you don't have elevation)
        z = np.zeros_like(scn["x"], dtype=np.float32)
        addStateSplit(f, "z",         z,              past_idx, curr_idx, fut_idx)
        addStateSplit(f, "velocity_x",scn["vx"],      past_idx, curr_idx, fut_idx)
        addStateSplit(f, "velocity_y",scn["vy"],      past_idx, curr_idx, fut_idx)
        addStateSplit(f, "yaw",       scn["yaw"],     past_idx, curr_idx, fut_idx)
        addStateSplit(f, "length",    scn["length"],  past_idx, curr_idx, fut_idx)
        addStateSplit(f, "width",     scn["width"],   past_idx, curr_idx, fut_idx)
        addStateSplit(f, "height",    scn["height"],  past_idx, curr_idx, fut_idx)
        # valid: store as int64 (0/1)
        valid = np.asarray(scn["valid"], dtype=np.int64)
        addStateSplit(f, "valid",     valid,          past_idx, curr_idx, fut_idx, is_bool=True)

        # roadgraph (minimal)
        rg = scn["roadgraph"]
        f["roadgraph_samples/xyz"]  = _float_feature(np.asarray(rg["xyz"], dtype=np.float32))
        f["roadgraph_samples/dir"]  = _float_feature(np.asarray(rg["dir"], dtype=np.float32))
        f["roadgraph_samples/type"] = _int64_feature(np.asarray(rg["type"], dtype=np.int64).reshape(-1, 1))
        f["roadgraph_samples/id"]   = _int64_feature(np.asarray(rg["id"],   dtype=np.int64).reshape(-1, 1))
        if "valid" in rg:
            f["roadgraph_samples/valid"] = _int64_feature(np.asarray(rg["valid"], dtype=np.int64).reshape(-1, 1))
        inspectFeatureDict(f)
        return f

def packWOMD(scn):
    with tf.device('/CPU:0'):
        f = createWOMDFeaturePack(scn)
        return tf.train.Example(features=tf.train.Features(feature=f))

def loadDictJSON(scenario_path):
    with open(scenario_path, "r") as f:
        scenario = json.load(f)
    return scenario

def writeWOMDTFRecord(scenario_path, folder_path, compression="GZIP"):
    """
    scenario: scenario dict as described above
    out_pattern: e.g., '/path/i24_waymax_train-id.tfrecord'
    compression: 'GZIP' or None
    """
    scenario = loadDictJSON(scenario_path)

    options = None
    if compression:
        options = tf.io.TFRecordOptions(compression_type=compression)
    relative_tf_path = scenario["scenario_id"] + ".tfrecord"
    path = os.path.join(folder_path, relative_tf_path)
    with tf.io.TFRecordWriter(path, options=options) as w:
        ex = packWOMD(scenario)
        w.write(ex.SerializeToString())
        print(f"Wrote {scenario_path} scenario to {path}")

if __name__ == "__main__":
    dir_path = "subsets_dict/"
    target_dir_path = "subsets_tf/"
    os.makedirs(target_dir_path, exist_ok=True)
    jobs = 1
    entries = [os.path.join(dir_path, entry) for entry in os.listdir(dir_path)]
    joblib.Parallel(n_jobs=jobs)(joblib.delayed(writeWOMDTFRecord)(entry, target_dir_path) for entry in entries)