"""Deterministic real-data conversion; preparation is never part of timed runs."""
import hashlib
import json
from pathlib import Path
import tarfile
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import requests
from safe_pickle import load

ROOT = Path("data")
REVISION = "3cde9e791b4f9d3ad93efcdd1e47747f2c37edd1"
SOURCES = ["bridge", "jaco_play", "taco_play", "viola"]
LIMIT = 8192

def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def download(url, path):
    if not path.exists():
        temp = path.with_suffix(path.suffix + ".partial")
        with requests.get(url, stream=True, timeout=(30, 180)) as response:
            response.raise_for_status()
            with temp.open("wb") as out:
                for chunk in response.iter_content(1024*1024):
                    out.write(chunk)
        temp.rename(path)
    digest = sha256_file(path)
    return {"url": url, "bytes": path.stat().st_size, "sha256": digest}

def infer(value):
    if isinstance(value, dict):
        return pa.struct([pa.field(k, infer(v)) for k, v in sorted(value.items())])
    if isinstance(value, np.ndarray):
        dtype = pa.from_numpy_dtype(value.dtype)
        for size in reversed(value.shape):
            dtype = pa.list_(pa.field("item", dtype), size)
        return dtype
    if isinstance(value, np.generic):
        return pa.from_numpy_dtype(value.dtype)
    if isinstance(value, bool):
        return pa.bool_()
    if isinstance(value, bytes):
        return pa.binary()
    if isinstance(value, str):
        return pa.string()
    if isinstance(value, int):
        return pa.int64()
    if isinstance(value, float):
        return pa.float64()
    raise TypeError(type(value))

def clean(value):
    if isinstance(value, dict):
        result = {k: clean(v) for k, v in value.items()}
        # RLDS subdatasets use the same action key for incompatible domains.
        # Preserve both values in separate typed fields; do not coerce dimensions.
        if "terminate_episode" in result and isinstance(value["terminate_episode"], np.ndarray):
            result["terminate_episode_vector"] = result.pop("terminate_episode")
        if "gripper_closedness_action" in result and isinstance(value["gripper_closedness_action"], np.ndarray):
            result["gripper_closedness_action_vector"] = result.pop("gripper_closedness_action")
        return result
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value

def normalized_type(value):
    if isinstance(value, dict):
        fields = []
        for key, item in sorted(value.items()):
            if key in ["terminate_episode", "gripper_closedness_action"] and isinstance(item, np.ndarray):
                key += "_vector"
            fields.append(pa.field(key, normalized_type(item)))
        return pa.struct(fields)
    return infer(value)

def merge(types):
    if all(pa.types.is_struct(t) for t in types):
        keys = sorted({field.name for t in types for field in t})
        return pa.struct([pa.field(k, merge([t.field(k).type for t in types if k in [f.name for f in t]])) for k in keys])
    if not all(t.equals(types[0]) for t in types):
        raise TypeError(f"Unresolved source type conflict: {types}")
    return types[0]

def stats(array, prefix=""):
    result = {prefix: {"slots": len(array), "nulls": array.null_count, "type": str(array.type)}}
    if pa.types.is_struct(array.type):
        for field, child in zip(array.type, array.flatten()):
            result.update(stats(child, f"{prefix}.{field.name}".strip(".")))
    return result

def write_ipc(name, batches, schema):
    path = ROOT / f"{name}.arrow"
    with pa.OSFile(str(path), "wb") as out, pa.ipc.new_file(out, schema) as writer:
        for batch in batches:
            writer.write_batch(batch)
    with pa.memory_map(str(path), "r") as source:
        table = pa.ipc.open_file(source).read_all()
        counts = {}
        for field in table.schema:
            counts.update(stats(table[field.name].combine_chunks(), field.name))
        return {"rows": len(table), "arrow_logical_bytes": table.nbytes, "schema": str(schema), "fields": counts, "ipc_sha256": sha256_file(path)}

def main():
    ROOT.mkdir(exist_ok=True)
    metadata = {"classification": "data_preparation", "sources": {}, "datasets": {}}
    taxi = ROOT / "yellow_tripdata_2025-01.parquet"
    metadata["sources"]["taxi"] = download("https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2025-01.parquet", taxi)
    table = pq.read_table(taxi).replace_schema_metadata(None)
    metadata["datasets"]["taxi"] = write_ipc("taxi", table.to_batches(max_chunksize=16384), table.schema)
    print(json.dumps({"taxi_rows":len(table)}), flush=True)
    del table
    samples = {}
    schemas = []
    for name in SOURCES:
        path = ROOT / f"{name}_00000.tar"
        url = f"https://huggingface.co/datasets/jxu124/OpenX-Embodiment/resolve/{REVISION}/{name}/{path.name}"
        metadata["sources"][name] = download(url, path)
        rows = []
        with tarfile.open(path) as archive:
            for episode_index, member in enumerate(archive):
                episode = load(archive.extractfile(member).read())
                for step_index, step in enumerate(episode["steps"]):
                    schemas.append(normalized_type(step))
                    row = clean(step)
                    row.update(source=name, episode_index=episode_index, step_index=step_index)
                    rows.append(row)
                    if len(rows) == LIMIT:
                        break
                if len(rows) == LIMIT:
                    break
        if len(rows) != LIMIT:
            raise ValueError(f"{name}: only {len(rows)} source rows")
        samples[name] = rows
        print(json.dumps({"source":name,"rows":len(rows)}), flush=True)
    row_type = merge(schemas)
    schema = pa.schema(list(row_type) + [pa.field("source",pa.string()),pa.field("episode_index",pa.int64()),pa.field("step_index",pa.int64())])
    # Round-robin 64-step windows retain local temporal locality without grouping
    # whole embodiments into all-null pages. No values are removed or invented.
    batches = []
    for offset in range(0,LIMIT,64):
        rows = [row for name in SOURCES for row in samples[name][offset:offset+64]]
        batches.append(pa.RecordBatch.from_pylist(rows,schema=schema))
    metadata["datasets"]["oxe"] = write_ipc("oxe",batches,schema)
    metadata["oxe_transform"] = {"revision":REVISION,"steps_per_source":LIMIT,"order":"64-step source windows round-robin","binary_payloads":"original encoded bytes, no image transcoding","type_conflicts":"terminate_episode and gripper_closedness_action array forms get _vector suffix; other dimensions preserved as fixed-size lists"}
    Path("results/datasets.json.tmp").write_text(json.dumps(metadata,indent=2))
    Path("results/datasets.json.tmp").replace("results/datasets.json")
    print("Preparation complete",flush=True)

if __name__ == "__main__":
    main()
