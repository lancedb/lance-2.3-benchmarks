"""Decode original images to fixed-width pixels, preserving missing modalities."""
from collections import defaultdict
import hashlib
import io
import json
import os
from pathlib import Path
import numpy as np
from PIL import Image, UnidentifiedImageError
import pyarrow as pa

ROWS = int(os.environ.get("OXE_ROWS", "2048"))
input_path = Path(os.environ.get("OXE_INPUT", "data/oxe.arrow"))
with pa.memory_map(str(input_path), "r") as source:
    table = pa.ipc.open_file(source).read_all().slice(0, ROWS)
observations = table["observation"].combine_chunks()
images = {}
for field in observations.type:
    if not pa.types.is_binary(field.type):
        continue
    values = observations.field(field.name)
    first = next(v.as_py() for v in values if v.is_valid)
    try:
        Image.open(io.BytesIO(first))
    except UnidentifiedImageError:
        continue
    variants = {}
    for value in values:
        if value.is_valid:
            pixels = np.asarray(Image.open(io.BytesIO(value.as_py())))
            key = (pixels.shape, str(pixels.dtype))
            variants[key] = field.name + "_pixels_" + "x".join(map(str,pixels.shape)) + "_" + str(pixels.dtype)
    images[field.name] = variants

fields = []
for field in observations.type:
    if field.name not in images:
        fields.append(field)
    else:
        for (shape,dtype),name in sorted(images[field.name].items()):
            data_type = pa.list_(pa.field("item",pa.from_numpy_dtype(np.dtype(dtype))),int(np.prod(shape)))
            fields.append(pa.field(name,data_type,metadata={"pixel_shape":json.dumps(shape),"source_field":field.name}))
obs_type = pa.struct(fields)
schema = pa.schema([pa.field(field.name,obs_type) if field.name=="observation" else field for field in table.schema])
output = Path(os.environ.get("OXE_OUTPUT", f"data/oxe-tensors-{ROWS}.arrow"))
counts = defaultdict(lambda:{"slots":0,"nulls":0})
logical_bytes = 0
with pa.OSFile(str(output),"wb") as sink, pa.ipc.new_file(sink,schema) as writer:
    for batch in table.to_batches(max_chunksize=256):
        observation = batch.column(batch.schema.get_field_index("observation"))
        transformed = []
        for field in observation.type:
            values = observation.field(field.name)
            if field.name not in images:
                transformed.append(values)
                continue
            decoded = [np.asarray(Image.open(io.BytesIO(v.as_py()))) if v.is_valid else None for v in values]
            for (shape,dtype),name in sorted(images[field.name].items()):
                width = int(np.prod(shape))
                matrix = np.zeros((batch.num_rows,width),dtype=dtype)
                is_null = np.ones(batch.num_rows,dtype=bool)
                for row,pixels in enumerate(decoded):
                    if pixels is not None and pixels.shape==shape and str(pixels.dtype)==dtype:
                        matrix[row,:] = pixels.ravel()
                        is_null[row] = False
                array=pa.FixedSizeListArray.from_arrays(pa.array(matrix.ravel()),type=obs_type.field(name).type,mask=pa.array(is_null))
                transformed.append(array)
        obs = pa.StructArray.from_arrays(transformed,fields=list(obs_type))
        arrays = [obs if field.name=="observation" else batch.column(i) for i,field in enumerate(batch.schema)]
        result = pa.RecordBatch.from_arrays(arrays,schema=schema)
        writer.write_batch(result)
        logical_bytes += result.nbytes
        for field,values in zip(obs_type,transformed):
            counts[field.name]["slots"] += len(values)
            counts[field.name]["nulls"] += values.null_count
            counts[field.name]["type"] = str(field.type)
def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

metadata={"classification":"derived_real_pixel_tensor_workload","rows":ROWS,"rows_per_source":ROWS//4,"arrow_logical_bytes":logical_bytes,"input_sha256":_sha256_file(input_path),"ipc_sha256":_sha256_file(output),"conversion":"Original decoded pixels; no resize, masking, padding of valid pixels, or duplicated source rows. Incompatible resolutions get separate typed fields. Null physical child slots are zero-initialized, with parent validity representing absence.","fields":dict(counts)}
Path("results/tensor-dataset.json").write_text(json.dumps(metadata,indent=2))
print(json.dumps(metadata,indent=2),flush=True)
