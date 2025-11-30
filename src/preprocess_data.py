import os
import io
import glob
import multiprocessing as mp
from dataclasses import dataclass
from enum import Enum

import numpy as np
import tensorflow as tf
import pyarrow as pa
import pyarrow.parquet as pq

from waymo_open_dataset.protos import end_to_end_driving_data_pb2 as e2e_pb2
import boto3

s3 = boto3.client("s3")
S3_BUCKET = "waymo-vlm-data"   # your bucket


# ----------------------------
# Config & Enums
# ----------------------------

@dataclass
class Config:
    split: str                # "train", "val", "test"
    downsample: int = 4       # image downsampling factor
    batch_size: int = 64      # parquet batch size
    num_workers: int = max(mp.cpu_count() // 2, 1)


class Camera(Enum):
    FRONT = 1
    FRONT_LEFT = 2
    FRONT_RIGHT = 3
    SIDE_LEFT = 4
    SIDE_RIGHT = 5
    REAR_LEFT = 6
    REAR = 7
    REAR_RIGHT = 8


# ----------------------------
# Schema
# ----------------------------

def build_schema():
    base_fields = [
        pa.field("name", pa.string()),
        pa.field("past_pos", pa.list_(pa.float32())),
        pa.field("past_vel", pa.list_(pa.float32())),
        pa.field("past_acc", pa.list_(pa.float32())),
        pa.field("future_pos", pa.list_(pa.float32())),
        pa.field("intent", pa.uint8()),
    ]

    cam_fields = [
        pa.field(f"IMAGE_{cam.value}_{cam.name}", pa.binary())
        for cam in Camera
    ]

    return pa.schema(base_fields + cam_fields)


SCHEMA = build_schema()


# ----------------------------
# Frame & image helpers
# ----------------------------

def decode_and_downsample(image_bytes, factor: int) -> bytes:
    img = tf.io.decode_image(image_bytes).numpy()
    new_h = img.shape[0] // factor
    new_w = img.shape[1] // factor
    resized = tf.image.resize(img, (new_h, new_w), method="bicubic").numpy().astype(np.uint8)

    buf = io.BytesIO()
    np.savez_compressed(buf, resized)
    return buf.getvalue()


def parse_frame(frame: e2e_pb2.E2EDFrame, cfg: Config) -> dict:
    rec = {}

    rec["name"] = frame.frame.context.name

    rec["past_pos"] = np.stack(
        [frame.past_states.pos_x, frame.past_states.pos_y], axis=1
    ).flatten().tolist()

    rec["past_vel"] = np.stack(
        [frame.past_states.vel_x, frame.past_states.vel_y], axis=1
    ).flatten().tolist()

    rec["past_acc"] = np.stack(
        [frame.past_states.accel_x, frame.past_states.accel_y], axis=1
    ).flatten().tolist()

    rec["future_pos"] = np.stack(
        [frame.future_states.pos_x, frame.future_states.pos_y], axis=1
    ).flatten().tolist()

    rec["intent"] = frame.intent

    # Camera images
    for img in frame.frame.images:
        if img.name == 0:
            continue
        cam_enum = Camera(img.name)
        key = f"IMAGE_{cam_enum.value}_{cam_enum.name}"
        rec[key] = decode_and_downsample(img.image, cfg.downsample)

    return rec


# ----------------------------
# TFRecord -> Parquet
# ----------------------------

def process_tfrecord(path: str, cfg: Config, dst_dir: str):
    file_num = int(os.path.basename(path).split("-")[-3])
    out_local = os.path.join(dst_dir, f"{cfg.split}_{file_num}.parquet")
    out_s3_key = f"{cfg.split}/{cfg.split}_{file_num}.parquet"

    ds = tf.data.TFRecordDataset([path], compression_type="")
    writer = pq.ParquetWriter(out_local, schema=SCHEMA, compression="GZIP")

    records = []
    for idx, raw in enumerate(ds.as_numpy_iterator()):
        frame = e2e_pb2.E2EDFrame()
        frame.ParseFromString(raw)
        records.append(parse_frame(frame, cfg))

        if len(records) >= cfg.batch_size:
            batch = pa.RecordBatch.from_pylist(records, schema=SCHEMA)
            writer.write_batch(batch)
            records = []

    if records:
        batch = pa.RecordBatch.from_pylist(records, schema=SCHEMA)
        writer.write_batch(batch)

    writer.close()
    print(f"[✓] wrote local {out_local}")

    # Upload to S3
    print(f"[↑] uploading to s3://{S3_BUCKET}/{out_s3_key}")
    s3.upload_file(out_local, S3_BUCKET, out_s3_key)
    print(f"[✓] uploaded")

    # Delete local file to save space
    os.remove(out_local)
    print(f"[🗑] deleted local {out_local}")


def worker_entry(args):
    chunk, cfg, dst_dir = args
    for path in chunk:
        process_tfrecord(path, cfg, dst_dir)


# ----------------------------
# Batch download commands
# ----------------------------

def build_gsutil_commands(split: str, src_dir: str):
    cmds = []
    for i in range(0, 10):
        shard = f"000{i}"
        cmd = (
            "gsutil -m cp -R "
            f"gs://waymo_open_dataset_end_to_end_camera_v_1_0_0/{split}*tfrecord-{shard}* "
            f"{src_dir}/"
        )
        cmds.append(cmd)
    return cmds


# ----------------------------
# Main driver
# ----------------------------

def run(cfg: Config):
    # We'll use /data on the EC2 (mounted volume)
    src_dir = "/data/waymo_open_dataset_end_to_end_camera_v_1_0_0"
    dst_dir = f"/data/waymo_open_dataset_end_to_end_camera_v_1_0_0_parquet_v0_1"
    if cfg.split in ("val", "test"):
        dst_dir = f"{dst_dir}_{cfg.split}"

    os.makedirs(src_dir, exist_ok=True)
    os.makedirs(dst_dir, exist_ok=True)

    cmds = build_gsutil_commands(cfg.split, src_dir)

    print(f"[info] using {cfg.num_workers} workers")

    for batch_idx, cmd in enumerate(cmds):
        print("\n=======================================")
        print(f"[batch {batch_idx}] downloading from GCS")
        print(cmd)
        print("=======================================\n")

        # Clear previous raw files
        os.system(f"rm -rf {src_dir}/*")

        # Download new batch
        os.system(cmd)

        # Collect tfrecord files
        files = sorted(
            glob.glob(os.path.join(src_dir, "*")),
            key=lambda x: int(x.split("-")[-3])
        )

        # Split work across processes
        chunks = np.array_split(files, cfg.num_workers)
        tasks = [(list(chunk), cfg, dst_dir) for chunk in chunks if len(chunk) > 0]

        print(f"[batch {batch_idx}] processing {len(files)} files")

        with mp.Pool(cfg.num_workers) as pool:
            pool.map(worker_entry, tasks)

        print(f"[✓] finished batch {batch_idx}")

    print("\n[✓] all batches completed")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=str, required=True, help="train / val / test")
    args = parser.parse_args()

    cfg = Config(split=args.split)
    run(cfg)