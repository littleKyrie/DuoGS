#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os
import logging
from argparse import ArgumentParser
import shutil
import sqlite3
import struct
from contextlib import closing
from pathlib import Path


def print_feature_statistics(database_path):
    # Read completed matching results without creating or modifying a database.
    database_uri = Path(database_path).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(database_uri, uri=True)) as connection:
        images = connection.execute(
            "SELECT images.image_id, COALESCE(keypoints.rows, 0) "
            "FROM images LEFT JOIN keypoints USING(image_id) ORDER BY images.image_id"
        ).fetchall()
        if not images:
            print("\nCOLMAP feature statistics unavailable (no images in database).")
            return

        # A feature matched to several views counts once in its source image.
        matched_features = {image_id: bytearray(count) for image_id, count in images}
        for pair_id, count, columns, data in connection.execute(
            "SELECT pair_id, rows, cols, data FROM two_view_geometries WHERE rows > 0"
        ):
            image_id1, image_id2 = divmod(pair_id, 2147483647)
            if columns != 2 or data is None or len(data) != count * 8:
                raise ValueError("Invalid verified match data for pair " + str(pair_id))
            if image_id1 not in matched_features or image_id2 not in matched_features:
                raise ValueError("Verified match references an unknown image")
            first, second = matched_features[image_id1], matched_features[image_id2]
            for index1, index2 in struct.iter_unpack("<II", data):
                if index1 >= len(first) or index2 >= len(second):
                    raise ValueError("Verified match references an invalid feature index")
                first[index1] = 1
                second[index2] = 1

        pairs, positive_pairs, minimum, maximum, average = connection.execute(
            "SELECT COUNT(*), COALESCE(SUM(rows > 0), 0), MIN(rows), MAX(rows), AVG(rows) "
            "FROM two_view_geometries"
        ).fetchone()

    # Include images and stored pairs with zero matches in their respective means.
    extracted = [count for _, count in images]
    verified = [sum(flags) for flags in matched_features.values()]
    print("\nCOLMAP feature statistics (geometrically verified database matches)")
    print(f"Images in database = {len(images)}")
    print(f"Extracted features per image (all images)  min={min(extracted)}, "
          f"max={max(extracted)}, mean={sum(extracted) / len(extracted):.2f}")
    print(f"Unique verified-matched features per image (all images)  min={min(verified)}, "
          f"max={max(verified)}, mean={sum(verified) / len(verified):.2f}")
    if pairs:
        print(f"Verified matches per image pair (all stored pairs)  min={minimum}, "
              f"max={maximum}, mean={average:.2f}")
    else:
        print("Verified matches per image pair  unavailable (no stored pairs)")
    print(f"Image pairs with verified matches = {positive_pairs}/{pairs}")


# This Python script is based on the shell converter script provided in the MipNerF 360 repository.
parser = ArgumentParser("Colmap converter")
parser.add_argument("--no_gpu", action='store_true')
parser.add_argument("--skip_matching", action='store_true')
parser.add_argument("--source_path", "-s", required=True, type=str)
parser.add_argument("--camera", default="SIMPLE_RADIAL", type=str)
parser.add_argument("--colmap_executable", default="", type=str)
parser.add_argument("--resize", action="store_true")
parser.add_argument("--magick_executable", default="", type=str)
args = parser.parse_args()
colmap_command = '"{}"'.format(args.colmap_executable) if len(args.colmap_executable) > 0 else "colmap"
magick_command = '"{}"'.format(args.magick_executable) if len(args.magick_executable) > 0 else "magick"
use_gpu = 1 if not args.no_gpu else 0

if not args.skip_matching:
    os.makedirs(args.source_path + "/distorted/sparse", exist_ok=True)

    ## Feature extraction
    feat_extracton_cmd = colmap_command + " feature_extractor "\
        "--database_path " + args.source_path + "/distorted/database.db \
        --image_path " + args.source_path + "/input \
        --ImageReader.single_camera 0 \
        --ImageReader.camera_model " + args.camera + " \
        --SiftExtraction.use_gpu " + str(use_gpu)
    exit_code = os.system(feat_extracton_cmd)
    if exit_code != 0:
        logging.error(f"Feature extraction failed with code {exit_code}. Exiting.")
        exit(exit_code)

    ## Feature matching
    feat_matching_cmd = colmap_command + " exhaustive_matcher \
        --database_path " + args.source_path + "/distorted/database.db \
        --SiftMatching.use_gpu " + str(use_gpu)
    exit_code = os.system(feat_matching_cmd)
    if exit_code != 0:
        logging.error(f"Feature matching failed with code {exit_code}. Exiting.")
        exit(exit_code)

    ### Bundle adjustment
    # The default Mapper tolerance is unnecessarily large,
    # decreasing it speeds up bundle adjustment steps.
    mapper_cmd = (colmap_command + " mapper \
        --database_path " + args.source_path + "/distorted/database.db \
        --image_path "  + args.source_path + "/input \
        --output_path "  + args.source_path + "/distorted/sparse \
        --Mapper.ba_global_function_tolerance=0.000001")
    exit_code = os.system(mapper_cmd)
    if exit_code != 0:
        logging.error(f"Mapper failed with code {exit_code}. Exiting.")
        exit(exit_code)

### Image undistortion
## We need to undistort our images into ideal pinhole intrinsics.
img_undist_cmd = (colmap_command + " image_undistorter \
    --image_path " + args.source_path + "/input \
    --input_path " + args.source_path + "/distorted/sparse/0 \
    --output_path " + args.source_path + "\
    --output_type COLMAP")
exit_code = os.system(img_undist_cmd)
if exit_code != 0:
    logging.error(f"Mapper failed with code {exit_code}. Exiting.")
    exit(exit_code)

files = os.listdir(args.source_path + "/sparse")
os.makedirs(args.source_path + "/sparse/0", exist_ok=True)
# Copy each file from the source directory to the destination directory
for file in files:
    if file == '0':
        continue
    source_file = os.path.join(args.source_path, "sparse", file)
    destination_file = os.path.join(args.source_path, "sparse", "0", file)
    shutil.move(source_file, destination_file)

if(args.resize):
    print("Copying and resizing...")

    # Resize images.
    os.makedirs(args.source_path + "/images_2", exist_ok=True)
    os.makedirs(args.source_path + "/images_4", exist_ok=True)
    os.makedirs(args.source_path + "/images_8", exist_ok=True)
    # Get the list of files in the source directory
    files = os.listdir(args.source_path + "/images")
    # Copy each file from the source directory to the destination directory
    for file in files:
        source_file = os.path.join(args.source_path, "images", file)

        destination_file = os.path.join(args.source_path, "images_2", file)
        shutil.copy2(source_file, destination_file)
        exit_code = os.system(magick_command + " mogrify -resize 50% " + destination_file)
        if exit_code != 0:
            logging.error(f"50% resize failed with code {exit_code}. Exiting.")
            exit(exit_code)

        destination_file = os.path.join(args.source_path, "images_4", file)
        shutil.copy2(source_file, destination_file)
        exit_code = os.system(magick_command + " mogrify -resize 25% " + destination_file)
        if exit_code != 0:
            logging.error(f"25% resize failed with code {exit_code}. Exiting.")
            exit(exit_code)

        destination_file = os.path.join(args.source_path, "images_8", file)
        shutil.copy2(source_file, destination_file)
        exit_code = os.system(magick_command + " mogrify -resize 12.5% " + destination_file)
        if exit_code != 0:
            logging.error(f"12.5% resize failed with code {exit_code}. Exiting.")
            exit(exit_code)

try:
    print_feature_statistics(os.path.join(args.source_path, "distorted", "database.db"))
except (sqlite3.Error, OSError, ValueError) as error:
    logging.warning("Could not read COLMAP feature statistics: %s", error)

print("Done.")
