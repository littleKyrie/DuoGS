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
import importlib.util
import subprocess
import tempfile
import sys
import json


def select_input_cameras(source, excluded_indices):
    directory = Path(source) / "input"
    suffixes = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
    names = sorted((path.relative_to(directory).as_posix() for path in directory.rglob("*")
                    if path.is_file() and path.suffix.lower() in suffixes), key=str.casefold)
    if len({name.casefold() for name in names}) != len(names):
        raise ValueError("Camera image names must be unique ignoring case")
    excluded = set(excluded_indices)
    if any(index < 1 or index > len(names) for index in excluded):
        raise ValueError(f"Camera indices must be in [1, {len(names)}] for the sorted input image list")
    records = [dict(index=index, name=name, excluded=index in excluded)
               for index, name in enumerate(names, start=1)]
    if sum(not record["excluded"] for record in records) < 2:
        raise ValueError("At least two input cameras must remain after exclusion")
    for record in records:
        if record["excluded"]:
            print(f"Excluded input camera {record['index']} = {record['name']}")
    return records


def write_camera_selection(source, records):
    path = Path(source) / "camera_selection.json"
    path.write_text(json.dumps(dict(index_base=1, ordering="relative image name, case-insensitive lexicographic",
                                    cameras=records), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Camera index mapping = {path}")


def colmap_reader():
    # Load the existing parser without importing the CUDA-dependent scene package.
    path = Path(__file__).resolve().parent / "scene" / "colmap_loader.py"
    spec = importlib.util.spec_from_file_location("convert_colmap_loader", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_camera_model(directory, reader):
    import numpy as np

    directory = Path(directory)
    if (directory / "cameras.bin").is_file() and (directory / "images.bin").is_file():
        return (reader.read_intrinsics_binary(str(directory / "cameras.bin")),
                reader.read_extrinsics_binary(str(directory / "images.bin")))
    # The training text loader restricts models to PINHOLE; calibration also needs distortion.
    cameras = {}
    for line in (directory / "cameras.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        fields = line.split()
        camera_id, model = int(fields[0]), fields[1]
        params = np.asarray(fields[4:], dtype=np.float64)
        if model not in reader.CAMERA_MODEL_NAMES or len(params) != reader.CAMERA_MODEL_NAMES[model].num_params:
            raise ValueError("Unsupported or invalid calibration camera " + model)
        cameras[camera_id] = reader.Camera(camera_id, model, int(fields[2]), int(fields[3]), params)
    return cameras, reader.read_extrinsics_text(str(directory / "images.txt"))


def write_initial_ply(directory):
    import numpy as np
    from plyfile import PlyData, PlyElement

    reader = colmap_reader()
    directory = Path(directory)
    if (directory / "points3D.bin").is_file():
        xyz, rgb, _ = reader.read_points3D_binary(str(directory / "points3D.bin"))
    else:
        xyz, rgb, _ = reader.read_points3D_text(str(directory / "points3D.txt"))
    if xyz is None or not len(xyz):
        raise ValueError("Triangulation produced no 3D points; inspect overlap and feature matches")
    if not np.isfinite(xyz).all():
        raise ValueError("Triangulation produced nonfinite 3D points")
    vertices = np.zeros(len(xyz), dtype=[(n, "f4") for n in ("x", "y", "z", "nx", "ny", "nz")] +
                        [(n, "u1") for n in ("red", "green", "blue")])
    for index, name in enumerate(("x", "y", "z")):
        vertices[name] = xyz[:, index]
    for index, name in enumerate(("red", "green", "blue")):
        vertices[name] = rgb[:, index]
    PlyData([PlyElement.describe(vertices, "vertex")]).write(str(directory / "points3d.ply"))
    print(f"Initial point cloud = {directory / 'points3d.ply'} ({len(xyz)} points)")


def reuse_calibration(args):
    import numpy as np
    from PIL import Image

    source = Path(args.source_path).resolve()
    calibration = Path(args.calibration_path).resolve()
    reference = calibration / "distorted" / "sparse" / "0"
    if not reference.is_dir():
        raise FileNotFoundError("Calibration must contain distorted/sparse/0 for raw first-frame images")
    if source == calibration or source in calibration.parents or calibration in source.parents:
        raise ValueError("Use separate, non-nested calibration and sequence directories")
    for name in ("distorted", "sparse", "images", "images_2", "images_4", "images_8"):
        if (source / name).exists():
            raise FileExistsError("Reuse requires a fresh output directory; already exists: " + str(source / name))
    reader = colmap_reader()
    cameras, images = read_camera_model(reference, reader)
    exclusions = getattr(args, "exclude_camera_indices", [])
    selection = select_input_cameras(source, exclusions) if exclusions else None
    excluded_names = {record["name"].casefold() for record in selection if record["excluded"]} if selection else set()
    selected = []
    for image in sorted(images.values(), key=lambda item: item.name):
        relative = Path(image.name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Calibration image names must be relative paths")
        if relative.as_posix().casefold() in excluded_names:
            continue
        path = source / "input" / relative
        if not path.is_file():
            logging.warning("Skipping missing calibrated view %s", image.name)
            continue
        camera = cameras[image.camera_id]
        with Image.open(path) as pixels:
            if pixels.size != (camera.width, camera.height):
                raise ValueError("Raw image/calibration dimensions differ: " + str(path))
        selected.append(image)
    if len(selected) < 2:
        raise ValueError("Reuse requires at least two calibrated views in source/input")

    executable = args.colmap_executable or "colmap"
    def run(command, *options):
        subprocess.run([executable, command, *map(str, options)], check=True)

    # Fresh features belong to the new first frame, while pose geometry stays fixed.
    source.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".reuse-", dir=source) as temporary:
        work = Path(temporary)
        database = work / "database.db"
        listing = work / "views.txt"
        listing.write_text("".join(image.name + "\n" for image in selected), encoding="utf-8")
        run("feature_extractor", "--database_path", database, "--image_path", source / "input",
            "--image_list_path", listing, "--ImageReader.single_camera_per_image", "1",
            "--SiftExtraction.use_gpu", "0" if args.no_gpu else "1")

        known = work / "known"
        known.mkdir()
        camera_lines, image_lines = [], []
        assigned_cameras = set()
        with closing(sqlite3.connect(database)) as connection, connection:
            for image in selected:
                row = connection.execute("SELECT image_id, camera_id FROM images WHERE name = ?", (image.name,)).fetchone()
                if row is None:
                    raise ValueError("Feature extraction failed to read view " + image.name)
                image_id, camera_id = row
                if camera_id in assigned_cameras:
                    raise ValueError("Feature extraction must assign a separate camera to each view")
                assigned_cameras.add(camera_id)
                camera = cameras[image.camera_id]
                model_id = reader.CAMERA_MODEL_NAMES[camera.model].model_id
                params = np.asarray(camera.params, dtype="<f8")
                connection.execute("UPDATE cameras SET model=?, width=?, height=?, params=?, prior_focal_length=1 "
                                   "WHERE camera_id=?", (model_id, camera.width, camera.height, params.tobytes(), camera_id))
                camera_lines.append(f"{camera_id} {camera.model} {camera.width} {camera.height} " +
                                    " ".join(format(value, ".17g") for value in camera.params) + "\n")
                pose = " ".join(format(value, ".17g") for value in (*image.qvec, *image.tvec))
                image_lines.append(f"{image_id} {pose} {camera_id} {image.name}\n\n")
        (known / "cameras.txt").write_text("".join(camera_lines), encoding="utf-8")
        (known / "images.txt").write_text("".join(image_lines), encoding="utf-8")
        (known / "points3D.txt").write_text("", encoding="utf-8")
        run("exhaustive_matcher", "--database_path", database, "--SiftMatching.use_gpu", "0" if args.no_gpu else "1")
        output = work / "sparse" / "0"
        output.mkdir(parents=True)
        run("point_triangulator", "--database_path", database, "--image_path", source / "input",
            "--input_path", known, "--output_path", output, "--refine_intrinsics", "0")

        # Check fixed world-to-camera transforms before publishing the new geometry.
        result_cameras, result_images = read_camera_model(output, reader)
        by_name = {image.name: image for image in result_images.values()}
        for image in selected:
            result = by_name.get(image.name)
            if result is None or not np.allclose(reader.qvec2rotmat(result.qvec), reader.qvec2rotmat(image.qvec), atol=1e-7, rtol=0) or \
                    not np.allclose(result.tvec, image.tvec, atol=1e-7, rtol=0):
                raise ValueError("Triangulation changed or dropped a calibrated pose: " + image.name)
            old_camera, new_camera = cameras[image.camera_id], result_cameras[result.camera_id]
            if old_camera.model != new_camera.model or (old_camera.width, old_camera.height) != (new_camera.width, new_camera.height) or \
                    not np.allclose(old_camera.params, new_camera.params, atol=1e-7, rtol=0):
                raise ValueError("Triangulation changed calibrated intrinsics: " + image.name)
        write_initial_ply(output)
        run("image_undistorter", "--image_path", source / "input", "--input_path", output,
            "--output_path", work / "undistorted", "--output_type", "COLMAP")
        sparse = work / "undistorted" / "sparse"
        if not (sparse / "0").is_dir():
            (sparse / "0").mkdir()
            for path in list(sparse.iterdir()):
                if path.is_file():
                    shutil.move(str(path), str(sparse / "0" / path.name))
        write_initial_ply(sparse / "0")
        if args.resize:
            for factor in (2, 4, 8):
                resized = work / "undistorted" / f"images_{factor}"
                resized.mkdir()
                for path in (work / "undistorted" / "images").iterdir():
                    destination = resized / path.name
                    shutil.copy2(path, destination)
                    subprocess.run([args.magick_executable or "magick", "mogrify", "-resize",
                                    f"{100 / factor:g}%", str(destination)], check=True)
        print_feature_statistics(database)
        # Publish only after reconstruction, undistortion and PLY export succeed.
        (work / "distorted").mkdir()
        shutil.move(str(database), str(work / "distorted" / "database.db"))
        shutil.move(str(work / "sparse"), str(work / "distorted" / "sparse"))
        for name, origin in (("distorted", work / "distorted"), ("sparse", sparse),
                             ("images", work / "undistorted" / "images")):
            shutil.move(str(origin), str(source / name))
        if args.resize:
            for factor in (2, 4, 8):
                name = f"images_{factor}"
                shutil.move(str(work / "undistorted" / name), str(source / name))
    if selection is not None:
        used_names = {image.name.casefold() for image in selected}
        for record in selection:
            record["used"] = record["name"].casefold() in used_names
        write_camera_selection(source, selection)
    print(f"Reused calibration for {len(selected)} views. First-frame images are in {source / 'images'}")
    print(f"Training initialization = {source / 'sparse' / '0' / 'points3d.ply'}")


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
parser.add_argument("--mode", choices=("calibration", "reuse"), default="calibration",
                    help="Estimate cameras, or triangulate a new first frame with fixed calibrated cameras")
parser.add_argument("--calibration_path", type=str,
                    help="Existing calibration root containing distorted/sparse/0, required in reuse mode")
parser.add_argument("--exclude-camera-indices", "--exclude-cameras", dest="exclude_camera_indices",
                    nargs="+", type=int, default=[], metavar="INDEX",
                    help="Exclude 1-based indices in the sorted source/input image list, e.g. 1 95")
parser.add_argument("--no_gpu", action='store_true')
parser.add_argument("--skip_matching", action='store_true')
parser.add_argument("--source_path", "-s", required=True, type=str)
parser.add_argument("--camera", default="SIMPLE_RADIAL", type=str)
parser.add_argument("--colmap_executable", default="", type=str)
parser.add_argument("--resize", action="store_true")
parser.add_argument("--magick_executable", default="", type=str)
args = parser.parse_args()
if args.mode == "reuse":
    if not args.calibration_path:
        parser.error("--mode reuse requires --calibration_path")
    if args.skip_matching:
        parser.error("--skip_matching cannot be used with --mode reuse")
    try:
        reuse_calibration(args)
    except (OSError, ValueError, sqlite3.Error, subprocess.CalledProcessError) as error:
        logging.error("Calibration reuse failed: %s", error)
        sys.exit(1)
    print("Done.")
    sys.exit(0)
if args.calibration_path:
    parser.error("--calibration_path is only used with --mode reuse")
colmap_command = '"{}"'.format(args.colmap_executable) if len(args.colmap_executable) > 0 else "colmap"
magick_command = '"{}"'.format(args.magick_executable) if len(args.magick_executable) > 0 else "magick"
use_gpu = 1 if not args.no_gpu else 0

image_list_option = ""
if args.exclude_camera_indices:
    if args.skip_matching:
        parser.error("Camera exclusion requires fresh feature extraction; omit --skip_matching")
    source = Path(args.source_path)
    if any((source / name).exists() for name in ("distorted", "sparse", "images", "images_2", "images_4", "images_8")):
        parser.error("Camera exclusion requires a fresh source/input workspace to avoid old camera observations")
    try:
        selection = select_input_cameras(source, args.exclude_camera_indices)
    except ValueError as error:
        parser.error(str(error))
    listing = source / "camera_selection_images.txt"
    listing.write_text("".join(record["name"] + "\n" for record in selection if not record["excluded"]), encoding="utf-8")
    write_camera_selection(source, selection)
    image_list_option = ' --image_list_path "' + str(listing) + '"'

if not args.skip_matching:
    os.makedirs(args.source_path + "/distorted/sparse", exist_ok=True)

    ## Feature extraction
    feat_extracton_cmd = colmap_command + " feature_extractor "\
        "--database_path " + args.source_path + "/distorted/database.db \
        --image_path " + args.source_path + "/input \
        --ImageReader.single_camera 0 \
        --ImageReader.camera_model " + args.camera + " \
        --SiftExtraction.use_gpu " + str(use_gpu) + image_list_option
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

point_directory = Path(args.source_path) / "sparse" / "0"
if (point_directory / "points3D.bin").exists() or (point_directory / "points3D.txt").exists():
    write_initial_ply(point_directory)

try:
    print_feature_statistics(os.path.join(args.source_path, "distorted", "database.db"))
except (sqlite3.Error, OSError, ValueError) as error:
    logging.warning("Could not read COLMAP feature statistics: %s", error)

print("Done.")
