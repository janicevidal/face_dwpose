"""Remove the faces closest to a normalized 235-point mean face.

Example:
    python dataset/filter_coco_by_mean_face.py --input-json input.json \
        --mean-face mean_face_symmetric_centered.npy --image-dir images

Similarity is the mean Euclidean distance between corresponding labeled
landmarks, after normalization by annotation['square'] = [x, y, size, size].
This matches the crop normalization in face_detect/mean_landmarks.py. COCO
visibility 0 is ignored; 1 and 2 are both labeled. No rotation is removed.
Malformed annotations stop the run instead of silently changing the quota.

Remove floor(annotation_count * remove_ratio) faces, breaking distance ties
by input order. IDs, keypoints and other metadata are preserved. An image
remains in the filtered JSON if it has any retained face. Images containing
removed faces are copied once, including images that also have retained
faces. A companion removed JSON records the removed annotations.

Only NumPy and the Python standard library are required. Original images
and the input JSON are preserved; file_name must be relative to image-dir.
"""

import argparse
import filecmp
import json
import math
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np

DEFAULT_INPUT_JSON = Path(
    '/data/xiaoshuai/facial_lanmark/train_0418_0430/annotations/'
    'train_angles_annotations_0430_eye_calibrated.json')
DEFAULT_MEAN_FACE = Path(
    '/data/xiaoshuai/facial_lanmark/train_1226/mean_face_20_d/'
    'mean_face_symmetric_centered.npy')
NUM_KEYPOINTS = 235


def validate_mean_face(mean_face):
    """Validate the numeric NPY template, without enabling pickle loading."""
    points = np.asarray(mean_face, dtype=np.float64)
    if points.shape != (NUM_KEYPOINTS, 2) or not np.isfinite(points).all():
        raise ValueError('Mean face must contain 235 finite x/y coordinates.')
    if np.any(np.ptp(points, axis=0) <= 0):
        raise ValueError('Mean face must have positive width and height.')
    return points


def mean_face_distance(annotation, mean_face):
    """Return mean landmark distance in square-crop units (smaller=closer)."""
    points = np.asarray(annotation['keypoints'], dtype=np.float64)
    if points.shape != (NUM_KEYPOINTS * 3, ):
        raise ValueError('Expected 705 COCO keypoint values (235 x/y/v).')
    points = points.reshape(NUM_KEYPOINTS, 3)
    visibility = points[:, 2]
    if not np.isin(visibility, [0, 1, 2]).all():
        raise ValueError('COCO visibility must be 0, 1 or 2.')
    labeled = visibility > 0
    if labeled.sum() < 3:
        raise ValueError('At least three labeled keypoints are required.')
    xy = points[labeled, :2]
    if not np.isfinite(xy).all():
        raise ValueError('Labeled keypoint coordinates must be finite.')
    square = np.asarray(annotation['square'], dtype=np.float64)
    if (square.shape != (4, ) or not np.isfinite(square).all()
            or square[2] <= 0 or not np.isclose(square[2], square[3])):
        raise ValueError('square must be finite [x, y, size, size], size > 0.')
    normalized = (xy - square[:2]) / square[2]
    distance = np.linalg.norm(normalized - mean_face[labeled], axis=1).mean()
    if not np.isfinite(distance):
        raise ValueError('Computed distance is not finite.')
    return float(distance)


def filter_coco(data, mean_face, remove_ratio=0.2):
    """Return kept COCO, removed COCO and statistics, without changing data."""
    if not math.isfinite(remove_ratio) or not 0 <= remove_ratio <= 1:
        raise ValueError('remove_ratio must be between 0 and 1.')
    if (not isinstance(data, dict) or not isinstance(data.get('images'), list)
            or not isinstance(data.get('annotations'), list)):
        raise ValueError('Expected COCO images and annotations lists.')
    mean_face = validate_mean_face(mean_face)
    images = data['images']
    annotations = data['annotations']
    image_ids = {image['id'] for image in images}
    if len(image_ids) != len(images):
        raise ValueError('Image IDs must be unique.')
    distances = []
    for index, annotation in enumerate(annotations):
        try:
            if annotation['image_id'] not in image_ids:
                raise ValueError('image_id does not exist in images.')
            distances.append(mean_face_distance(annotation, mean_face))
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f'Invalid annotation at index {index}: '
                             f'{error}') from error

    ranking = sorted(range(len(annotations)), key=lambda i: (distances[i], i))
    remove_count = math.floor(len(annotations) * remove_ratio)
    removed_indices = set(ranking[:remove_count])
    kept_annotations = []
    removed_annotations = []
    for index, annotation in enumerate(annotations):
        target = (
            removed_annotations
            if index in removed_indices else kept_annotations)
        target.append(annotation)
    kept_ids = {ann['image_id'] for ann in kept_annotations}
    removed_ids = {ann['image_id'] for ann in removed_annotations}
    kept = dict(data)
    kept['images'] = [image for image in images if image['id'] in kept_ids]
    kept['annotations'] = kept_annotations
    removed = dict(data)
    removed['images'] = [
        image for image in images if image['id'] in removed_ids
    ]
    removed['annotations'] = removed_annotations
    max_removed = None
    min_kept = None
    if remove_count:
        max_removed = distances[ranking[remove_count - 1]]
    if remove_count < len(ranking):
        min_kept = distances[ranking[remove_count]]
    stats = dict(
        total_faces=len(annotations),
        kept_faces=len(kept_annotations),
        removed_faces=remove_count,
        total_images=len(images),
        kept_images=len(kept['images']),
        removed_images=len(removed['images']),
        shared_images=len(kept_ids & removed_ids),
        max_removed_distance=max_removed,
        min_kept_distance=min_kept)
    return kept, removed, stats


def copy_removed_images(images, image_dir, removed_dir):
    """Check paths, then copy images while preserving relative paths."""
    image_dir = Path(image_dir).resolve()
    removed_dir = Path(removed_dir).resolve()
    if (image_dir == removed_dir or image_dir in removed_dir.parents
            or removed_dir in image_dir.parents):
        raise ValueError('Removed image directory must be separate from '
                         'image-dir, outside its directory tree.')
    copies = {}
    for image in images:
        relative = Path(image['file_name'])
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError(f'file_name must be relative: {relative}')
        source = (image_dir / relative).resolve()
        destination = (removed_dir / relative).resolve()
        if removed_dir not in destination.parents:
            raise ValueError(f'Destination escapes removed-dir: {relative}')
        if source == destination:
            raise ValueError(f'Copy would overwrite original: {source}')
        if not source.is_file():
            raise FileNotFoundError(f'Removed image is missing: {source}')
        if destination.exists() and (
                not destination.is_file()
                or not filecmp.cmp(source, destination, shallow=False)):
            raise FileExistsError(f'Different file already at {destination}')
        copies[destination] = source
    if removed_dir.exists():
        for existing in removed_dir.rglob('*'):
            if existing.is_file() and existing.resolve() not in copies:
                raise FileExistsError(
                    f'Unrelated file in removed-dir: {existing}; '
                    'choose a new removed-image-dir.')
    removed_dir.mkdir(parents=True, exist_ok=True)
    for destination, source in copies.items():
        if destination.exists():
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    return len(copies)


def save_json(data, path):
    """Replace an output JSON only after the complete new file is written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
                mode='w', encoding='utf-8', dir=path.parent,
                delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(
                data, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n')
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-json', type=Path, default=DEFAULT_INPUT_JSON)
    parser.add_argument('--mean-face', type=Path, default=DEFAULT_MEAN_FACE)
    parser.add_argument(
        '--remove-ratio',
        type=float,
        default=0.2,
        help='Fraction of faces to remove, default: 0.2.')
    parser.add_argument(
        '--image-dir',
        type=Path,
        help='Defaults to ../images relative to input JSON.')
    parser.add_argument(
        '--output-json',
        type=Path,
        help='Defaults to INPUT_STEM_mean_face_filtered.json.')
    parser.add_argument(
        '--removed-json',
        type=Path,
        help='Defaults to OUTPUT_STEM_removed.json.')
    parser.add_argument(
        '--removed-image-dir',
        type=Path,
        help='Defaults to OUTPUT_STEM_removed_images/.')
    args = parser.parse_args(argv)
    if not math.isfinite(args.remove_ratio) or not 0 <= args.remove_ratio <= 1:
        parser.error('--remove-ratio must be between 0 and 1.')
    return args


def main(argv=None):
    args = parse_args(argv)
    output_json = args.output_json or args.input_json.with_name(
        args.input_json.stem + '_mean_face_filtered.json')
    removed_json = args.removed_json or output_json.with_name(
        output_json.stem + '_removed.json')
    image_dir = args.image_dir or args.input_json.parent.parent / 'images'
    removed_dir = args.removed_image_dir or output_json.with_name(
        output_json.stem + '_removed_images')
    paths = [args.input_json, args.mean_face, output_json, removed_json]
    if len({path.resolve() for path in paths}) != len(paths):
        raise ValueError('Input, mean face and output files must be distinct.')
    with args.input_json.open(encoding='utf-8') as stream:
        data = json.load(stream)
    mean_face = np.load(args.mean_face, allow_pickle=False)
    kept, removed, stats = filter_coco(data, mean_face, args.remove_ratio)
    stats['copied_images'] = copy_removed_images(removed['images'], image_dir,
                                                 removed_dir)
    save_json(removed, removed_json)
    save_json(kept, output_json)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f'Filtered JSON: {output_json}')
    print(f'Removed JSON: {removed_json}')
    print(f'Removed images: {removed_dir}')
    return stats


if __name__ == '__main__':
    main()
