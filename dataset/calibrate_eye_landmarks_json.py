"""Calibrate closed eyes in COCO JSON using the shared 235-point eye rules.

Example:
    python dataset/calibrate_eye_landmarks_json.py --input-json input.json \
        --output-json calibrated.json

Only eye x/y coordinates are updated. Visibility, IDs, Euler angles, boxes,
image/category metadata and all other annotation fields are preserved.
The corrected JSON is saved before optional visualization begins.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

if __package__:
    from .calibrate_eye_landmarks import (DEFAULT_EYE_CLOSE_THRESHOLD,
                                          DEFAULT_PROFILE_WIDTH_RATIO,
                                          EYE_LANDMARKS, correct_closed_eyes,
                                          draw_landmarks)
else:
    from calibrate_eye_landmarks import (DEFAULT_EYE_CLOSE_THRESHOLD,
                                         DEFAULT_PROFILE_WIDTH_RATIO,
                                         EYE_LANDMARKS, correct_closed_eyes,
                                         draw_landmarks)

DEFAULT_INPUT_JSON = Path(
    '/data/xiaoshuai/facial_lanmark/train_0418_0430/annotations/'
    'train_angles_annotations_0430.json')


def calibrate_annotation(annotation,
                         threshold=DEFAULT_EYE_CLOSE_THRESHOLD,
                         profile_width_ratio=DEFAULT_PROFILE_WIDTH_RATIO):
    """Update one COCO annotation; return eye states and a change flag."""
    keypoints = annotation['keypoints']
    if not isinstance(keypoints, list) or len(keypoints) != 235 * 3:
        raise ValueError(
            'Expected 705 COCO keypoint values (235 x/y/v triples).')
    points = np.asarray(keypoints).reshape(235, 3)
    corrected, states = correct_closed_eyes(points, threshold,
                                            profile_width_ratio)
    updated = keypoints.copy()
    changed = False
    for name, indices in EYE_LANDMARKS.items():
        if not states[name]['closed']:
            continue
        for index in indices['upper'] + indices['lower'] + indices['pupil']:
            for axis in (0, 1):
                offset = index * 3 + axis
                value = corrected[index, axis].item()
                if updated[offset] != value:
                    updated[offset] = value
                    changed = True
    if changed:
        annotation['keypoints'] = updated
    return states, changed


def calibrate_coco(data,
                   threshold=DEFAULT_EYE_CLOSE_THRESHOLD,
                   profile_width_ratio=DEFAULT_PROFILE_WIDTH_RATIO):
    """Calibrate all faces in place, retaining unsupported annotations."""
    if not isinstance(data, dict) or not isinstance(
            data.get('annotations'), list):
        raise ValueError('Expected a COCO object with an annotations list.')
    stats = dict(
        total=len(data['annotations']),
        processed=0,
        modified=0,
        skipped=0,
        closed=dict.fromkeys(EYE_LANDMARKS, 0),
        profile=dict.fromkeys(EYE_LANDMARKS, 0))
    visualizations = defaultdict(list)
    for number, annotation in enumerate(data['annotations']):
        try:
            if not isinstance(annotation, dict):
                raise ValueError('Annotation must be an object.')
            states, changed = calibrate_annotation(annotation, threshold,
                                                   profile_width_ratio)
        except (KeyError, TypeError, ValueError) as error:
            print(f'SKIP annotation index {number}: {error}; '
                  'original annotation retained.')
            stats['skipped'] += 1
            continue
        stats['processed'] += 1
        stats['modified'] += int(changed)
        for name, state in states.items():
            stats['closed'][name] += int(bool(state['closed']))
            stats['profile'][name] += int(state['reason'] == 'profile')
        if 'image_id' in annotation:
            visualizations[annotation['image_id']].append((annotation, states))
    return stats, visualizations


def visualize_coco(data, annotations_by_image, image_dir, output_dir):
    """Save one overlay per image, including all calibrated faces in it."""
    # Optional failures happen after the JSON has already been saved.
    try:
        import cv2
    except ImportError as error:
        print(f'Visualizations unavailable: {error}; JSON has been saved.')
        return dict(saved=0, failed=len(annotations_by_image))

    saved = failed = 0
    for image_info in data.get('images', []):
        image_id = image_info['id']
        faces = annotations_by_image.get(image_id, [])
        if not faces:
            continue
        try:
            relative = Path(image_info['file_name'])
            image_path = image_dir / relative
            if relative.is_absolute() or '..' in relative.parts:
                relative = Path(f'{image_id}_{relative.name}')
            image_output = output_dir / relative
            if image_output.resolve() == image_path.resolve():
                raise ValueError(
                    'Visualization output would overwrite input image.')
            image = cv2.imread(str(image_path))
            if image is None:
                raise ValueError(f'Cannot read image: {image_path}')
            for annotation, states in faces:
                points = np.asarray(annotation['keypoints']).reshape(235, 3)
                boxes = ([annotation['bbox']]
                         if 'bbox' in annotation else None)
                image = draw_landmarks(image, points, states, boxes)
            image_output.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(image_output), image):
                raise OSError(f'Cannot save visualization: {image_output}')
            saved += 1
        except (KeyError, OSError, ValueError, cv2.error) as error:
            failed += 1
            print(f'VISUALIZATION SKIP image {image_id}: {error}; '
                  'JSON has been saved.')
    return dict(saved=saved, failed=failed)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-json', type=Path, default=DEFAULT_INPUT_JSON)
    parser.add_argument(
        '--output-json',
        type=Path,
        help='Defaults to INPUT_STEM_eye_calibrated.json beside the input.')
    parser.add_argument(
        '--visualize',
        action='store_true',
        help='Also save overlays after saving the JSON.')
    parser.add_argument(
        '--image-dir',
        type=Path,
        help='Defaults to ../images relative to the input JSON.')
    parser.add_argument(
        '--visualization-dir',
        type=Path,
        help='Defaults to OUTPUT_STEM_visualizations/.')
    parser.add_argument(
        '--eye-close-threshold',
        type=float,
        default=DEFAULT_EYE_CLOSE_THRESHOLD)
    parser.add_argument(
        '--profile-width-ratio',
        type=float,
        default=DEFAULT_PROFILE_WIDTH_RATIO)
    args = parser.parse_args(argv)
    for name in ('eye_close_threshold', 'profile_width_ratio'):
        value = getattr(args, name)
        if not np.isfinite(value) or not 0 < value < 1:
            parser.error(
                f'--{name.replace("_", "-")} must be between 0 and 1.')
    return args


def main(argv=None):
    args = parse_args(argv)
    input_json = args.input_json
    output_json = args.output_json or input_json.with_name(
        input_json.stem + '_eye_calibrated.json')
    if output_json.resolve() == input_json.resolve():
        raise ValueError('Output JSON must differ from the input JSON.')
    with input_json.open(encoding='utf-8') as stream:
        data = json.load(stream)
    stats, annotations_by_image = calibrate_coco(data,
                                                 args.eye_close_threshold,
                                                 args.profile_width_ratio)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open('w', encoding='utf-8') as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(f'Annotations: total={stats["total"]}, '
          f'processed={stats["processed"]}, modified={stats["modified"]}, '
          f'skipped={stats["skipped"]}')
    print(f'Closed eyes: {stats["closed"]}; additional profile eyes: '
          f'{stats["profile"]}')
    print(f'JSON: {output_json}')
    if args.visualize:
        image_dir = args.image_dir or input_json.parent.parent / 'images'
        output_dir = args.visualization_dir or output_json.with_name(
            output_json.stem + '_visualizations')
        stats['visualizations'] = visualize_coco(data, annotations_by_image,
                                                 image_dir, output_dir)
        print(
            f'Visualizations: {stats["visualizations"]}; output: {output_dir}')
    return stats


if __name__ == '__main__':
    main()
