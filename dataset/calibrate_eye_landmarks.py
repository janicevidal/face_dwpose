"""Calibrate closed-eye landmarks and always save corrected NPY annotations.

Normal and profile closure rules are shared with visualize_npy.py.
Visualization is optional and cannot prevent a valid annotation being saved.

Examples:
    python dataset/calibrate_eye_landmarks.py --npy-dir /path/to/annotations
    python dataset/calibrate_eye_landmarks.py --npy-dir /path/to/annotations \
        --visualize --image-dir /path/to/images --output-path /path/to/output

The output root contains npy/ and, with --visualize, visualizations/.
"""

import argparse
from pathlib import Path

import numpy as np

DEFAULT_INPUT_PATH = Path(
    '/data/xiaoshuai/facial_lanmark/train_0418_0430/images')
DEFAULT_NPY_PATH = DEFAULT_INPUT_PATH.parent / 'box_correct_square_20_d'
DEFAULT_EYE_CLOSE_THRESHOLD = 0.08
DEFAULT_PROFILE_WIDTH_RATIO = 0.6
IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png'}

# Zero-based indices from landmarks235_2x[-pupil]-标号.png. Eye names refer
# to image sides, rather than anatomical left/right.
EYE_LANDMARKS = {
    'image_left':
    dict(
        corners=(77, 89),
        upper=tuple(range(78, 89)),
        lower=tuple(range(100, 89, -1)),
        pupil=(201, *range(203, 219))),
    'image_right':
    dict(
        corners=(101, 113),
        upper=tuple(range(102, 113)),
        lower=tuple(range(124, 113, -1)),
        pupil=(202, *range(219, 235))),
}


def correct_closed_eyes(landmarks,
                        threshold=DEFAULT_EYE_CLOSE_THRESHOLD,
                        profile_width_ratio=DEFAULT_PROFILE_WIDTH_RATIO):
    """Return corrected coordinates and per-eye ``ratio``/``closed`` values.

    Each closed eye retains its corners and curved eyelid. Opposing eyelid
    points receive their common midpoint; its pupil center and all 16 circle
    points receive the middle eyelid point (83/95 or 107/119). Other points
    and any extra coordinate columns remain unchanged. Invalid eye geometry
    is reported as unknown and left unchanged.

    For an eye narrower than ``profile_width_ratio`` times the other eye,
    the additional profile rule requires both:
      - mean paired distance / wider-eye width <= threshold;
      - mean perpendicular gap / max(own width, wider width / 2) <= threshold.

    The normal gap ignores tangential annotation offsets; the reference
    width limits inflation from foreshortening. Requiring both gaps to be
    small avoids treating every narrow eye as closed. ``reason`` identifies
    whether the standard or profile rule detected closure.
    """
    if not np.isfinite(threshold) or not 0 < threshold < 1:
        raise ValueError('Eye closure threshold must be between 0 and 1.')
    if (not np.isfinite(profile_width_ratio)
            or not 0 < profile_width_ratio < 1):
        raise ValueError('Profile width ratio must be between 0 and 1.')
    points = np.asarray(landmarks)
    if (points.ndim != 2 or points.shape[0] != 235 or points.shape[1] < 2):
        raise ValueError('Expected landmarks with shape (235, 2) or (235, C).')
    if not np.issubdtype(points.dtype, np.number) or np.iscomplexobj(points):
        raise ValueError('Landmark coordinates must be real numbers.')

    # Integer annotations need floating-point storage to retain midpoints.
    dtype = points.dtype if np.issubdtype(points.dtype, np.floating) else float
    corrected = points.astype(dtype, copy=True)
    xy = points[:, :2].astype(np.float64)
    widths = {}
    for name, indices in EYE_LANDMARKS.items():
        contour = list(indices['corners'] + indices['upper'] +
                       indices['lower'])
        if np.isfinite(xy[contour]).all():
            widths[name] = np.linalg.norm(xy[indices['corners'][1]] -
                                          xy[indices['corners'][0]])
    wider_width = max(widths.values(), default=0.)
    states = {}
    for name, indices in EYE_LANDMARKS.items():
        upper = np.asarray(indices['upper'])
        lower = np.asarray(indices['lower'])
        state = dict(
            ratio=None,
            closed=None,
            width_ratio=None,
            profile_ratio=None,
            reason='invalid')
        states[name] = state
        width = widths.get(name, 0.)
        if width <= np.finfo(np.float64).eps:
            continue
        delta = xy[upper] - xy[lower]
        mean_gap = np.linalg.norm(delta, axis=1).mean()
        ratio = mean_gap / width
        width_ratio = width / wider_width
        profile_ratio = None
        profile_closed = False
        if width_ratio < profile_width_ratio:
            axis = (xy[indices['corners'][1]] -
                    xy[indices['corners'][0]]) / width
            normal = np.array([-axis[1], axis[0]])
            normal_gap = np.abs(delta @ normal).mean()
            reference_width = max(width, wider_width * 0.5)
            profile_ratio = float(normal_gap / reference_width)
            profile_closed = (
                mean_gap / wider_width <= threshold
                and profile_ratio <= threshold)
        reason = ('standard' if ratio <= threshold else
                  'profile' if profile_closed else 'open')
        state.update(
            ratio=float(ratio),
            closed=reason != 'open',
            width_ratio=float(width_ratio),
            profile_ratio=profile_ratio,
            reason=reason)
        if not state['closed']:
            continue

        midpoints = (xy[upper] + xy[lower]) * 0.5
        corrected[upper, :2] = midpoints
        corrected[lower, :2] = midpoints
        # Reuse the saved coordinate for exact equality even with float32.
        center = corrected[upper[len(upper) // 2], :2].copy()
        corrected[list(indices['pupil']), :2] = center
    return corrected, states


def draw_landmarks(image, landmarks, states, bboxes=None):
    """Draw corrected points, highlighting closed eyelids and pupil centers."""
    import cv2

    overlay = image.copy()
    if bboxes is not None:
        boxes = np.asarray(bboxes).reshape(-1, 4)
        for box in boxes:
            if np.isfinite(box).all():
                x1, y1, w, h = np.rint(box).astype(int)
                cv2.rectangle(overlay, (x1, y1), (x1 + w, y1 + h), (0, 0, 255),
                              2)

    for point in landmarks[:, :2]:
        if np.isfinite(point).all():
            cv2.circle(overlay, tuple(np.rint(point).astype(int)), 2,
                       (0, 255, 0), -1)

    for row, (name, indices) in enumerate(EYE_LANDMARKS.items()):
        state = states[name]
        if state['closed']:
            contour = (indices['corners'][0], *indices['upper'],
                       indices['corners'][1])
            line = np.rint(landmarks[list(contour), :2]).astype(np.int32)
            cv2.polylines(overlay, [line], False, (0, 255, 255), 1)
            center = tuple(
                np.rint(landmarks[indices['pupil'][0], :2]).astype(int))
            cv2.circle(overlay, center, 3, (0, 128, 255), -1)
        status = ('unknown' if state['closed'] is None else
                  'closed' if state['closed'] else 'open')
        ratio = state['ratio']
        label = f'{name}: {status}'
        if ratio is not None:
            label += f' ({ratio:.4f})'
        if state.get('reason') == 'profile':
            label += f" profile={state['profile_ratio']:.4f}"
        cv2.putText(overlay, label, (8, 20 + row * 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(overlay, label, (8, 20 + row * 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                    cv2.LINE_AA)
    return overlay


def process_npy(npy_path,
                npy_output,
                threshold=DEFAULT_EYE_CLOSE_THRESHOLD,
                profile_width_ratio=DEFAULT_PROFILE_WIDTH_RATIO):
    """Calibrate and save one annotation, independently of visualization."""
    info = np.load(str(npy_path), allow_pickle=True).tolist()
    if not isinstance(info, dict):
        raise ValueError(f'Expected an annotation dictionary: {npy_path}')
    original = info['landmarks208']  # Historical key; contains 235 points.
    corrected, states = correct_closed_eyes(original, threshold,
                                            profile_width_ratio)
    info['landmarks208'] = (
        corrected.tolist() if isinstance(original, list) else corrected)
    np.save(str(npy_output), info)
    return info, states


def save_visualization(image_path, image_output, info, states):
    """Render an annotation; OpenCV is only needed for this optional step."""
    import cv2

    image_output = Path(image_output)
    try:
        image_output.parent.mkdir(parents=True, exist_ok=True)
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f'Cannot read image: {image_path}')
        overlay = draw_landmarks(image, np.asarray(info['landmarks208']),
                                 states, info.get('DFSD_facebbox'))
        if not cv2.imwrite(str(image_output), overlay):
            raise OSError(f'Cannot save visualization: {image_output}')
    except cv2.error as error:
        raise ValueError(
            f'Visualization failed: {image_path}: {error}') from error


def parse_args(argv=None, default_visualize=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--input-path',
        type=Path,
        help='Single NPY/image or directory of NPY files/images.')
    parser.add_argument(
        '--npy-dir',
        type=Path,
        help='Input annotation directory. Can be used without --input-path.')
    parser.add_argument(
        '--image-dir',
        type=Path,
        help='Images for visualization; defaults to sibling images/ if '
        'present, otherwise the annotation directory.')
    parser.add_argument(
        '--output-path',
        type=Path,
        help='Output root; defaults to sibling eye_closed_corrected.')
    visualization = parser.add_mutually_exclusive_group()
    visualization.add_argument(
        '--visualize',
        dest='visualize',
        action='store_true',
        help='Also save overlays; corrected NPY files are always saved first.')
    visualization.add_argument(
        '--no-visualize',
        dest='visualize',
        action='store_false',
        help='Save only corrected NPY files.')
    parser.set_defaults(visualize=default_visualize)
    parser.add_argument(
        '--eye-close-threshold',
        type=float,
        default=DEFAULT_EYE_CLOSE_THRESHOLD,
        help='Mean paired eyelid distance / eye width (default: %(default)s).')
    parser.add_argument(
        '--profile-width-ratio',
        type=float,
        default=DEFAULT_PROFILE_WIDTH_RATIO,
        help='Own/wider eye width ratio enabling the profile rule '
        '(default: %(default)s).')
    args = parser.parse_args(argv)
    for name in ('eye_close_threshold', 'profile_width_ratio'):
        value = getattr(args, name)
        if not np.isfinite(value) or not 0 < value < 1:
            parser.error(
                f'--{name.replace("_", "-")} must be between 0 and 1.')
    return args


def collect_inputs(args, default_input_path=DEFAULT_NPY_PATH):
    """Resolve annotations, plus image names only when they are needed."""
    source = args.input_path or args.npy_dir or default_input_path
    source = Path(source)
    images = {}
    if source.is_file() and source.suffix.lower() == '.npy':
        npy_paths = [source]
        npy_dir = source.parent
    elif source.is_dir() and any(source.glob('*.npy')):
        npy_dir = source
        npy_paths = sorted(source.glob('*.npy'))
    else:
        # Compatibility with the original image-based visualization command.
        if source.is_file() and source.suffix.lower() in IMAGE_SUFFIXES:
            image_paths = [source]
            image_dir = source.parent
        elif source.is_dir():
            image_dir = source
            image_paths = sorted(
                p for p in source.iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
        else:
            raise FileNotFoundError(
                f'Input NPY/image directory not found: {source}')
        if not image_paths:
            raise FileNotFoundError(
                f'No input NPY files/images found: {source}')
        sibling = image_dir.parent / 'box_correct_square_20_d'
        npy_dir = args.npy_dir or (sibling if sibling.is_dir() else image_dir)
        npy_paths = [npy_dir / (p.stem + '.npy') for p in image_paths]
        images = {p.stem: p for p in image_paths}

    if args.image_dir is not None:
        image_dir = args.image_dir
        images = {}
    elif images:
        image_dir = next(iter(images.values())).parent
    else:
        sibling = npy_dir.parent / 'images'
        image_dir = sibling if sibling.is_dir() else npy_dir
    if args.visualize and not images and image_dir.is_dir():
        images = {
            p.stem: p
            for p in sorted(image_dir.iterdir())
            if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        }
    return npy_paths, npy_dir, image_dir, images


def main(argv=None,
         default_visualize=False,
         default_input_path=DEFAULT_NPY_PATH):
    args = parse_args(argv, default_visualize)
    npy_paths, npy_dir, image_dir, images = collect_inputs(
        args, default_input_path)
    output_path = args.output_path or npy_dir.parent / 'eye_closed_corrected'
    npy_output = output_path / 'npy'
    image_output = output_path / 'visualizations'
    if npy_output.resolve() == npy_dir.resolve():
        raise ValueError(
            'Output NPY directory must differ from input directory.')
    if args.visualize and image_output.resolve() == image_dir.resolve():
        raise ValueError(
            'Output image directory must differ from input directory.')
    npy_output.mkdir(parents=True, exist_ok=True)

    saved = skipped = visualized = visualization_failed = 0
    closed_counts = dict.fromkeys(EYE_LANDMARKS, 0)
    profile_counts = dict.fromkeys(EYE_LANDMARKS, 0)
    for number, npy_path in enumerate(npy_paths, 1):
        try:
            info, states = process_npy(npy_path, npy_output / npy_path.name,
                                       args.eye_close_threshold,
                                       args.profile_width_ratio)
        except (OSError, ValueError, KeyError) as error:
            print(f'[{number}/{len(npy_paths)}] SKIP {npy_path.name}: {error}')
            skipped += 1
            continue
        saved += 1
        closed = [name for name, state in states.items() if state['closed']]
        for name in closed:
            closed_counts[name] += 1
            if states[name]['reason'] == 'profile':
                profile_counts[name] += 1
        print(f'[{number}/{len(npy_paths)}] {npy_path.name}: '
              f'closed={",".join(closed) or "none"}')
        if args.visualize:
            try:
                image_path = images.get(npy_path.stem)
                if image_path is None:
                    raise FileNotFoundError(
                        f'No matching image: {npy_path.stem}')
                save_visualization(image_path, image_output / image_path.name,
                                   info, states)
                visualized += 1
            except (ImportError, OSError, ValueError) as error:
                visualization_failed += 1
                print(f'VISUALIZATION SKIP {npy_path.name}: {error}; '
                      'corrected NPY has been saved.')

    print(f'Saved {saved} NPY files; skipped {skipped}. '
          f'Closed eye counts: {closed_counts}')
    print(f'Additional profile eye corrections: {profile_counts}')
    print(f'NPY: {npy_output}')
    if args.visualize:
        print(
            f'Visualizations: saved {visualized}; '
            f'failed {visualization_failed}. '
            f'Output: {image_output}')
    else:
        print('Visualizations: disabled')
    return dict(
        saved=saved,
        skipped=skipped,
        visualized=visualized,
        visualization_failed=visualization_failed)


if __name__ == '__main__':
    main()
