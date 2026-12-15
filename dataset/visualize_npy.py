"""Compatibility entry point for NPY calibration with visualization enabled.

Use calibrate_eye_landmarks.py to save only NPY files by default. Both entry
points share the same normal/profile eye closure rules and calibration code.
"""

if __package__:
    from . import calibrate_eye_landmarks as calibration
else:
    import calibrate_eye_landmarks as calibration

# Preserve the helpers used by existing annotation tools.
DEFAULT_INPUT_PATH = calibration.DEFAULT_INPUT_PATH
DEFAULT_EYE_CLOSE_THRESHOLD = calibration.DEFAULT_EYE_CLOSE_THRESHOLD
DEFAULT_PROFILE_WIDTH_RATIO = calibration.DEFAULT_PROFILE_WIDTH_RATIO
EYE_LANDMARKS = calibration.EYE_LANDMARKS
IMAGE_SUFFIXES = calibration.IMAGE_SUFFIXES
correct_closed_eyes = calibration.correct_closed_eyes
draw_landmarks = calibration.draw_landmarks


def process_image(image_path,
                  npy_path,
                  npy_output,
                  image_output,
                  threshold,
                  profile_width_ratio=DEFAULT_PROFILE_WIDTH_RATIO):
    """Save the calibrated NPY before attempting the overlay."""
    info, states = calibration.process_npy(npy_path, npy_output, threshold,
                                           profile_width_ratio)
    calibration.save_visualization(image_path, image_output, info, states)
    return states


def parse_args(argv=None):
    return calibration.parse_args(argv, default_visualize=True)


def main(argv=None):
    return calibration.main(
        argv, default_visualize=True, default_input_path=DEFAULT_INPUT_PATH)


if __name__ == '__main__':
    main()
