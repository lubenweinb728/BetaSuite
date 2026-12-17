import logging
import math
import shutil
import signal
import sys

import betaconfig
import betaconst

class LogFormatter(logging.Formatter):
    def format(self, record):
        line = super().format(record)
        # Keep multiline errors and terminal controls inside one log record.
        return line.translate({
            13: r'\r', 10: r'\n', 9: r'\t', 8: r'\b', 27: r'\x1b',
        })


def setup_logging():
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(LogFormatter('%(asctime)s %(levelname)s %(message)s',
                                      datefmt='%Y-%m-%d %H:%M:%S'))
    logging.basicConfig(level=logging.DEBUG if betaconfig.debug_mode & 1 else logging.INFO,
                        handlers=[handler])


class StopProcessing(KeyboardInterrupt):
    pass


def run_interruptible(main):
    stopping = False

    def stop(signum, _frame):
        nonlocal stopping
        if not stopping:
            stopping = True
            raise StopProcessing(signal.Signals(signum).name)

    signals = (signal.SIGTERM, signal.SIGINT)
    previous = {signum: signal.signal(signum, stop) for signum in signals}
    try:
        main()
    except StopProcessing as err:
        logging.info('Stopped on %s. Exiting.', err)
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def get_parts_to_blur(class_ids):
    supported = {betaconst.classes[index][0] for index in class_ids}
    parts_to_blur = {}
    for item in betaconfig.items_to_censor:
        if item not in supported:
            continue
        parts_to_blur[item] = {
                'min_prob':           ( betaconfig.item_overrides.get( item, {} ) ).get( 'min_prob',           betaconfig.default_min_prob    ),
                'width_area_safety':  ( betaconfig.item_overrides.get( item, {} ) ).get( 'width_area_safety',  betaconfig.default_area_safety ),
                'height_area_safety': ( betaconfig.item_overrides.get( item, {} ) ).get( 'height_area_safety', betaconfig.default_area_safety ),
                'time_safety':        ( betaconfig.item_overrides.get( item, {} ) ).get( 'time_safety',        betaconfig.default_time_safety ),
                'censor_style':       ( betaconfig.item_overrides.get( item, {} ) ).get( 'censor_style',       betaconfig.default_censor_style ),
                'shape_style':       ( betaconfig.item_overrides.get( item, {} ) ).get( 'shape_style',       betaconfig.default_shape_style ),
        }

    if betaconfig.debug_mode&1:
        for index in class_ids:
            item = betaconst.classes[index]
            parts_to_blur[item[0]] = {
                    'min_prob': betaconfig.global_min_prob,
                    'width_area_safety': 0,
                    'height_area_safety': 0,
                    'time_safety': 0.4,
                    'censor_style': [ 'debug', item[1] ],
                    'shape_style': betaconfig.default_shape_style
            }

    return parts_to_blur

def archive_processed_input(source, output, input_dir, archive_dir):
    if betaconfig.input_auto_move != 1:
        return

    try:
        if not output.is_file() or output.stat().st_size == 0:
            logging.warning('Skipping archive for %s: output is missing or empty', source)
            return

        target = archive_dir / source.relative_to(input_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        destination = target
        index = 1
        while True:
            try:
                # Reserve the name so concurrent runs cannot overwrite an archive.
                destination.touch(exist_ok=False)
                break
            except FileExistsError:
                destination = target.with_name(f'{target.stem}-{index}{target.suffix}')
                index += 1
        try:
            shutil.move(source, destination)
        except OSError:
            destination.unlink(missing_ok=True)
            raise
    except OSError as err:
        logging.warning('Could not archive %s: %s', source, err)


def validate_config(parts_to_blur):
    if not 0 <= betaconfig.global_min_prob <= 1:
        raise ValueError('global_min_prob must be between 0 and 1')
    if betaconfig.preferred_model_version not in betaconst.NEVERMORE_VERSIONS:
        raise ValueError('preferred_model_version must be v2 or v11')
    if betaconfig.gpu_enabled not in (0, 1):
        raise ValueError('gpu_enabled must be 0 or 1')
    if betaconfig.input_auto_move not in (0, 1):
        raise ValueError('input_auto_move must be 0 or 1')
    if not math.isfinite(betaconfig.video_censor_fps) or betaconfig.video_censor_fps <= 0:
        raise ValueError('video_censor_fps must be positive')
    labels = {item[0] for item in betaconst.classes}
    for setting in ('items_to_censor', 'item_overrides'):
        unknown = set(getattr(betaconfig, setting)) - labels
        if unknown:
            raise ValueError(f"Unknown detection categories in {setting}: {sorted(unknown)}")
    if betaconfig.censor_scale_strategy not in ('none', 'feature', 'image'):
        raise ValueError('Invalid censor_scale_strategy')
    if not 0 < betaconfig.censor_overlap_rate <= 1:
        raise ValueError('censor_overlap_rate must be in (0, 1]')
    if betaconfig.default_censor_style[0] not in ('bar', 'pixel', 'blur'):
        raise ValueError('Invalid default censor style')
    for setting in ('eyes_bar', 'enable_area_bar'):
        config = getattr(betaconfig, setting)
        if config[0] not in ('on', 'off'):
            raise ValueError(f'{setting} must be on or off')
    styles = [betaconfig.default_censor_style]
    for part in parts_to_blur.values():
        styles.append(part['censor_style'])
        if part['shape_style'] not in ('rectangle', 'circle'):
            raise ValueError('Invalid shape_style')
        if not 0 <= part['min_prob'] <= 1:
            raise ValueError('min_prob must be between 0 and 1')
        for key in ('width_area_safety', 'height_area_safety', 'time_safety'):
            if not math.isfinite(part[key]) or part[key] < 0:
                raise ValueError(f'{key} must be nonnegative and finite')
    for style, value in styles:
        if style not in ('bar', 'pixel', 'blur', 'debug'):
            raise ValueError(f'Unknown censor style: {style}')
        if style in ('pixel', 'blur') and (not math.isfinite(value) or value <= 0):
            raise ValueError(f'{style} strength must be positive and finite')
        if style in ('bar', 'debug') and (len(value) != 3 or any(not 0 <= c <= 255 for c in value)):
            raise ValueError('Expected three color channels between 0 and 255')
        if betaconfig.censor_overlap_strategy.get(style) not in ('none', 'single-pass'):
            raise ValueError(f'Invalid overlap strategy for {style}')
