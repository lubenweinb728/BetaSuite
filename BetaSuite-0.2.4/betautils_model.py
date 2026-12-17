import cv2
import math
import numpy as np
import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import betaconfig
import betaconst
import betautils_hash as bu_hash

MODEL_DIR = betaconst.PROJECT_PATH / 'model'
PFLD_MODEL_PATH = MODEL_DIR / 'PFLD_112_1_opt_sim.onnx'
# Official Nevermore exports by Kinky Raven (AGPL-3.0).
# https://huggingface.co/kinkyrvn/nevermore
DETECTOR_TIERS = {'huge': 1024, 'big': 640, 'medium': 640, 'small': 512}
BACKEND_NAMES = {
    'igpu-fp16': 'OpenVINO iGPU FP16',
    'igpu-fp32': 'OpenVINO iGPU FP32',
    'openvino': 'OpenVINO CPU',
    'onnx': 'ONNX Runtime CPU',
}
CPU_BACKENDS = ('openvino', 'onnx')
_fallback_backend = None
_eyes_fallback_backend = None


@dataclass(frozen=True)
class DetectorModel:
    path: Path
    size: int
    class_ids: tuple

    @property
    def fp16(self):
        return self.path.stem.endswith('_fp16')

    @property
    def shapes(self):
        size = self.size
        candidates = sum((size // stride) ** 2 for stride in (8, 16, 32))
        return (1, 3, size, size), (1, 4 + len(self.class_ids), candidates)


@lru_cache(maxsize=1)
def get_detector():
    preferred = betaconfig.preferred_model_version
    versions = betaconst.NEVERMORE_VERSIONS
    if preferred not in versions:
        raise ValueError('preferred_model_version must be v2 or v11')
    other = next(version for version in versions if version != preferred)
    suffixes = ('_fp16', '') if betaconfig.gpu_enabled else ('', '_fp16')

    for version in (preferred, other):
        for tier, size in DETECTOR_TIERS.items():
            stem = f'det_{version}_{tier}'
            for suffix in suffixes:
                filename = f'{stem}_{size}{suffix}.onnx'
                for path in (MODEL_DIR / filename, MODEL_DIR / stem / filename):
                    if path.is_file():
                        # small/medium use the same order with nipple_exposed omitted.
                        ids = tuple(
                            index for index, (label, _) in enumerate(betaconst.classes)
                            if label != 'nipple_exposed' or tier in ('big', 'huge')
                        )
                        logging.info('Selected Nevermore %s', path)
                        return DetectorModel(path, size, ids)

    raise FileNotFoundError(
        f'No square Nevermore v2 or v11 ONNX weights found in {MODEL_DIR}. '
        'Place a file such as det_v2_medium_640.onnx there to start.'
    )


@lru_cache(maxsize=1)
def get_core():
    import openvino as ov

    core = ov.Core()
    core.set_property({'CACHE_DIR': str(betaconst.PROJECT_PATH / 'model' / 'openvino_cache')})
    return core


def integrated_gpu_device():
    core = get_core()
    for device in core.available_devices:
        if (device.split('.')[0] == 'GPU'
                and core.get_property(device, 'DEVICE_TYPE').name == 'INTEGRATED'):
            return device
    raise RuntimeError('No integrated GPU is available to OpenVINO')


def compile_model(path, input_shape, output_shape, *, device='CPU', precision=None):
    core = get_core()
    graph = core.read_model(path)
    if len(graph.inputs) != 1 or len(graph.outputs) != 1:
        raise ValueError(f'Expected one input and one output in {path.name}')
    if graph.input().partial_shape.is_dynamic or tuple(graph.input().shape) != input_shape:
        graph.reshape(input_shape)
    if tuple(graph.output().shape) != output_shape:
        raise ValueError(f'Unexpected output shape in {path.name}: {graph.output().shape}')
    properties = {'PERFORMANCE_HINT': 'LATENCY'}
    if precision is not None:
        properties['INFERENCE_PRECISION_HINT'] = precision
    session = core.compile_model(graph, device, properties)
    execution_devices = session.get_property('EXECUTION_DEVICES')
    logging.info('%s compiled on %s (%s)', path.name, execution_devices, precision or 'default precision')
    return session


class DetectorBackendError(RuntimeError):
    pass


class EyeModelError(RuntimeError):
    pass


def detector_backends():
    if not betaconfig.gpu_enabled:
        return CPU_BACKENDS
    gpu_backend = 'igpu-fp16' if get_detector().fp16 else 'igpu-fp32'
    return (gpu_backend, *CPU_BACKENDS)


def detector_backend():
    return _fallback_backend or detector_backends()[0]


def eyes_backends():
    return ('igpu-fp32', *CPU_BACKENDS) if betaconfig.gpu_enabled else CPU_BACKENDS


def eyes_backend():
    return _eyes_fallback_backend or eyes_backends()[0]


def load_onnx_session(path):
    try:
        import onnxruntime
    except (ImportError, OSError) as err:
        raise RuntimeError('CPU fallback requires the onnxruntime package') from err
    session = onnxruntime.InferenceSession(str(path), providers=['CPUExecutionProvider'])
    logging.info('%s loaded with ONNX Runtime CPU', path.name)
    return session


@lru_cache(maxsize=2)
def compile_onnx_model(path, input_shape, output_shape):
    session = load_onnx_session(path)
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError(f'Expected one input and one output in {path.name}')
    for port, expected in ((inputs[0], input_shape), (outputs[0], output_shape)):
        if (port.type != 'tensor(float)' or len(port.shape) != len(expected) or
                any(isinstance(dim, int) and dim != size for dim, size in zip(port.shape, expected))):
            raise ValueError(f'Unexpected tensor {port.name} in {path.name}: {port.type} {port.shape}')
    input_name = inputs[0].name
    output_name = outputs[0].name

    def infer(tensor):
        return session.run([output_name], {input_name: tensor})

    return infer


def compile_gpu_model(path, input_shape, output_shape, backend):
    device = integrated_gpu_device()
    capability, precision = ('FP16', 'f16') if backend == 'igpu-fp16' else ('FP32', 'f32')
    if capability not in get_core().get_property(device, 'OPTIMIZATION_CAPABILITIES'):
        raise RuntimeError(f'Integrated GPU does not support {capability} inference')
    return compile_model(path, input_shape, output_shape, device=device, precision=precision)


@lru_cache(maxsize=1)
def get_openvino_session(detector, backend):
    if backend == 'openvino':
        return compile_model(detector.path, *detector.shapes)
    return compile_gpu_model(detector.path, *detector.shapes, backend)


def get_session():
    detector = get_detector()
    backend = detector_backend()
    try:
        if backend == 'onnx':
            return compile_onnx_model(detector.path, *detector.shapes)
        return get_openvino_session(detector, backend)
    except Exception as err:
        raise DetectorBackendError(f'Could not initialize {BACKEND_NAMES[backend]} detector: {err}') from err


def run_with_detector(process, sample_rate=None):
    global _fallback_backend
    detector = get_detector()
    backends = detector_backends()
    for index in range(backends.index(detector_backend()), len(backends)):
        backend = backends[index]
        key = bu_hash.detection_hash(detector.path, sample_rate, backend=backend)
        try:
            return run_with_eyes(process, key)
        except DetectorBackendError as err:
            if backend == 'onnx':
                raise
            _fallback_backend = backends[index + 1]
            get_openvino_session.cache_clear()
            logging.warning('%s failed: %s. Retrying %s with %s.',
                            BACKEND_NAMES[backend], err, detector.path.name,
                            BACKEND_NAMES[_fallback_backend])


def run_with_eyes(process, detector_key):
    global _eyes_fallback_backend
    if not eyes_enabled():
        return process(detector_key, None)

    backends = eyes_backends()
    for index in range(backends.index(eyes_backend()), len(backends)):
        backend = backends[index]
        try:
            return process(detector_key, eyes_model_key())
        except EyeModelError as err:
            if backend == 'onnx':
                raise
            _eyes_fallback_backend = backends[index + 1]
            get_openvino_eyes_session.cache_clear()
            logging.warning('PFLD on %s failed: %s. Retrying with %s.',
                            BACKEND_NAMES[backend], err, BACKEND_NAMES[_eyes_fallback_backend])


@lru_cache(maxsize=1)
def get_openvino_eyes_session(backend='openvino'):
    shapes = (1, 3, 112, 112), (1, 196)
    if backend == 'igpu-fp32':
        return compile_gpu_model(PFLD_MODEL_PATH, *shapes, backend)
    return compile_model(PFLD_MODEL_PATH, *shapes)


def get_eyes_session():
    backend = eyes_backend()
    if backend == 'onnx':
        return compile_onnx_model(PFLD_MODEL_PATH, (1, 3, 112, 112), (1, 196))
    return get_openvino_eyes_session(backend)


def eyes_enabled():
    return betaconfig.eyes_bar[0] == 'on' or bool(betaconfig.debug_mode & 1)


def eyes_model_key():
    if not eyes_enabled():
        return None
    try:
        return bu_hash.dictionary_hash({'model': bu_hash.model_hash(PFLD_MODEL_PATH),
                                        'backend': eyes_backend(), 'eyes_version': 2}, 20)
    except OSError as err:
        logging.warning('Eye model unavailable: %s', err)
        return 'unavailable'


def prep_img_for_nn(raw_img, target_size):
    img_h, img_w, _ = raw_img.shape

    scale = min(target_size / img_h, target_size / img_w)
    adj_img = cv2.resize(raw_img, (max(1, round(img_w * scale)),
                                  max(1, round(img_h * scale))), interpolation=cv2.INTER_LINEAR)

    new_h, new_w = adj_img.shape[:2]
    top = (target_size - new_h) // 2
    left = (target_size - new_w) // 2
    bottom = target_size - new_h - top
    right = target_size - new_w - left
    adj_img = cv2.copyMakeBorder(adj_img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114,114,114))
    
    tensor = np.empty((3, target_size, target_size), dtype=np.float32)
    np.divide(adj_img.transpose(2, 0, 1)[::-1], 255, out=tensor, dtype=np.float32)
    return tensor, (scale, top, left)


# 面部图片前处理 - 保持不变
def resize_face_img( face_img ):
    target_size = 112
    h, w = face_img.shape[:2]
    
    scale = min(target_size / w, target_size / h)
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(face_img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    
    pad_x = (target_size - new_w) // 2
    pad_y = (target_size - new_h) // 2
    tensor = np.full((1, 3, target_size, target_size), np.float32(128) / np.float32(255),
                     dtype=np.float32)
    roi = tensor[0, :, pad_y:pad_y + new_h, pad_x:pad_x + new_w]
    np.divide(resized.transpose(2, 0, 1), 255, out=roi, dtype=np.float32)
    return tensor, scale, pad_x, pad_y


def get_model_output(tensor, session, detector, scale_params, t, *, min_prob=None):
    output = session(tensor[None])[0]
    if output.shape != detector.shapes[1]:
        raise ValueError(f'Unexpected detector output shape: {output.shape}')
    if not np.isfinite(output).all():
        raise ValueError('Detector output contains NaN or infinity')
    pred = output[0]
    scores = pred[4:].max(axis=0)
    score_thresh = betaconfig.global_min_prob if min_prob is None else min_prob
    selected = np.flatnonzero((scores >= score_thresh) & (pred[2] > 0) & (pred[3] > 0))
    candidates = pred[:, selected].T
    if not len(candidates):
        return []

    class_ids = candidates[:, 4:].argmax(axis=1)
    scores = scores[selected]
    coords = candidates[:, :4].astype(np.float64)
    coords[:, :2] -= coords[:, 2:] / 2
    # Allow different categories (for example, a person and their face) to overlap.
    indices = []
    for class_id in np.unique(class_ids):
        group = np.flatnonzero(class_ids == class_id)
        kept = cv2.dnn.NMSBoxes(coords[group].tolist(), scores[group].tolist(), score_thresh,
                                getattr(betaconst, 'nms_threshold', 0.45))
        indices.extend(group[np.asarray(kept, dtype=np.intp).reshape(-1)])
    indices.sort(key=lambda index: scores[index], reverse=True)
    scale, top, left = scale_params
    boxes = []
    for index in indices:
        x, y, w, h = coords[index]
        boxes.append({
            'x': float(math.floor((x - left) / scale)),
            'y': float(math.floor((y - top) / scale)),
            'w': float(math.ceil(w / scale)),
            'h': float(math.ceil(h / scale)),
            'class_id': detector.class_ids[class_ids[index]],
            'score': float(scores[index]),
            't': t,
        })
    return boxes


def raw_boxes_for_img(img, session, t):
    backend = detector_backend()
    detector = get_detector()
    adj_img, scale = prep_img_for_nn(img, detector.size)
    try:
        return get_model_output(adj_img, session, detector, scale, t)
    except Exception as err:
        raise DetectorBackendError(f'{BACKEND_NAMES[backend]} detector inference failed: {err}') from err


def needs_eye_points(raw, parts_to_blur):
    label = betaconst.classes[int(raw['class_id'])][0]
    return (eyes_enabled() and label == 'face' and label in parts_to_blur
            and raw['score'] > parts_to_blur[label]['min_prob'])


def get_eye_points(img, box):
    x, y, w, h = (int(box[key]) for key in ('x', 'y', 'w', 'h'))
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(img.shape[1], x + w), min(img.shape[0], y + h)
    if x2 <= x1 or y2 <= y1:
        return None

    blob, scale, pad_x, pad_y = resize_face_img(img[y1:y2, x1:x2])
    try:
        output = get_eyes_session()(blob)[0]
        if not isinstance(output, np.ndarray):
            raise ValueError('PFLD did not return an output tensor')
        if output.size == 0:
            return None
        if output.shape != (1, 196) or not np.isfinite(output).all():
            raise ValueError(f'Invalid PFLD output tensor: {output.shape}')
    except Exception as err:
        raise EyeModelError(f'PFLD model failed: {err}') from err

    eyes = (output.reshape(98, 2)[[60, 72]] * 112 - [pad_x, pad_y]) / scale
    eyes += [x1, y1]
    if (eyes < [x1, y1]).any() or (eyes >= [x2, y2]).any():
        return None
    eyes = np.trunc(eyes).astype(np.int64)
    if np.array_equal(eyes[0], eyes[1]):
        return None
    return eyes.tolist()


def eye_box_key(raw):
    return bu_hash.dictionary_hash([raw[k] for k in ('t', 'x', 'y', 'w', 'h')], 24)


def prepare_cached_eyes(cache, box_path, eye_key):
    if eye_key is None or cache['eye_key'] == eye_key:
        return False
    # Read old sidecars when available. All subsequent writes use the box cache.
    sidecar = box_path.with_name(f'{box_path.stem}-{eye_key}-eyes.gz')
    old_eyes = bu_hash.read_json(sidecar, dict) or {}
    for raw in cache['boxes']:
        eyes = old_eyes.get(eye_box_key(raw)) if old_eyes else None
        if bu_hash.valid_eye_points(eyes):
            raw['eyes'] = eyes
        else:
            raw.pop('eyes', None)
    cache['eye_key'] = eye_key
    return True


def add_eye_points(img, raw_boxes, parts_to_blur):
    changed = False
    for raw in raw_boxes:
        if 'eyes' in raw or not needs_eye_points(raw, parts_to_blur):
            continue
        raw['eyes'] = get_eye_points(img, raw)
        changed = True
    return changed
