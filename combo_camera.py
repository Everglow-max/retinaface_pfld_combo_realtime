#!/usr/bin/env python3
import argparse
import os
import sys
import time
from itertools import product
from math import ceil

import cv2
import numpy as np
import onnxruntime as ort
import torch


def letterbox_resize(image, target_size, bg_color=114):
    target_w, target_h = target_size
    h, w = image.shape[:2]

    ratio = min(target_w / w, target_h / h)
    new_w = int(w * ratio)
    new_h = int(h * ratio)

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.full((target_h, target_w, 3), bg_color, dtype=np.uint8)

    dx = (target_w - new_w) // 2
    dy = (target_h - new_h) // 2
    canvas[dy:dy + new_h, dx:dx + new_w] = resized

    return canvas, ratio, dx, dy


def prior_box(image_size):
    min_sizes = [[16, 32], [64, 128], [256, 512]]
    steps = [8, 16, 32]

    anchors = []
    feature_maps = [[ceil(image_size[0] / step), ceil(image_size[1] / step)] for step in steps]

    for k, fmap in enumerate(feature_maps):
        for i, j in product(range(fmap[0]), range(fmap[1])):
            for min_size in min_sizes[k]:
                s_kx = min_size / image_size[1]
                s_ky = min_size / image_size[0]
                cx = (j + 0.5) * steps[k] / image_size[1]
                cy = (i + 0.5) * steps[k] / image_size[0]
                anchors += [cx, cy, s_kx, s_ky]

    return np.asarray(anchors, dtype=np.float32).reshape(-1, 4)


def decode_boxes(loc, priors):
    variances = [0.1, 0.2]
    boxes = np.concatenate((
        priors[:, :2] + loc[:, :2] * variances[0] * priors[:, 2:],
        priors[:, 2:] * np.exp(loc[:, 2:] * variances[1]),
    ), axis=1)
    boxes[:, :2] -= boxes[:, 2:] / 2
    boxes[:, 2:] += boxes[:, :2]
    return boxes


def decode_landmarks(pre, priors):
    variances = [0.1, 0.2]
    landmarks = np.concatenate((
        priors[:, :2] + pre[:, :2] * variances[0] * priors[:, 2:],
        priors[:, :2] + pre[:, 2:4] * variances[0] * priors[:, 2:],
        priors[:, :2] + pre[:, 4:6] * variances[0] * priors[:, 2:],
        priors[:, :2] + pre[:, 6:8] * variances[0] * priors[:, 2:],
        priors[:, :2] + pre[:, 8:10] * variances[0] * priors[:, 2:],
    ), axis=1)
    return landmarks


def nms(dets, thresh=0.4):
    x1 = dets[:, 0]
    y1 = dets[:, 1]
    x2 = dets[:, 2]
    y2 = dets[:, 3]
    scores = dets[:, 4]

    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h

        iou = inter / (areas[i] + areas[order[1:]] - inter)
        inds = np.where(iou <= thresh)[0]
        order = order[inds + 1]

    return keep


def build_retina_session(model_path, provider_choice, ort_threads):
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if ort_threads > 0:
        opts.intra_op_num_threads = ort_threads
        opts.inter_op_num_threads = max(1, ort_threads // 2)

    available = ort.get_available_providers()
    if provider_choice == "cpu":
        providers = ["CPUExecutionProvider"]
    elif provider_choice == "cuda" and "CUDAExecutionProvider" in available:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    elif provider_choice == "cuda":
        providers = ["CPUExecutionProvider"]
    else:
        providers = []
        if "CUDAExecutionProvider" in available:
            providers.append("CUDAExecutionProvider")
        providers.append("CPUExecutionProvider")

    session = ort.InferenceSession(model_path, sess_options=opts, providers=providers)

    input_meta = session.get_inputs()[0]
    in_shape = input_meta.shape
    if len(in_shape) != 4 or in_shape[0] != 1 or in_shape[1] != 3:
        raise ValueError(f"unexpected RetinaFace input shape: {in_shape}")

    model_h = int(in_shape[2])
    model_w = int(in_shape[3])

    output_map = {}
    for out in session.get_outputs():
        output_map[out.shape[-1]] = out.name

    if 4 not in output_map or 2 not in output_map:
        raise ValueError("RetinaFace ONNX outputs missing required heads")

    return {
        "session": session,
        "input_name": input_meta.name,
        "loc_name": output_map[4],
        "conf_name": output_map[2],
        "landm_name": output_map.get(10),
        "model_h": model_h,
        "model_w": model_w,
        "provider": session.get_providers()[0],
    }


def load_pfld_model(repo_path, model_path, device_choice):
    if repo_path not in sys.path:
        sys.path.insert(0, repo_path)

    from models.pfld import PFLDInference  # pylint: disable=import-outside-toplevel

    if device_choice == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
    elif device_choice == "auto" and torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    checkpoint = torch.load(model_path, map_location="cpu")
    model = PFLDInference()
    if isinstance(checkpoint, dict) and "pfld_backbone" in checkpoint:
        model.load_state_dict(checkpoint["pfld_backbone"])
    else:
        model.load_state_dict(checkpoint)

    model.eval().to(device)
    return model, device


def preprocess_retina(frame, model_w, model_h, mean_values):
    letterbox_img, ratio, dx, dy = letterbox_resize(frame, (model_w, model_h), bg_color=114)

    infer_img = letterbox_img.astype(np.float32)
    infer_img -= np.array(mean_values, dtype=np.float32)
    infer_img = np.transpose(infer_img, (2, 0, 1))[None, :, :, :]

    return infer_img, ratio, dx, dy


def postprocess_retina(loc, conf, landm, priors, model_w, model_h, frame_w, frame_h,
                       ratio, dx, dy, score_thresh, nms_thresh):
    loc = loc.squeeze(0)
    conf = conf.squeeze(0)
    has_landm = landm is not None
    if has_landm:
        landm = landm.squeeze(0)

    boxes = decode_boxes(loc, priors)
    boxes *= np.array([model_w, model_h, model_w, model_h], dtype=np.float32)

    landmarks = None
    if has_landm:
        landmarks = decode_landmarks(landm, priors)
        landmarks *= np.array([
            model_w,
            model_h,
            model_w,
            model_h,
            model_w,
            model_h,
            model_w,
            model_h,
            model_w,
            model_h,
        ], dtype=np.float32)

    scores = conf[:, 1]

    inds = np.where(scores > score_thresh)[0]
    if len(inds) == 0:
        return np.empty((0, 5), dtype=np.float32), np.empty((0, 5, 2), dtype=np.float32)

    boxes = boxes[inds]
    scores = scores[inds]
    if has_landm:
        landmarks = landmarks[inds]

    order = scores.argsort()[::-1]
    boxes = boxes[order]
    scores = scores[order]
    if has_landm:
        landmarks = landmarks[order]

    dets = np.hstack((boxes, scores[:, np.newaxis])).astype(np.float32, copy=False)
    keep = nms(dets, nms_thresh)
    dets = dets[keep]
    if has_landm:
        landmarks = landmarks[keep]

    # map from letterbox back to original frame
    dets[:, 0::2] = np.clip((dets[:, 0::2] - dx) / ratio, 0, frame_w - 1)
    dets[:, 1::2] = np.clip((dets[:, 1::2] - dy) / ratio, 0, frame_h - 1)

    if not has_landm:
        return dets, np.empty((0, 5, 2), dtype=np.float32)

    landmarks[:, 0::2] = np.clip((landmarks[:, 0::2] - dx) / ratio, 0, frame_w - 1)
    landmarks[:, 1::2] = np.clip((landmarks[:, 1::2] - dy) / ratio, 0, frame_h - 1)

    return dets, landmarks.reshape(-1, 5, 2)


def prepare_pfld_face(frame, box, crop_scale):
    frame_h, frame_w = frame.shape[:2]
    x1, y1, x2, y2 = (box[:4] + 0.5).astype(np.int32)

    w = x2 - x1 + 1
    h = y2 - y1 + 1
    cx = x1 + w // 2
    cy = y1 + h // 2

    size = int(max(w, h) * crop_scale)
    raw_x1 = cx - size // 2
    raw_y1 = cy - size // 2
    raw_x2 = raw_x1 + size
    raw_y2 = raw_y1 + size

    x1 = max(0, raw_x1)
    y1 = max(0, raw_y1)
    x2 = min(frame_w, raw_x2)
    y2 = min(frame_h, raw_y2)

    edx1 = max(0, -raw_x1)
    edy1 = max(0, -raw_y1)
    edx2 = max(0, raw_x2 - frame_w)
    edy2 = max(0, raw_y2 - frame_h)

    cropped = frame[y1:y2, x1:x2]
    if edx1 > 0 or edy1 > 0 or edx2 > 0 or edy2 > 0:
        cropped = cv2.copyMakeBorder(cropped,
                                     edy1,
                                     edy2,
                                     edx1,
                                     edx2,
                                     cv2.BORDER_CONSTANT,
                                     0)

    inp = cv2.resize(cropped, (112, 112)).astype(np.float32)
    tensor = torch.from_numpy(inp).permute(2, 0, 1) / 255.0

    meta = (x1, y1, size, edx1, edy1)
    return tensor, meta


def select_key_points(landmarks98, mode, nose_index, upper_lip_index, lower_lip_index):
    # WFLW-98 layout: nose is 51..59, mouth is 76..95.
    if landmarks98.shape[0] < 96:
        return None

    if mode == "fixed":
        max_idx = max(nose_index, upper_lip_index, lower_lip_index)
        if max_idx >= landmarks98.shape[0]:
            return None

        nose_tip = landmarks98[nose_index]
        upper_lip_top = landmarks98[upper_lip_index]
        lower_lip_bottom = landmarks98[lower_lip_index]
    else:
        nose_region = landmarks98[51:60]
        mouth_region = landmarks98[76:96]
        nose_tip = nose_region[np.argmax(nose_region[:, 1])]
        upper_lip_top = mouth_region[np.argmin(mouth_region[:, 1])]
        lower_lip_bottom = mouth_region[np.argmax(mouth_region[:, 1])]

    return {
        "nose_tip": nose_tip,
        "upper_lip_top": upper_lip_top,
        "lower_lip_bottom": lower_lip_bottom,
    }


def det_center_size(det):
    w = max(1.0, float(det[2] - det[0]))
    h = max(1.0, float(det[3] - det[1]))
    center = np.asarray([(det[0] + det[2]) * 0.5, (det[1] + det[3]) * 0.5], dtype=np.float32)
    return center, max(w, h)


def smooth_with_limit(prev_pt, curr_pt, alpha, max_jump):
    curr_pt = curr_pt.astype(np.float32)
    if prev_pt is None:
        return curr_pt

    prev_pt = prev_pt.astype(np.float32)
    delta = curr_pt - prev_pt
    dist = float(np.linalg.norm(delta))
    if max_jump > 0 and dist > max_jump:
        curr_pt = prev_pt + (delta / dist) * max_jump

    alpha = min(1.0, max(0.0, float(alpha)))
    return prev_pt * (1.0 - alpha) + curr_pt * alpha


def assign_tracks(dets, tracks, frame_idx, match_ratio):
    mapping = [-1] * len(dets)
    used_track_ids = set()

    for det_idx, det in enumerate(dets):
        center, size = det_center_size(det)
        max_dist = max(8.0, match_ratio * size)

        best_idx = -1
        best_dist = float("inf")
        for track_idx, track in enumerate(tracks):
            if track_idx in used_track_ids:
                continue
            dist = float(np.linalg.norm(center - track["center"]))
            if dist < max_dist and dist < best_dist:
                best_dist = dist
                best_idx = track_idx

        if best_idx < 0:
            tracks.append({
                "center": center,
                "last_seen": frame_idx,
                "upper": None,
                "lower": None,
            })
            best_idx = len(tracks) - 1

        mapping[det_idx] = best_idx
        used_track_ids.add(best_idx)

    return mapping


def parse_args():
    parser = argparse.ArgumentParser(description="RetinaFace + PFLD realtime camera demo")
    default_dir = os.path.dirname(os.path.abspath(__file__))
    parser.add_argument(
        "--retina_model",
        default=os.path.join(default_dir, "models", "RetinaFace_mobile320.onnx"),
        type=str,
    )
    parser.add_argument(
        "--pfld_model",
        default=os.path.join(default_dir, "models", "checkpoint_best.pth.tar"),
        type=str,
    )
    parser.add_argument(
        "--pfld_repo",
        default="/home/everglow/PFLD-pytorch",
        type=str,
    )
    parser.add_argument("--camera_id", default=0, type=int)
    parser.add_argument("--width", default=640, type=int)
    parser.add_argument("--height", default=480, type=int)
    parser.add_argument("--retina_provider", choices=["auto", "cpu", "cuda"], default="cpu")
    parser.add_argument("--retina_threads", default=2, type=int)
    parser.add_argument("--pfld_device", choices=["auto", "cpu", "cuda"], default="cpu")
    parser.add_argument("--pfld_threads", default=2, type=int)
    parser.add_argument("--score_thresh", default=0.6, type=float)
    parser.add_argument("--nms_thresh", default=0.4, type=float)
    parser.add_argument("--crop_scale", default=1.2, type=float)
    parser.add_argument("--max_faces", default=5, type=int)
    parser.add_argument("--detect_interval", default=1, type=int)
    parser.add_argument("--mean_values", default="104,117,123", type=str)
    parser.add_argument("--keypoint_mode", choices=["fixed", "extrema"], default="fixed")
    parser.add_argument("--nose_source", choices=["retina", "pfld"], default="retina")
    parser.add_argument("--nose_index", default=57, type=int)
    parser.add_argument("--upper_lip_index", default=79, type=int)
    parser.add_argument("--lower_lip_index", default=85, type=int)
    parser.add_argument("--ul_smooth_alpha", default=0.25, type=float)
    parser.add_argument("--ul_max_jump_ratio", default=0.08, type=float)
    parser.add_argument("--track_match_ratio", default=0.6, type=float)
    parser.add_argument("--track_ttl", default=10, type=int)
    parser.add_argument("--no_ul_stabilize", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()

    args.detect_interval = max(1, args.detect_interval)
    args.crop_scale = max(1.0, args.crop_scale)
    args.score_thresh = min(1.0, max(0.01, args.score_thresh))
    args.nms_thresh = min(0.9, max(0.1, args.nms_thresh))
    args.nose_index = max(0, args.nose_index)
    args.upper_lip_index = max(0, args.upper_lip_index)
    args.lower_lip_index = max(0, args.lower_lip_index)
    args.ul_smooth_alpha = min(1.0, max(0.01, args.ul_smooth_alpha))
    args.ul_max_jump_ratio = min(0.5, max(0.005, args.ul_max_jump_ratio))
    args.track_match_ratio = min(2.0, max(0.1, args.track_match_ratio))
    args.track_ttl = max(1, args.track_ttl)
    args.ul_stabilize = not args.no_ul_stabilize

    if args.pfld_threads > 0:
        torch.set_num_threads(args.pfld_threads)
    cv2.setNumThreads(1)

    mean_values = tuple(float(x.strip()) for x in args.mean_values.split(","))
    if len(mean_values) != 3:
        raise ValueError("mean_values must have 3 values")

    retina = build_retina_session(args.retina_model, args.retina_provider, args.retina_threads)
    priors = prior_box((retina["model_h"], retina["model_w"]))

    pfld_model, pfld_device = load_pfld_model(args.pfld_repo, args.pfld_model, args.pfld_device)

    cap = cv2.VideoCapture(args.camera_id)
    if args.width > 0:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    if args.height > 0:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    if not cap.isOpened():
        raise RuntimeError(f"cannot open camera id={args.camera_id}")

    print(f"Retina provider: {retina['provider']} | input: 1x3x{retina['model_h']}x{retina['model_w']}")
    print(f"PFLD device: {pfld_device}")
    if args.nose_source == "retina" and retina["landm_name"] is None:
        print("Warning: RetinaFace output has no landmarks, fallback to PFLD nose.")
    print(
        "Key points: "
        f"mode={args.keypoint_mode} source={args.nose_source} "
        f"nose={args.nose_index} upper={args.upper_lip_index} lower={args.lower_lip_index}"
    )
    print(
        "UL stabilize: "
        f"enabled={args.ul_stabilize} alpha={args.ul_smooth_alpha} "
        f"max_jump_ratio={args.ul_max_jump_ratio} track_match={args.track_match_ratio} ttl={args.track_ttl}"
    )

    prev = time.time()
    fps = 0.0
    frame_idx = 0
    cached_dets = np.empty((0, 5), dtype=np.float32)
    cached_retina_landmarks = np.empty((0, 5, 2), dtype=np.float32)
    tracks = []

    while True:
        ok, frame = cap.read()
        if not ok:
            continue

        frame_idx += 1
        if (frame_idx - 1) % args.detect_interval == 0:
            h, w = frame.shape[:2]
            inp, ratio, dx, dy = preprocess_retina(frame,
                                                   retina["model_w"],
                                                   retina["model_h"],
                                                   mean_values)
            if retina["landm_name"] is not None:
                loc, conf, landm = retina["session"].run(
                    [retina["loc_name"], retina["conf_name"], retina["landm_name"]],
                    {retina["input_name"]: inp},
                )
            else:
                loc, conf = retina["session"].run(
                    [retina["loc_name"], retina["conf_name"]],
                    {retina["input_name"]: inp},
                )
                landm = None

            cached_dets, cached_retina_landmarks = postprocess_retina(loc,
                                                                       conf,
                                                                       landm,
                                                                       priors,
                                                                       retina["model_w"],
                                                                       retina["model_h"],
                                                                       w,
                                                                       h,
                                                                       ratio,
                                                                       dx,
                                                                       dy,
                                                                       args.score_thresh,
                                                                       args.nms_thresh)

        tracks[:] = [t for t in tracks if frame_idx - t["last_seen"] <= args.track_ttl]
        active_dets = cached_dets[:args.max_faces]

        face_tensors = []
        metas = []
        for det in active_dets:
            tensor, meta = prepare_pfld_face(frame, det, args.crop_scale)
            face_tensors.append(tensor)
            metas.append(meta)

        if face_tensors:
            batch = torch.stack(face_tensors).to(pfld_device, non_blocking=True)
            with torch.inference_mode():
                _, landmarks_batch = pfld_model(batch)

            landmarks_batch = landmarks_batch.detach().cpu().numpy().reshape(-1, 98, 2)
            track_ids = assign_tracks(active_dets,
                                      tracks,
                                      frame_idx,
                                      args.track_match_ratio)

            for face_idx, (det, pre_landmark, meta) in enumerate(
                zip(active_dets, landmarks_batch, metas)
            ):
                x1, y1, size, edx1, edy1 = meta
                pre_landmark = pre_landmark * [size, size] - [edx1, edy1]

                bx1, by1, bx2, by2, score = det
                bx1, by1, bx2, by2 = map(int, [bx1, by1, bx2, by2])
                cv2.rectangle(frame, (bx1, by1), (bx2, by2), (0, 255, 255), 2)
                cv2.putText(frame, f"{score:.2f}", (bx1, max(0, by1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

                track = tracks[track_ids[face_idx]]
                center, face_size = det_center_size(det)
                track["center"] = center
                track["last_seen"] = frame_idx

                picked = select_key_points(pre_landmark,
                                           args.keypoint_mode,
                                           args.nose_index,
                                           args.upper_lip_index,
                                           args.lower_lip_index)
                if picked is not None:
                    nose_pt = picked["nose_tip"].astype(np.float32)
                    up_pt = picked["upper_lip_top"].astype(np.float32)
                    low_pt = picked["lower_lip_bottom"].astype(np.float32)

                    nose_xy = np.array([x1 + nose_pt[0], y1 + nose_pt[1]], dtype=np.float32)
                    if (
                        args.nose_source == "retina"
                        and face_idx < len(cached_retina_landmarks)
                        and cached_retina_landmarks.shape[1] >= 3
                    ):
                        # RetinaFace 5-point order is eye-eye-nose-mouth-mouth.
                        nose_xy = cached_retina_landmarks[face_idx, 2].astype(np.float32)

                    up_xy = np.array([x1 + up_pt[0], y1 + up_pt[1]], dtype=np.float32)
                    low_xy = np.array([x1 + low_pt[0], y1 + low_pt[1]], dtype=np.float32)

                    if args.ul_stabilize:
                        max_jump = args.ul_max_jump_ratio * face_size
                        track["upper"] = smooth_with_limit(track["upper"],
                                                            up_xy,
                                                            args.ul_smooth_alpha,
                                                            max_jump)
                        track["lower"] = smooth_with_limit(track["lower"],
                                                            low_xy,
                                                            args.ul_smooth_alpha,
                                                            max_jump)
                        up_xy = track["upper"]
                        low_xy = track["lower"]
                    else:
                        track["upper"] = up_xy
                        track["lower"] = low_xy

                    nose_xy_i = nose_xy.astype(np.int32)
                    up_xy_i = up_xy.astype(np.int32)
                    low_xy_i = low_xy.astype(np.int32)

                    cv2.circle(frame, (int(nose_xy_i[0]), int(nose_xy_i[1])), 4, (0, 0, 255), -1)
                    cv2.circle(frame, (int(up_xy_i[0]), int(up_xy_i[1])), 4, (0, 255, 255), -1)
                    cv2.circle(frame, (int(low_xy_i[0]), int(low_xy_i[1])), 4, (255, 255, 0), -1)

                    cv2.putText(frame, "N", (int(nose_xy_i[0]) + 5, int(nose_xy_i[1]) - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
                    cv2.putText(frame, "U", (int(up_xy_i[0]) + 5, int(up_xy_i[1]) - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
                    cv2.putText(frame, "L", (int(low_xy_i[0]) + 5, int(low_xy_i[1]) - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)

        now = time.time()
        dt = now - prev
        prev = now
        if dt > 0:
            inst = 1.0 / dt
            if fps == 0.0:
                fps = inst
            else:
                fps = 0.9 * fps + 0.1 * inst

        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (0, 255, 0), 2)
        cv2.putText(frame, f"Faces: {min(len(cached_dets), args.max_faces)}", (10, 58),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(frame, f"Retina:{retina['provider']} PFLD:{pfld_device} Nose:{args.nose_source}", (10, 84),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        cv2.imshow("RetinaFace + PFLD", frame)
        if cv2.waitKey(1) == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
