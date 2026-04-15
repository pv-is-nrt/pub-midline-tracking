import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
from skimage import morphology
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, RANSACRegressor


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def load_tiff_frames(path: Path) -> List[np.ndarray]:
    frames: List[np.ndarray] = []
    with Image.open(path) as img:
        try:
            idx = 0
            while True:
                img.seek(idx)
                frames.append(np.array(img))
                idx += 1
        except EOFError:
            pass
    return frames


def load_mask_stack(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npz":
        data = np.load(path)
        key = "arr_0" if "arr_0" in data else list(data.keys())[0]
        return data[key]
    if path.is_dir():
        masks: List[np.ndarray] = []
        for p in sorted(path.glob("mask_*.png")):
            masks.append(cv2.imread(str(p), cv2.IMREAD_UNCHANGED))
        return np.stack(masks, axis=0)
    raise FileNotFoundError(f"Mask stack not found at {path}")


# ---------------------------------------------------------------------------
# Mask utilities
# ---------------------------------------------------------------------------

def outline_cells(mask: np.ndarray) -> np.ndarray:
    """Compute outlines of each labeled cell; returns binary uint8 (255=outline)."""
    unique_labels = np.unique(mask[mask > 0])
    outline_image = np.zeros_like(mask, dtype=np.uint8)
    for lbl in unique_labels:
        cell = mask == lbl
        outline = morphology.binary_dilation(cell) ^ cell
        outline_image[outline] = 255
    return outline_image


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def calculate_line_endpoints(center_x: float, center_y: float, angle_deg: float, img_width: float, img_height: float) -> List[List[float]]:
    """Extend a line through (center_x, center_y) at angle_deg to image bounds."""
    angle_rad = math.radians(angle_deg)
    dx, dy = math.cos(angle_rad), math.sin(angle_rad)
    intersections: List[List[float]] = []

    for t_calc in (
        lambda: (0 - center_x) / dx if dx != 0 else None,  # left
        lambda: (img_width - center_x) / dx if dx != 0 else None,  # right
        lambda: (0 - center_y) / dy if dy != 0 else None,  # top
        lambda: (img_height - center_y) / dy if dy != 0 else None,  # bottom
    ):
        t = t_calc()
        if t is None:
            continue
        x, y = center_x + t * dx, center_y + t * dy
        if 0 <= x <= img_width and 0 <= y <= img_height:
            if not any(abs(x - p[0]) < 1e-6 and abs(y - p[1]) < 1e-6 for p in intersections):
                intersections.append([x, y])

    if len(intersections) != 2:
        large = max(img_width, img_height) * 2
        return [[center_x + large * dx, center_y + large * dy], [center_x - large * dx, center_y - large * dy]]
    return intersections


# ---------------------------------------------------------------------------
# Region properties & candidates
# ---------------------------------------------------------------------------

def get_centroids(mask: np.ndarray) -> Dict[int, Tuple[float, float]]:
    """Calculate centroids of each labeled region in the mask."""
    unique_labels = np.unique(mask[mask > 0])
    centroids = {}
    for label in unique_labels:
        coords = np.column_stack(np.where(mask == label))
        centroid = coords.mean(axis=0)
        centroids[label] = tuple(centroid)
    return centroids


def _get_cell_properties_from_minAreaRect(mask: np.ndarray, cell_id: int) -> Optional[Dict]:
    """Calculate cell properties using OpenCV's minAreaRect on contours."""
    cell_mask = (mask == cell_id).astype(np.uint8)
    area = np.sum(cell_mask)
    contours, _ = cv2.findContours(cell_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours or len(contours[0]) < 5:
        return None
    contour = max(contours, key=cv2.contourArea)
    rect = cv2.minAreaRect(contour)
    center = rect[0]
    box_points = np.int0(cv2.boxPoints(rect))
    
    # Calculate axes from bounding box midpoints
    midpoints = []
    for j in range(4):
        next_j = (j + 1) % 4
        midpoint = (box_points[j] + box_points[next_j]) / 2
        midpoints.append(midpoint)
    axis1_p1, axis1_p2 = midpoints[0], midpoints[2]
    axis2_p1, axis2_p2 = midpoints[1], midpoints[3]
    axis1_length = np.linalg.norm(axis1_p2 - axis1_p1)
    axis2_length = np.linalg.norm(axis2_p2 - axis2_p1)
    
    if axis1_length >= axis2_length:
        major_p1, major_p2 = axis1_p1, axis1_p2
        minor_p1, minor_p2 = axis2_p1, axis2_p2
        major_length = axis1_length
        minor_length = axis2_length
    else:
        major_p1, major_p2 = axis2_p1, axis2_p2
        minor_p1, minor_p2 = axis1_p1, axis1_p2
        major_length = axis2_length
        minor_length = axis1_length
    
    dx = major_p2[0] - major_p1[0]
    dy = major_p2[1] - major_p1[1]
    angle = math.degrees(math.atan2(dy, dx))
    while angle > 180:
        angle -= 360
    while angle <= -180:
        angle += 360
    if angle < 0:
        angle += 180
    
    aspect_ratio = major_length / minor_length if minor_length > 0 else float('inf')
    return {
        'center': center,
        'major_axis': (major_p1, major_p2),
        'minor_axis': (minor_p1, minor_p2),
        'major_length': major_length,
        'minor_length': minor_length,
        'angle': angle,
        'aspect_ratio': aspect_ratio,
        'area': area,
        'box_points': box_points,
        'contour': contour
    }


def _get_all_cell_properties(mask: np.ndarray) -> Dict[int, Dict]:
    """Calculate morphological properties for all cells using minAreaRect."""
    unique_ids = np.unique(mask)
    unique_ids = unique_ids[unique_ids > 0]
    properties = {}
    for cell_id in unique_ids:
        cell_props = _get_cell_properties_from_minAreaRect(mask, cell_id)
        if cell_props is not None:
            properties[cell_id] = cell_props
    return properties


def _filter_cells_by_property(properties_dict: Dict, property_name: str, min_value: float, max_value: float) -> List[int]:
    """Filter cells based on a property within a range."""
    filtered_ids = []
    for cell_id, props in properties_dict.items():
        if property_name in props:
            value = props[property_name]
            if min_value <= value <= max_value:
                filtered_ids.append(cell_id)
    return filtered_ids


def get_candidate_midline_cells(mask: np.ndarray, criteria: Dict) -> List[int]:
    """Identify candidate midline cells based on morphological criteria."""
    properties = _get_all_cell_properties(mask)
    if not properties:
        return []
    
    # Handle relative_max area criterion
    if 'area' in criteria and 'relative_max' in criteria['area']:
        areas = [props['area'] for props in properties.values()]
        avg_area = sum(areas) / len(areas) if areas else 1
        if 'min' not in criteria['area']:
            criteria['area']['min'] = 0
        criteria['area']['max'] = criteria['area']['relative_max'] * avg_area
    
    # Filter by aspect ratio
    max_aspect = criteria.get('aspect_ratio', {}).get('max', float('inf'))
    if max_aspect == "Infinity":
        max_aspect = float('inf')
    aspect_ratio_cells = _filter_cells_by_property(
        properties, 'aspect_ratio',
        criteria.get('aspect_ratio', {}).get('min', 0),
        max_aspect
    )
    
    # Filter by angle (multiple ranges)
    angle_cells = []
    for angle_range in criteria.get('angle', []):
        if isinstance(angle_range, tuple):
            min_angle, max_angle = angle_range
        else:
            min_angle = float(angle_range['min'])
            max_angle = float(angle_range['max'])
        angle_cells.extend(_filter_cells_by_property(
            properties, 'angle', float(min_angle), float(max_angle)
        ))
    
    # Filter by area
    area_cells = _filter_cells_by_property(
        properties, 'area',
        float(criteria.get('area', {}).get('min', 0)),
        float(criteria.get('area', {}).get('max', float('inf')))
    )
    
    # Filter by edge trimming
    edge_filter_cells = list(properties.keys())
    if 'trim_edge_percent' in criteria and criteria['trim_edge_percent'] > 0:
        mask_height, mask_width = mask.shape[:2]
        edge_buffer = (criteria['trim_edge_percent'] / 100.0) * min(mask_height, mask_width)
        edge_filter_cells = []
        for cell_id, props in properties.items():
            center_x, center_y = props['center']
            if (edge_buffer <= center_x <= mask_width - edge_buffer and
                edge_buffer <= center_y <= mask_height - edge_buffer):
                edge_filter_cells.append(cell_id)
    
    # Intersect all filters
    midline_cells = [cell_id for cell_id in aspect_ratio_cells
                    if cell_id in angle_cells and cell_id in area_cells and cell_id in edge_filter_cells]
    return midline_cells


def _angle_in_ranges(angle: float, ranges: List[Tuple[float, float]]) -> bool:
    for a0, a1 in ranges:
        if a0 <= angle <= a1:
            return True
    return False


# ---------------------------------------------------------------------------
# Helpers for midline assembly
# ---------------------------------------------------------------------------

def _minarea_rect_from_centroids(centroids_yx: np.ndarray):
    points_xy = np.array(centroids_yx[:, [1, 0]], dtype=np.float32)
    return cv2.minAreaRect(points_xy)


def get_orientation_from_minAreaRect(rect) -> float:
    """Calculate orientation from bounding box midpoints for consistent angle calculation."""
    box_points = np.int0(cv2.boxPoints(rect))
    midpoints = []
    for j in range(4):
        next_j = (j + 1) % 4
        midpoint = (box_points[j] + box_points[next_j]) / 2
        midpoints.append(midpoint)
    axis1_p1, axis1_p2 = midpoints[0], midpoints[2]
    axis2_p1, axis2_p2 = midpoints[1], midpoints[3]
    axis1_length = np.linalg.norm(axis1_p2 - axis1_p1)
    axis2_length = np.linalg.norm(axis2_p2 - axis2_p1)
    if axis1_length >= axis2_length:
        major_p1, major_p2 = axis1_p1, axis1_p2
    else:
        major_p1, major_p2 = axis2_p1, axis2_p2
    dx = major_p2[0] - major_p1[0]
    dy = major_p2[1] - major_p1[1]
    angle = math.degrees(math.atan2(dy, dx))
    while angle > 180:
        angle -= 360
    while angle <= -180:
        angle += 360
    if angle < 0:
        angle += 180
    return angle


def get_midline_cell_centroids(mask: np.ndarray, labels: List[int]) -> np.ndarray:
    all_centroids = get_centroids(mask)
    return np.array([all_centroids[label] for label in labels if label in all_centroids])


def validate_cluster_angle(rect, angle_criteria) -> bool:
    if not angle_criteria:
        return True
    angle = get_orientation_from_minAreaRect(rect)
    for angle_range in angle_criteria:
        min_angle, max_angle = angle_range if isinstance(angle_range, tuple) else (angle_range["min"], angle_range["max"])
        if min_angle <= angle <= max_angle:
            return True
    return False


def create_final_midline(rect, cells: List[int]) -> Dict:
    width, height = rect[1]
    combined_minor = float(min(width, height))
    combined_major = float(max(width, height))
    combined_ar = combined_major / combined_minor if combined_minor > 0 else 1.0
    combined_angle = get_orientation_from_minAreaRect(rect)
    cx, cy = rect[0]
    angle_rad = math.radians(combined_angle)
    half_major = combined_major / 2.0
    return {
        "bounding_rect": [
            [float(cx), float(cy)],
            [float(width), float(height)],
            float(rect[2]),
        ],
        "major_axis_length": combined_major,
        "minor_axis_length": combined_minor,
        "aspect_ratio": combined_ar,
        "orientation_angle": combined_angle,
        "center": (float(cx), float(cy)),
        "major_axis_endpoints": (
            (
                float(cx + half_major * math.cos(angle_rad)),
                float(cy + half_major * math.sin(angle_rad)),
            ),
            (
                float(cx - half_major * math.cos(angle_rad)),
                float(cy - half_major * math.sin(angle_rad)),
            ),
        ),
        "total_cells": len(cells),
        "num_clusters_combined": 1,
        "cells": cells,
    }


# ---------------------------------------------------------------------------
# Midline assembly methods
# ---------------------------------------------------------------------------

def assemble_midline_ransac(mask, candidate_cells, cluster_validation, residual_threshold=30, min_samples=10, **kwargs):
    centroids = get_midline_cell_centroids(mask, candidate_cells)
    if len(centroids) < min_samples:
        return [], {}, None, "not_enough_candidates", 0
    try:
        ransac = RANSACRegressor(min_samples=min_samples, residual_threshold=residual_threshold, max_trials=100)
        ransac.fit(centroids[:, 0].reshape(-1, 1), centroids[:, 1])
        filtered_cells = [candidate_cells[i] for i, inlier in enumerate(ransac.inlier_mask_) if inlier]
    except Exception:
        return [], {}, None, "ransac_failed", 0
    if len(filtered_cells) < cluster_validation["min_size"]:
        return [], {}, None, "min_size_not_met", 1
    centroids_filtered = get_midline_cell_centroids(mask, filtered_cells)
    rect = _minarea_rect_from_centroids(centroids_filtered)
    width, height = rect[1]
    aspect_ratio = max(width, height) / min(width, height) if min(width, height) > 0 else 1.0
    clusters_info = {
        0: {
            "aspect_ratio": aspect_ratio,
            "size": len(filtered_cells),
            "bounding_rect": [list(rect[0]), list(rect[1]), float(rect[2])],
            "cells": filtered_cells,
            "orientation_angle": get_orientation_from_minAreaRect(rect),
        }
    }
    if aspect_ratio < cluster_validation.get("min_aspect_ratio", 0):
        return filtered_cells, clusters_info, None, "aspect_ratio_constraint_violated", 1
    if not validate_cluster_angle(rect, cluster_validation.get("angle")):
        return filtered_cells, clusters_info, None, "angle_constraint_violated", 1
    final_midline = create_final_midline(rect, filtered_cells)
    if final_midline["aspect_ratio"] < cluster_validation.get("final_min_aspect_ratio", 0):
        return filtered_cells, clusters_info, None, "final_aspect_ratio_violation", 1
    return filtered_cells, clusters_info, final_midline, None, 1


def assemble_midline_pca(mask, candidate_cells, cluster_validation, distance_threshold_factor=1.5, **kwargs):
    centroids = get_midline_cell_centroids(mask, candidate_cells)
    if len(centroids) < 3:
        return [], {}, None, "not_enough_candidates", 0
    try:
        pca = PCA(n_components=1)
        projected = pca.inverse_transform(pca.fit_transform(centroids))
        distances = np.sqrt(np.sum((centroids - projected) ** 2, axis=1))
        threshold = np.std(distances) * distance_threshold_factor
        filtered_cells = [candidate_cells[i] for i, d in enumerate(distances) if d <= threshold]
    except Exception:
        return [], {}, None, "pca_failed", 0
    if len(filtered_cells) < cluster_validation["min_size"]:
        return [], {}, None, "min_size_not_met", 1
    centroids_filtered = get_midline_cell_centroids(mask, filtered_cells)
    rect = _minarea_rect_from_centroids(centroids_filtered)
    width, height = rect[1]
    aspect_ratio = max(width, height) / min(width, height) if min(width, height) > 0 else 1.0
    clusters_info = {
        0: {
            "aspect_ratio": aspect_ratio,
            "size": len(filtered_cells),
            "bounding_rect": [list(rect[0]), list(rect[1]), float(rect[2])],
            "cells": filtered_cells,
            "orientation_angle": get_orientation_from_minAreaRect(rect),
        }
    }
    if aspect_ratio < cluster_validation.get("min_aspect_ratio", 0):
        return filtered_cells, clusters_info, None, "aspect_ratio_constraint_violated", 1
    if not validate_cluster_angle(rect, cluster_validation.get("angle")):
        return filtered_cells, clusters_info, None, "angle_constraint_violated", 1
    final_midline = create_final_midline(rect, filtered_cells)
    if final_midline["aspect_ratio"] < cluster_validation.get("final_min_aspect_ratio", 0):
        return filtered_cells, clusters_info, None, "final_aspect_ratio_violation", 1
    return filtered_cells, clusters_info, final_midline, None, 1


def assemble_midline_direction(mask, candidate_cells, cluster_validation, angle_threshold=30, distance_threshold=75, min_neighbors=3, **kwargs):
    centroids = get_midline_cell_centroids(mask, candidate_cells)
    if len(centroids) < min_neighbors + 1:
        return [], {}, None, "not_enough_candidates", 0
    try:
        ref_direction = math.radians(90)
        filtered_indices: List[int] = []
        for i, (x, y) in enumerate(centroids):
            aligned = 0
            for j, (x2, y2) in enumerate(centroids):
                if i == j:
                    continue
                dist = math.hypot(x2 - x, y2 - y)
                if dist >= distance_threshold:
                    continue
                angle = math.atan2(y2 - y, x2 - x)
                delta = min(abs((angle - ref_direction) % math.pi), math.pi - abs((angle - ref_direction) % math.pi))
                if delta < math.radians(angle_threshold):
                    aligned += 1
            if aligned >= min_neighbors:
                filtered_indices.append(i)
        filtered_cells = [candidate_cells[i] for i in filtered_indices]
    except Exception:
        return [], {}, None, "direction_failed", 0
    if len(filtered_cells) < cluster_validation["min_size"]:
        return [], {}, None, "min_size_not_met", 1
    centroids_filtered = get_midline_cell_centroids(mask, filtered_cells)
    rect = _minarea_rect_from_centroids(centroids_filtered)
    width, height = rect[1]
    aspect_ratio = max(width, height) / min(width, height) if min(width, height) > 0 else 1.0
    clusters_info = {
        0: {
            "aspect_ratio": aspect_ratio,
            "size": len(filtered_cells),
            "bounding_rect": [list(rect[0]), list(rect[1]), float(rect[2])],
            "cells": filtered_cells,
            "orientation_angle": get_orientation_from_minAreaRect(rect),
        }
    }
    if aspect_ratio < cluster_validation.get("min_aspect_ratio", 0):
        return filtered_cells, clusters_info, None, "aspect_ratio_constraint_violated", 1
    if not validate_cluster_angle(rect, cluster_validation.get("angle")):
        return filtered_cells, clusters_info, None, "angle_constraint_violated", 1
    final_midline = create_final_midline(rect, filtered_cells)
    if final_midline["aspect_ratio"] < cluster_validation.get("final_min_aspect_ratio", 0):
        return filtered_cells, clusters_info, None, "final_aspect_ratio_violation", 1
    return filtered_cells, clusters_info, final_midline, None, 1


def assemble_midline_window(mask, candidate_cells, cluster_validation, window_size=25, slope_range=(-0.5, 0.5), residual_threshold_factor=1.5, **kwargs):
    centroids = get_midline_cell_centroids(mask, candidate_cells)
    if len(centroids) < 3:
        return [], {}, None, "not_enough_candidates", 0
    try:
        sorted_indices = np.argsort(centroids[:, 0])
        sorted_centroids = centroids[sorted_indices]
        best_window_cells: List[int] = []
        best_window_size = 0
        step = max(1, window_size // 2)
        for i in range(0, len(sorted_centroids), step):
            window = sorted_centroids[i : i + window_size]
            if len(window) < 3:
                continue
            model = LinearRegression().fit(window[:, 0].reshape(-1, 1), window[:, 1])
            if not (slope_range[0] <= model.coef_[0] <= slope_range[1]):
                continue
            y_pred = model.predict(window[:, 0].reshape(-1, 1))
            residuals = np.abs(window[:, 1] - y_pred)
            threshold = np.std(residuals) * residual_threshold_factor if len(residuals) > 1 else residual_threshold_factor
            good_indices = [sorted_indices[i + idx] for idx in np.where(residuals < threshold)[0]]
            if len(good_indices) > best_window_size:
                best_window_cells = good_indices
                best_window_size = len(good_indices)
        filtered_cells = [candidate_cells[i] for i in best_window_cells]
    except Exception:
        return [], {}, None, "window_failed", 0
    if len(filtered_cells) < cluster_validation["min_size"]:
        return [], {}, None, "min_size_not_met", 1
    centroids_filtered = get_midline_cell_centroids(mask, filtered_cells)
    rect = _minarea_rect_from_centroids(centroids_filtered)
    width, height = rect[1]
    aspect_ratio = max(width, height) / min(width, height) if min(width, height) > 0 else 1.0
    clusters_info = {
        0: {
            "aspect_ratio": aspect_ratio,
            "size": len(filtered_cells),
            "bounding_rect": [list(rect[0]), list(rect[1]), float(rect[2])],
            "cells": filtered_cells,
            "orientation_angle": get_orientation_from_minAreaRect(rect),
        }
    }
    if aspect_ratio < cluster_validation.get("min_aspect_ratio", 0):
        return filtered_cells, clusters_info, None, "aspect_ratio_constraint_violated", 1
    if not validate_cluster_angle(rect, cluster_validation.get("angle")):
        return filtered_cells, clusters_info, None, "angle_constraint_violated", 1
    final_midline = create_final_midline(rect, filtered_cells)
    if final_midline["aspect_ratio"] < cluster_validation.get("final_min_aspect_ratio", 0):
        return filtered_cells, clusters_info, None, "final_aspect_ratio_violation", 1
    return filtered_cells, clusters_info, final_midline, None, 1


def assemble_midline_dbscan(mask, candidate_cells, dbscan_params, cluster_validation):
    centroids = get_midline_cell_centroids(mask, candidate_cells)
    if len(centroids) < dbscan_params["min_samples"]:
        return [], {}, None, "not_enough_candidates", 0
    clustering = DBSCAN(eps=dbscan_params["eps"], min_samples=dbscan_params["min_samples"]).fit(centroids)
    labels = clustering.labels_
    valid_idx = labels != -1
    if not np.any(valid_idx):
        return [], {}, None, "no_clusters", 0
    unique_labels = np.unique(labels[valid_idx])
    valid_clusters = [label for label in unique_labels if np.sum(labels == label) >= cluster_validation["min_size"]]
    if not valid_clusters:
        return [], {}, None, "no_qualifying_clusters", len(unique_labels)
    qualified_clusters = {}
    for label in valid_clusters:
        cluster_points = centroids[labels == label]
        rect = _minarea_rect_from_centroids(cluster_points)
        width, height = rect[1]
        aspect_ratio = max(width, height) / min(width, height) if min(width, height) > 0 else 1.0
        if aspect_ratio >= cluster_validation["min_aspect_ratio"] and validate_cluster_angle(rect, cluster_validation.get("angle")):
            qualified_clusters[label] = aspect_ratio
    if not qualified_clusters:
        return [], {}, None, "aspect_or_angle_filter", len(valid_clusters)
    all_clusters_info: Dict[int, Dict] = {}
    all_filtered_cells: List[int] = []
    for label in qualified_clusters.keys():
        cluster_points = centroids[labels == label]
        rect = _minarea_rect_from_centroids(cluster_points)
        cluster_cells = [cell for cell, lbl in zip(candidate_cells, labels) if lbl == label]
        all_filtered_cells.extend(cluster_cells)
        all_clusters_info[label] = {
            "aspect_ratio": qualified_clusters[label],
            "size": len(cluster_cells),
            "bounding_rect": [list(rect[0]), list(rect[1]), float(rect[2])],
            "cells": cluster_cells,
            "orientation_angle": get_orientation_from_minAreaRect(rect),
        }
    combined_points: List[List[float]] = []
    combined_cells: List[int] = []
    for label in qualified_clusters.keys():
        cluster_points = centroids[labels == label]
        combined_points.extend(cluster_points[:, [1, 0]])
        combined_cells.extend([cell for cell, lbl in zip(candidate_cells, labels) if lbl == label])
    combined_points = np.array(combined_points, dtype=np.float32)
    combined_rect = cv2.minAreaRect(combined_points)
    combined_width, combined_height = combined_rect[1]
    combined_minor = float(min(combined_width, combined_height))
    combined_major = float(max(combined_width, combined_height))
    combined_ar = combined_major / combined_minor if combined_minor > 0 else 1.0
    max_width = cluster_validation.get("max_width")
    width_violated = len(qualified_clusters) > 1 and max_width is not None and combined_minor > max_width
    ar_violated = combined_ar < cluster_validation.get("final_min_aspect_ratio", 0)
    if width_violated:
        return all_filtered_cells, all_clusters_info, None, "width_constraint_violated", len(qualified_clusters)
    if ar_violated:
        return all_filtered_cells, all_clusters_info, None, "final_aspect_ratio_violation", len(qualified_clusters)
    final_midline = create_final_midline(combined_rect, combined_cells)
    final_midline["num_clusters_combined"] = len(qualified_clusters)
    return all_filtered_cells, all_clusters_info, final_midline, None, len(qualified_clusters)

METHODS = {
    "DBSCAN": assemble_midline_dbscan,
    "Direction": assemble_midline_direction,
    "RANSAC": assemble_midline_ransac,
    "PCA": assemble_midline_pca,
    "Window": assemble_midline_window,
}


# ---------------------------------------------------------------------------
# Record + batch helpers
# ---------------------------------------------------------------------------

def make_record(frame_idx: int, mask: np.ndarray, candidate_cells: List[int], clusters_info: Dict, final_midline: Dict | None, failure_reason: str | None, num_clusters_seen: int) -> Dict:
    h, w = mask.shape[:2]
    record: Dict = {
        "frame": int(frame_idx),
        "success": final_midline is not None,
        "num_cell_candidates": int(len(candidate_cells)),
        "num_clusters": int(num_clusters_seen),
    }
    
    if final_midline:
        cx, cy = final_midline["center"]
        angle = final_midline["orientation_angle"]
        extended_endpoints = calculate_line_endpoints(cx, cy, angle, img_width=w - 1, img_height=h - 1)
        midpoint_x = (extended_endpoints[0][0] + extended_endpoints[1][0]) / 2.0
        midpoint_y = (extended_endpoints[0][1] + extended_endpoints[1][1]) / 2.0
        
        record.update(
            {
                "midline_ar": final_midline["aspect_ratio"],
                "midline_width": final_midline["minor_axis_length"],
                "extended_midline_angle": angle,
                "extended_midline_midpoint_x": midpoint_x,
                "extended_midline_midpoint_y": midpoint_y,
                "extended_endpoints": extended_endpoints,  # Store for visualization
                "failure_reason": None,
            }
        )
    else:
        record.update(
            {
                "midline_ar": None,
                "midline_width": None,
                "extended_midline_angle": None,
                "extended_midline_midpoint_x": None,
                "extended_midline_midpoint_y": None,
                "extended_endpoints": None,  # Store for visualization
                "failure_reason": failure_reason,
            }
        )
    return record


def run_method_on_stack(mask_stack: np.ndarray, method_name: str, candidate_criteria: Dict, midline_criteria: Dict) -> List[Dict]:
    if method_name not in METHODS:
        raise ValueError(f"Unknown method: {method_name}")
    assembler = METHODS[method_name]
    records: List[Dict] = []
    for idx, mask in enumerate(mask_stack):
        candidate_cells = get_candidate_midline_cells(mask, candidate_criteria)
        if method_name == "DBSCAN":
            filtered_cells, clusters_info, final_midline, fail_reason, num_clusters = assembler(
                mask,
                candidate_cells,
                midline_criteria["dbscan_params"],
                midline_criteria["cluster_validation"],
            )
        elif method_name == "Direction":
            params = midline_criteria.get("direction_params", {})
            filtered_cells, clusters_info, final_midline, fail_reason, num_clusters = assembler(
                mask,
                candidate_cells,
                midline_criteria["cluster_validation"],
                **params,
            )
        elif method_name == "RANSAC":
            params = midline_criteria.get("ransac_params", {})
            filtered_cells, clusters_info, final_midline, fail_reason, num_clusters = assembler(
                mask,
                candidate_cells,
                midline_criteria["cluster_validation"],
                **params,
            )
        elif method_name == "PCA":
            params = midline_criteria.get("pca_params", {})
            filtered_cells, clusters_info, final_midline, fail_reason, num_clusters = assembler(
                mask,
                candidate_cells,
                midline_criteria["cluster_validation"],
                **params,
            )
        elif method_name == "Window":
            params = midline_criteria.get("window_params", {})
            filtered_cells, clusters_info, final_midline, fail_reason, num_clusters = assembler(
                mask,
                candidate_cells,
                midline_criteria["cluster_validation"],
                **params,
            )
        else:
            filtered_cells, clusters_info, final_midline, fail_reason, num_clusters = assembler(
                mask,
                candidate_cells,
                midline_criteria["cluster_validation"],
            )
        record = make_record(idx, mask, filtered_cells, clusters_info, final_midline, fail_reason, num_clusters)
        records.append(record)
    return records


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def rect_points_from_cv(rect) -> List[List[float]]:
    pts = cv2.boxPoints(rect)
    return [[float(x), float(y)] for x, y in pts]

def draw_overlay(
    image: np.ndarray,
    pred_line: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None,
    candidate_centroids: Optional[np.ndarray] = None,
    midline_centroids: Optional[np.ndarray] = None,
    save_path: Optional[Path] = None,
    show: bool = False,
    title: Optional[str] = None,
    cluster_boxes: Optional[List[Dict]] = None,
    combined_box: Optional[Dict] = None,
    trim_box: Optional[Tuple[float, float, float, float]] = None,
    dpi: int = 150,
    figsize: Tuple[float, float] = (3.2, 3.2),
    vmax: float = 500.0,
    dot_size: float = 10.0,
    linewidth: float = 0.5,
):
    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(image, cmap="gray", vmin=0, vmax=vmax)
    if trim_box:
        y0, x0, y1, x1 = trim_box
        rect = Rectangle((x0, y0), x1 - x0 + 1, y1 - y0 + 1, fill=False, edgecolor="white", linewidth=linewidth, linestyle=":")
        ax.add_patch(rect)
    if candidate_centroids is not None and len(candidate_centroids) > 0:
        ax.scatter(candidate_centroids[:, 1], candidate_centroids[:, 0], c="white", s=dot_size, linewidths=0)
    if midline_centroids is not None and len(midline_centroids) > 0:
        ax.scatter(midline_centroids[:, 1], midline_centroids[:, 0], c="red", s=dot_size, linewidths=0)
    if cluster_boxes:
        for box in cluster_boxes:
            pts = np.array(box["points"], dtype=float)
            color = box.get("color", "red")
            linestyle = box.get("linestyle", "-")
            ax.add_patch(Polygon(pts[:, [0, 1]], fill=False, edgecolor=color, linewidth=linewidth, linestyle=linestyle))
    if combined_box:
        pts = np.array(combined_box["points"], dtype=float)
        color = combined_box.get("color", "red")
        linestyle = combined_box.get("linestyle", "-")
        ax.add_patch(Polygon(pts[:, [0, 1]], fill=False, edgecolor=color, linewidth=linewidth, linestyle=linestyle))
    if pred_line is not None:
        (x1, y1), (x2, y2) = pred_line
        ax.plot([x1, x2], [y1, y2], c="red", lw=linewidth, label="Pred")
    if title:
        ax.set_title(title)
    if pred_line:
        ax.legend()
    ax.axis("off")
    plt.tight_layout()
    if show:
        plt.show()
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Interpolation helpers
# ---------------------------------------------------------------------------

def circular_interpolate(t: float, t1: float, t2: float, a1: float, a2: float) -> float:
    theta1 = np.radians(a1 * 2)
    theta2 = np.radians(a2 * 2)
    z1 = np.exp(1j * theta1)
    z2 = np.exp(1j * theta2)
    weight = (t - t1) / (t2 - t1)
    z_interp = (1 - weight) * z1 + weight * z2
    theta_interp = np.angle(z_interp)
    if theta_interp < 0:
        theta_interp += 2 * np.pi
    angle_interp = math.degrees(theta_interp) / 2
    if angle_interp > 180:
        angle_interp = 180 - (angle_interp - 180)
    return angle_interp


def interpolate_with_gap(df, max_gap: int):
    """Interpolate midline frames within max_gap of successful detections on both sides."""
    if df.empty:
        return df
    
    result = df.sort_values("frame").reset_index(drop=True).copy()
    
    # Identify frames with successful detection
    detected_mask = result["success"].fillna(False).astype(bool)
    if detected_mask.sum() < 2:
        return result
    
    detected_frames = result.loc[detected_mask, "frame"].values
    anchor_x = result.loc[detected_mask, "midline_midpoint_x"].values
    anchor_y = result.loc[detected_mask, "midline_midpoint_y"].values
    anchor_angle = result.loc[detected_mask, "midline_angle"].values
    
    # Interpolate each missing frame that meets gap constraints
    for idx in result[~detected_mask].index:
        frame = result.loc[idx, "frame"]
        before = detected_frames[detected_frames < frame]
        after = detected_frames[detected_frames > frame]
        
        # Require detections on both sides
        if len(before) == 0 or len(after) == 0:
            continue
        
        gap_before = frame - before[-1]
        gap_after = after[0] - frame
        
        # Only interpolate if both gaps are within max_gap
        if gap_before <= max_gap and gap_after <= max_gap:
            # Linear interpolation for centroids
            result.loc[idx, "midline_midpoint_x"] = np.interp(frame, detected_frames, anchor_x)
            result.loc[idx, "midline_midpoint_y"] = np.interp(frame, detected_frames, anchor_y)
            
            # Circular interpolation for angle
            before_idx = len(before) - 1
            after_idx = len(before)
            result.loc[idx, "midline_angle"] = circular_interpolate(
                frame, before[-1], after[0], 
                anchor_angle[before_idx], anchor_angle[after_idx]
            )
    
    # Initialize pred_endpoints column
    result["pred_endpoints"] = None
    
    # Recalculate endpoints for all frames with valid interpolated data
    for idx, row in result.iterrows():
        angle = row.get("midline_angle")
        cx = row.get("midline_midpoint_x")
        cy = row.get("midline_midpoint_y")
        width = row.get("width")
        height = row.get("height")
        if any(val is None or (isinstance(val, float) and math.isnan(val)) for val in [angle, cx, cy, width, height]):
            continue
        endpoints = calculate_line_endpoints(cx, cy, angle, img_width=width, img_height=height)
        result.at[idx, "pred_endpoints"] = endpoints
    
    return result
