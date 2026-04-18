"""
Tiling utility: splits large satellite images into 256x256 tiles
and stitches them back together after inference.
"""

import numpy as np
from typing import List, Tuple


def tile_image(image: np.ndarray, tile_size: int = 256, overlap: int = 32) -> Tuple[List[np.ndarray], List[Tuple]]:
    """
    Split an image into overlapping tiles.

    Args:
        image: numpy array (H, W) or (H, W, C)
        tile_size: size of each tile
        overlap: overlap between adjacent tiles (pixels)

    Returns:
        tiles: list of image tiles
        positions: list of (y_start, x_start, y_end, x_end) tuples
    """
    if image.ndim == 2:
        h, w = image.shape
    else:
        h, w = image.shape[:2]

    tiles = []
    positions = []
    stride = tile_size - overlap

    for y in range(0, h, stride):
        for x in range(0, w, stride):
            y_end = min(y + tile_size, h)
            x_end = min(x + tile_size, w)
            y_start = max(0, y_end - tile_size)
            x_start = max(0, x_end - tile_size)

            if image.ndim == 2:
                tile = image[y_start:y_end, x_start:x_end]
                # Pad if smaller than tile_size
                if tile.shape[0] < tile_size or tile.shape[1] < tile_size:
                    padded = np.zeros((tile_size, tile_size), dtype=image.dtype)
                    padded[:tile.shape[0], :tile.shape[1]] = tile
                    tile = padded
            else:
                tile = image[y_start:y_end, x_start:x_end, :]
                if tile.shape[0] < tile_size or tile.shape[1] < tile_size:
                    padded = np.zeros((tile_size, tile_size, image.shape[2]), dtype=image.dtype)
                    padded[:tile.shape[0], :tile.shape[1], :] = tile
                    tile = padded

            tiles.append(tile)
            positions.append((y_start, x_start, y_end, x_end))

    return tiles, positions


def stitch_tiles(tiles: List[np.ndarray], positions: List[Tuple], 
                 image_shape: Tuple, num_classes: int = 4) -> np.ndarray:
    """
    Stitch prediction tiles back into a full segmentation mask using
    weighted averaging to handle overlapping regions gracefully.

    Args:
        tiles: list of prediction arrays (tile_size, tile_size) with class indices
        positions: list of (y_start, x_start, y_end, x_end) from tile_image()
        image_shape: (H, W) of the original image
        num_classes: number of segmentation classes

    Returns:
        full_mask: (H, W) array with final class predictions
    """
    h, w = image_shape
    accumulator = np.zeros((h, w, num_classes), dtype=np.float32)
    count_map = np.zeros((h, w), dtype=np.float32)

    for tile, (y_start, x_start, y_end, x_end) in zip(tiles, positions):
        tile_h = y_end - y_start
        tile_w = x_end - x_start
        cropped = tile[:tile_h, :tile_w]

        # One-hot encode the class prediction for accumulation
        one_hot = np.eye(num_classes, dtype=np.float32)[cropped]
        accumulator[y_start:y_end, x_start:x_end] += one_hot
        count_map[y_start:y_end, x_start:x_end] += 1

    # Normalize by overlap count and take argmax
    count_map = np.maximum(count_map, 1)
    accumulator /= count_map[:, :, np.newaxis]
    full_mask = np.argmax(accumulator, axis=-1).astype(np.uint8)
    return full_mask
