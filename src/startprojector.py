#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


class Config:
    """Read and validate projector settings (JSON)."""

    def __init__(self, filename):
        """Load all settings so we only read from disk once"""

        with open(filename) as file:
            self.__settings = json.load(file)

        self.__validate()

    def get(self, name, default=None):
        """Return the requested config value"""
        value = self.__settings.get(name, default)
        return tuple(value) if isinstance(value, list) else value

    def __validate(self):
        """Validate general configuration settings"""

        if not isinstance(self.__settings, dict):
            raise ValueError("Invalid configuration file/format")

        #projector resolution
        resolution = self.get("projector_resolution_px")
        if not isinstance(resolution, tuple) or len(resolution) != 2:
            raise ValueError("Invalid configuration setting: projector_resolution_px")
        for dimension in resolution:
            if type(dimension) is not int or dimension <= 0:
                raise ValueError("Invalid configuration setting: projector_resolution_px")

        #other positive numerical settings
        for key in ("lens_distance_cm", "single_projection_width_cm", "gamma"):
            value = self.get(key)
            if type(value) not in (int, float) or not np.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid configuration setting: {key}")

        #physical projection overlap
        if self.get("lens_distance_cm") >= self.get("single_projection_width_cm"):
            raise ValueError("Invalid overlap, check settings: single_projection_width_cm, lens_distance_cm")
            
        #default projector side
        if self.get("default_side") not in ("left", "right"):
            raise ValueError("Invalid configuration setting: default_side")


class Projector:
    """Prepare and display one side of a stitched image."""

    def __init__(self, config):
        self.__config = config

    def prepare_image(self, filename, side, blend=True):
        """Crop the shared image and apply a brightness mask."""

        #input validation
        if side not in ("left", "right"):
            raise ValueError("Invalid projector side specified")
        if type(blend) is not bool:
            raise ValueError("Invalid blend argument")
        image = cv2.imread(str(filename))
        if image is None:
            raise ValueError(f"Cannot read image: {filename}")

        #get settings from Config class (loaded from json file)
        projector_width_px, projector_height_px = self.__config.get("projector_resolution_px")
        lens_distance_cm = self.__config.get("lens_distance_cm")
        single_projection_width_cm = self.__config.get("single_projection_width_cm")
        gamma = self.__config.get("gamma")

        #calculate physical overlap between the two projected images
        overlap_cm = single_projection_width_cm - lens_distance_cm

        #convert physical overlap to pixels
        pixels_per_cm = projector_width_px / single_projection_width_cm
        overlap_px = round(overlap_cm * pixels_per_cm)
        #require at least 2 pixels of overlap (guard against some edge case bugs)
        if not 2 <= overlap_px < projector_width_px:
            raise ValueError("Invalid overlap in pixels")

        #calculate combined image width in pixels
        combined_width_px = 2 * projector_width_px - overlap_px

        #resize the input image to fit the combined projector output, while preserving aspect ratio
        h, w = image.shape[:2]
        scale = min(combined_width_px / w, projector_height_px / h)
        transform = np.float32([[scale, 0, (combined_width_px - w * scale) / 2],
                                [0, scale, (projector_height_px - h * scale) / 2]])
        image = cv2.warpAffine(image, transform, (combined_width_px, projector_height_px))

        #horizontally crop image for the selected projector (left or right) and identify overlap region
        if side == "left":
            image = image[:, :projector_width_px].copy()
            overlap_region = image[:, -overlap_px:]
        else:
            image = image[:, projector_width_px - overlap_px:].copy()
            overlap_region = image[:, :overlap_px]

        #apply brightness blending
        if blend:
            brightness_mask = np.linspace(1, 0, overlap_px, dtype=np.float32)
            if side == "right":
                brightness_mask = brightness_mask[::-1]

            #apply gamma correction to compensate for nonlinear brightness of the projectors (RGB 127-128 is not necessarily 50% brightness, etc)
            brightness_mask = brightness_mask ** (1 / gamma)

            #apply brightness mask to all colour channels
            overlap_region[:] = np.rint(overlap_region * brightness_mask[None, :, None])
        
        return image

    def display_image(self, filename, side, blend=True):
        """Display the image until a key is pressed."""
        image = self.prepare_image(filename, side, blend)

        try:
            cv2.namedWindow("Projector", cv2.WINDOW_NORMAL | cv2.WINDOW_FREERATIO)
            cv2.setWindowProperty("Projector", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            cv2.imshow("Projector", image)
            cv2.waitKey(0)
        finally:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Two-projector image stitching")
    sides = parser.add_mutually_exclusive_group()
    sides.add_argument("-left", dest="side", action="store_const", const="left")
    sides.add_argument("-right", dest="side", action="store_const", const="right")
    parser.add_argument("image", nargs="?", default=folder / "grid.png")
    parser.add_argument("--no-blend", action="store_true", help="Disable blending for manual projector alignment")
    args = parser.parse_args()

    config = Config(folder / "config.json")
    if args.side is None:
        args.side = config.get("default_side")

    Projector(config).display_image(args.image, args.side, not args.no_blend)
