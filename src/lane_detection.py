
import argparse
from pathlib import Path

import cv2
import numpy as np


def detect_lanes(image):
    height, width = image.shape[:2]

    # Step 1: Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Step 2: Noise reduction
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Step 3: Edge detection
    edges = cv2.Canny(blurred, 50, 150)

    # Step 4: Region of interest
    roi = np.zeros_like(edges)

    polygon = np.array([[
        (int(width * 0.05), height - 1),
        (int(width * 0.45), int(height * 0.58)),
        (int(width * 0.55), int(height * 0.58)),
        (int(width * 0.95), height - 1)
    ]], dtype=np.int32)

    cv2.fillPoly(roi, polygon, 255)

    roi_edges = cv2.bitwise_and(edges, roi)

    # Step 5: Hough transform
    lines = cv2.HoughLinesP(
        roi_edges,
        rho=1,
        theta=np.pi / 180,
        threshold=40,
        minLineLength=35,
        maxLineGap=80
    )

    # Step 6: Generate a binary lane mask
    lane_mask = np.zeros_like(gray)
    detected_lines = 0

    
    if lines is not None:

        # Normalize HoughLinesP output to (N, 4)
        line_segments = np.asarray(lines).reshape(-1, 4)

        for x1, y1, x2, y2 in line_segments:

            x1, y1, x2, y2 = map(
                int, (x1, y1, x2, y2)
            )

            dx = x2 - x1
            dy = y2 - y1

            slope = (
                abs(dy / dx)
                if dx != 0
                else float("inf")
            )

            # Ignore nearly horizontal lines
            if slope < 0.4:
                continue

            cv2.line(
                lane_mask,
                (x1, y1),
                (x2, y2),
                255,
                5
            )

            detected_lines += 1

        # Step 7: Visualize detected lanes
        overlay = image.copy()
        overlay[lane_mask > 0] = (0, 255, 0)

        result = cv2.addWeighted(
            image, 0.5, overlay, 0.5, 0
        )

        return {
            "gray": gray,
            "edges": edges,
            "roi_edges": roi_edges,
            "lane_mask": lane_mask,
            "lane_overlay": result,
            "detected_lines": detected_lines
        }


def main():
    parser = argparse.ArgumentParser(
        description="Road Lane Detection Lab"
    )

    parser.add_argument(
        "image",
        help="Path to the input road image"
    )

    args = parser.parse_args()

    image = cv2.imread(args.image)

    if image is None:
        raise FileNotFoundError(
            f"Cannot read image: {args.image}"
        )

    results = detect_lanes(image)

    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True)

    files = {
        "gray.png": results["gray"],
        "edges.png": results["edges"],
        "roi_edges.png": results["roi_edges"],
        "lane_mask.png": results["lane_mask"],
        "lane_overlay.jpg": results["lane_overlay"]
    }

    for filename, data in files.items():
        path = output_dir / filename

        if not cv2.imwrite(str(path), data):
            raise OSError(f"Cannot save {path}")

    print("=" * 40)
    print("Road Lane Detection Completed")
    print(
        f"Detected line segments: "
        f"{results['detected_lines']}"
    )
    print(f"Results directory: {output_dir.resolve()}")
    print("=" * 40)


if __name__ == "__main__":
    main()
