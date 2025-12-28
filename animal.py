import cv2
import numpy as np
import random
from ultralytics import YOLO

# -----------------------------
# Load YOLOv8 model
# -----------------------------
model = YOLO("yolov8n.pt")  # small & fast

# -----------------------------
# Utility functions
# -----------------------------
def get_relative_size(box, img_area):
    x1, y1, x2, y2 = box
    area = (x2 - x1) * (y2 - y1)
    return area / img_area

def posture_score(box):
    x1, y1, x2, y2 = box
    w = x2 - x1
    h = y2 - y1
    ratio = h / (w + 1e-6)

    if ratio > 1.3:
        return 0.9   # standing / jumping
    elif ratio > 0.8:
        return 0.6   # sitting
    else:
        return 0.3   # lying

def mood_score():
    # Placeholder (randomized for now)
    return random.uniform(0.4, 1.0)

def interaction_score(box, others):
    x1, y1, x2, y2 = box
    cx, cy = (x1+x2)//2, (y1+y2)//2

    score = 0
    for ob in others:
        ox1, oy1, ox2, oy2 = ob
        ocx, ocy = (ox1+ox2)//2, (oy1+oy2)//2
        dist = np.hypot(cx-ocx, cy-ocy)
        if dist < 150:
            score += 0.5
    return min(score, 1.0)

def emoji_from_score(score):
    if score >= 8:
        return "🤪🔥"
    elif score >= 6:
        return "😊🐾"
    elif score >= 4:
        return "😐"
    else:
        return "😴"

# -----------------------------
# Main pipeline
# -----------------------------
def analyze_image(image_path, save_path="output.jpg"):
    img = cv2.imread(image_path)
    h, w, _ = img.shape
    img_area = h * w

    results = model(img)[0]

    animals = []
    for box, cls in zip(results.boxes.xyxy, results.boxes.cls):
        label = model.names[int(cls)]
        if label in ["dog", "cat", "horse", "cow", "sheep", "bird"]:
            animals.append((label, box.cpu().numpy().astype(int)))

    fun_results = []

    for i, (label, box) in enumerate(animals):
        size = get_relative_size(box, img_area)
        size_score = 1 - size if size < 0.4 else 0.4

        p_score = posture_score(box)
        m_score = mood_score()
        i_score = interaction_score(box, [b for _, b in animals if not np.array_equal(b, box)])
        randomness = random.uniform(0, 0.5)

        fun_score = (
            size_score * 0.15 +
            p_score * 0.25 +
            m_score * 0.30 +
            i_score * 0.20 +
            randomness * 0.10
        ) * 10

        fun_score = round(min(max(fun_score, 1), 10), 1)

        fun_results.append((label, box, fun_score))

    # -----------------------------
    # Visualization
    # -----------------------------
    top_animal = max(fun_results, key=lambda x: x[2]) if fun_results else None

    for label, box, score in fun_results:
        x1, y1, x2, y2 = box
        color = (0, 255, 0) if top_animal and box.tolist() == top_animal[1].tolist() else (255, 0, 0)

        cv2.rectangle(img, (x1,y1), (x2,y2), color, 2)
        text = f"{label} | Fun: {score} {emoji_from_score(score)}"
        cv2.putText(img, text, (x1, y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    cv2.imwrite(save_path, img)
    print(f"Saved annotated image to {save_path}")

    image_fun_score = round(np.mean([s for _,_,s in fun_results]), 2) if fun_results else 0

    return {
        "image_fun_score": image_fun_score,
        "animals": fun_results
    }

# -----------------------------
# Run
# -----------------------------
if __name__ == "__main__":
    result = analyze_image(r"C:\Users\ayush\OneDrive\Scans\Documents\MYCAT.JPG")

    print(result)
