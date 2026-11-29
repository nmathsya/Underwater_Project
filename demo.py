import time
import cv2
import matplotlib.pyplot as plt
import numpy as np


# --- HELPER: Calculate Quality Score (UCIQE) ---
def calculate_uciqe(img_bgr):
  img_lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
  L, A, B = cv2.split(img_lab)

  chroma = np.sqrt(np.square(A - 128.0) + np.square(B - 128.0))
  sigma_c = np.std(chroma)

  L_norm = L / 255.0
  con_l = np.percentile(L_norm, 99) - np.percentile(L_norm, 1)

  saturation = chroma / (L + 1e-6)
  mu_s = np.mean(saturation)

  uciqe = 0.4680 * sigma_c + 0.2745 * con_l + 0.2576 * mu_s
  return round(uciqe, 4)


# --- STEP 1: COLOUR CORRECTION ---
def color_correction(img_bgr):
  b, g, r = cv2.split(img_bgr.astype(np.float32))
  avg_b, avg_g, avg_r = np.mean(b), np.mean(g), np.mean(r)
  avg_gray = (avg_b + avg_g + avg_r) / 3.0

  b = np.clip(b * (avg_gray / (avg_b + 1e-6)), 0, 255)
  g = np.clip(g * (avg_gray / (avg_g + 1e-6)), 0, 255)
  r = np.clip(r * (avg_gray / (avg_r + 1e-6)), 0, 255)
  return cv2.merge([b, g, r]).astype(np.uint8)


# --- STEP 2: CLAHE CONTRAST ENHANCEMENT ---
def apply_clahe(img_bgr, clip_limit=2.0):
  lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
  l, a, b = cv2.split(lab)
  clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
  l_enhanced = clahe.apply(l)
  merged_lab = cv2.merge([l_enhanced, a, b])
  return cv2.cvtColor(merged_lab, cv2.COLOR_LAB2BGR)


# --- STEP 3 (OPTIONAL): GAMMA CORRECTION ---
def apply_gamma(img_bgr, gamma=0.85):
  inv_gamma = 1.0 / gamma
  table = np.array(
      [((i / 255.0) ** inv_gamma) * 255 for i in range(256)]
  ).astype("uint8")
  return cv2.LUT(img_bgr, table)


# --- STEP 4 (OPTIONAL): MILD SHARPENING ---
def apply_sharpening(img_bgr, strength_k=0.3):
  blurred = cv2.GaussianBlur(img_bgr, (0, 0), 3)
  return cv2.addWeighted(img_bgr, 1.0 + strength_k, blurred, -strength_k, 0)


# ================= MAIN PIPELINE =================
def run_demo(image_path, use_gamma=False, use_sharpen=False):
  start_time = time.time()

  original = cv2.imread(image_path)
  if original is None:
    print(f"Error: Could not find {image_path}")
    return

  # Step 1 & Step 2
  step1_color = color_correction(original)
  step2_clahe = apply_clahe(step1_color, clip_limit=2.0)

  # Optional Steps
  final_output = step2_clahe.copy()
  if use_gamma:
    final_output = apply_gamma(final_output, gamma=0.85)
  if use_sharpen:
    final_output = apply_sharpening(final_output, strength_k=0.3)

  elapsed_time = round(time.time() - start_time, 4)

  score_before = calculate_uciqe(original)
  score_after = calculate_uciqe(final_output)

  print("\n" + "=" * 45)
  print(f"RESULTS FOR: {image_path}")
  print(f"Processing Time : {elapsed_time} seconds")
  print(f"UCIQE (Before)  : {score_before}")
  print(f"UCIQE (After)   : {score_after}  (Higher = Better)")
  print("=" * 45 + "\n")

  cv2.imwrite("enhanced_output.png", final_output)

  orig_rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
  out_rgb = cv2.cvtColor(final_output, cv2.COLOR_BGR2RGB)

  plt.figure(figsize=(12, 6))
  plt.subplot(1, 2, 1)
  plt.imshow(orig_rgb)
  plt.title(f"Original Image\nUCIQE: {score_before}")
  plt.axis("off")

  plt.subplot(1, 2, 2)
  plt.imshow(out_rgb)
  plt.title(f"Enhanced Image ({elapsed_time}s)\nUCIQE: {score_after}")
  plt.axis("off")

  plt.tight_layout()
  plt.show()


if __name__ == "__main__":
  run_demo("underwater_test_1.png", use_gamma=False, use_sharpen=True)