import os
import colorsys
import pandas as pd
import numpy as np
from PIL import Image
from skimage import filters
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# -----------------------------
# Load dataset
# -----------------------------
csv_path = r"D:\CSR_Coverpages_Extracted\financial_services_white.csv"
df = pd.read_csv(csv_path)

# -----------------------------
# Ensure columns exist
# -----------------------------
object_cols = ["dominant_color", "color_2", "color_3"]
numeric_cols = [
    "text_density",
    "whitespace",
    "visual_complexity",
    "colorfulness"
]

for col in object_cols:
    df[col] = df.get(col, pd.Series(
        index=df.index, dtype="object")).astype("object")

for col in numeric_cols:
    df[col] = pd.to_numeric(df.get(col, np.nan), errors="coerce")

# -----------------------------
# Improved RGB to color name
# White is allowed as dominant color
# because analysis is for full cover page
# -----------------------------


def rgb_to_color_name(r, g, b):
    r_n, g_n, b_n = r / 255.0, g / 255.0, b / 255.0
    h, s, v = colorsys.rgb_to_hsv(r_n, g_n, b_n)

    if v >= 0.92 and s <= 0.12:
        return "white"
    if v <= 0.18:
        return "black"
    if s <= 0.15:
        return "gray"

    hue = h * 360

    if 0 <= hue < 15 or 345 <= hue <= 360:
        return "red"
    if 15 <= hue < 40:
        return "orange"
    if 40 <= hue < 70:
        return "yellow"
    if 70 <= hue < 170:
        return "green"
    if 170 <= hue < 260:
        return "blue"
    if 260 <= hue < 345:
        return "purple"

    return "other"

# -----------------------------
# Colorfulness metric
# -----------------------------


def compute_colorfulness(img_array):
    img_array = img_array.astype("float")
    r, g, b = img_array[:, :, 0], img_array[:, :, 1], img_array[:, :, 2]

    rg = np.abs(r - g)
    yb = np.abs(0.5 * (r + g) - b)

    std_rg = np.std(rg)
    std_yb = np.std(yb)
    mean_rg = np.mean(rg)
    mean_yb = np.mean(yb)

    return float(
        np.sqrt(std_rg ** 2 + std_yb ** 2)
        + 0.3 * np.sqrt(mean_rg ** 2 + mean_yb ** 2)
    )

# -----------------------------
# Feature extraction
# Full cover page color analysis
# White is included in clustering
# -----------------------------


def extract_features(image_path):
    try:
        if pd.isna(image_path) or not os.path.exists(image_path):
            return None, None, None, None, None, None, None

        img = Image.open(image_path).convert("RGB")
        img = img.resize((200, 200))
        img_array = np.array(img)

        # Grayscale
        gray = np.mean(img_array, axis=2)

        # Whitespace = proportion of very bright pixels
        white_mask = np.all(img_array > 240, axis=2)
        whitespace = np.sum(white_mask) / white_mask.size

        # Use ALL pixels for dominant color
        pixels = img_array.reshape(-1, 3)

        # KMeans color extraction from full cover page
        n_clusters = min(5, len(pixels))
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        kmeans.fit(pixels)

        centers = kmeans.cluster_centers_.astype(int)
        labels, counts = np.unique(kmeans.labels_, return_counts=True)

        sorted_idx = np.argsort(-counts)
        colors = centers[sorted_idx]

        color_names = [rgb_to_color_name(c[0], c[1], c[2]) for c in colors]

        # Remove duplicates while keeping order
        unique_colors = []
        for c in color_names:
            if c not in unique_colors:
                unique_colors.append(c)

        dominant = unique_colors[0] if len(unique_colors) > 0 else None
        color2 = unique_colors[1] if len(unique_colors) > 1 else None
        color3 = unique_colors[2] if len(unique_colors) > 2 else None

        # Text density
        edges = filters.sobel(gray)
        text_density = np.sum(edges > 0.1) / edges.size

        # Visual complexity
        visual_complexity = np.var(gray)

        # Colorfulness
        colorfulness = compute_colorfulness(img_array)

        return (
            dominant,
            color2,
            color3,
            float(text_density),
            float(whitespace),
            float(visual_complexity),
            float(colorfulness),
        )

    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return None, None, None, None, None, None, None


# -----------------------------
# Process all rows
# -----------------------------
for i, row in df.iterrows():
    path = row["image_path"]

    dominant, color2, color3, text_density, whitespace, visual_complexity, colorfulness = extract_features(
        path)

    df.loc[i, "dominant_color"] = dominant
    df.loc[i, "color_2"] = color2
    df.loc[i, "color_3"] = color3
    df.loc[i, "text_density"] = text_density
    df.loc[i, "whitespace"] = whitespace
    df.loc[i, "visual_complexity"] = visual_complexity
    df.loc[i, "colorfulness"] = colorfulness

# -----------------------------
# Clustering
# -----------------------------
feature_cols = [
    "text_density",
    "whitespace",
    "visual_complexity",
    "colorfulness"
]

features = df[feature_cols].copy()
valid_index = features.dropna().index
features_clean = features.loc[valid_index]

df["cluster"] = pd.NA

if len(features_clean) > 0:
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features_clean)

    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(scaled_features)

    df.loc[valid_index, "cluster"] = clusters

# -----------------------------
# Save back to same CSV
# -----------------------------
df.to_csv(csv_path, index=False)

print(f"Feature extraction and clustering completed. CSV updated: {csv_path}")
print("\nDominant color counts:")
print(df["dominant_color"].value_counts(dropna=False))
print("\nCluster counts:")
print(df["cluster"].value_counts(dropna=False))
