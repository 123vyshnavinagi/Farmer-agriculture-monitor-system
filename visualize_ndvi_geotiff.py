
import rasterio
import matplotlib.pyplot as plt
import os

# Project paths
project_dir = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

tif_path = os.path.join(
    project_dir,
    "data",
    "ndvi_aspari_2025.tif"
)

output_path = os.path.join(
    project_dir,
    "data",
    "ndvi_aspari_2025_preview.png"
)

# Read GeoTIFF
with rasterio.open(tif_path) as src:

    ndvi = src.read(1, masked=True)

# Create NDVI visualization
plt.figure(figsize=(10, 8))

image = plt.imshow(
    ndvi,
    cmap="RdYlGn",
    vmin=-1,
    vmax=1
)

plt.colorbar(
    image,
    label="NDVI Value"
)

plt.title(
    "Aspari Mandal - Sentinel-2 NDVI (June–October 2025)"
)

plt.axis("off")
plt.tight_layout()

# Save preview
plt.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("NDVI preview generated successfully!")
print("Saved at:", output_path)
