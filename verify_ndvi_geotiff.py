
import rasterio
import numpy as np
import os

# GeoTIFF file path
project_dir = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

tif_path = os.path.join(
    project_dir,
    "data",
    "ndvi_aspari_2025.tif"
)

# Open and inspect the raster
with rasterio.open(tif_path) as src:

    print("NDVI GeoTIFF Verification")
    print("-------------------------")

    print("CRS:", src.crs)
    print("Width:", src.width, "pixels")
    print("Height:", src.height, "pixels")
    print("Number of bands:", src.count)
    print("Resolution:", src.res)
    print("Bounds:", src.bounds)
    print("NoData value:", src.nodata)

    # Read NDVI band
    ndvi = src.read(1, masked=True)

    valid_pixels = ndvi.compressed()

    print("\nNDVI Statistics")
    print("-------------------------")

    if valid_pixels.size > 0:
        print("Valid pixels:", valid_pixels.size)
        print("Minimum NDVI:", np.min(valid_pixels))
        print("Maximum NDVI:", np.max(valid_pixels))
        print("Mean NDVI:", np.mean(valid_pixels))
    else:
        print("No valid NDVI pixels found!")

print("\nGeoTIFF verification completed!")
