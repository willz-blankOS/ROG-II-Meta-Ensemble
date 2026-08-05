import gc
import argparse
from typing import Tuple, List, Dict
from pathlib import Path

import polars as pl
import numpy as np
from rtree import index
from pykrige.ok import OrdinaryKriging

import jax
import jax.numpy as jnp

import pywt

def define_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", "-d", type=str, required=True, help="Path to the directory containing well data")
    parser.add_argument("--target-dir", "-t", type=str, required=True, help="Path to the directory containing well data")
    return parser.parse_args()

def load_file(dir_path: str | Path) -> Tuple[Dict[str, pl.DataFrame], Dict[str, pl.DataFrame]]:
    horizontal_well_paths = Path(dir_path).glob("*__horizontal_well.csv")
    vertical_well_paths = Path(dir_path).glob("*__typewell.csv")
    
    # Extract all names of horizontal and vertical well files
    horizontal_well_names = [hwp.name[:8] for hwp in horizontal_well_paths]
    vertical_well_names = [vwp.name[:8] for vwp in vertical_well_paths]
    
    horizontal_wells = []
    for hwp in Path(dir_path).glob("*__horizontal_well.csv"):
        hwell = pl.scan_csv(hwp, with_column_names=(lambda names: [name.lower() for name in names]))
        horizontal_wells.append(hwell)
    
    vertical_wells = []
    for vwp in Path(dir_path).glob("*__typewell.csv"):
        vwell = pl.scan_csv(vwp, with_column_names=(lambda names: [name.lower() for name in names]))
        vertical_wells.append(vwell)

    # Add well ids to dataframes
    horizontal_wells = dict(zip(horizontal_well_names, horizontal_wells))
    vertical_wells = dict(zip(vertical_well_names, vertical_wells))

    return horizontal_wells, vertical_wells

def _compute_gr_wavelet_levels(vertical_wells: Dict[str, pl.LazyFrame], wavelet: str = "haar", level: int = 3) -> Dict[str, pl.DataFrame]:
    gr_well_wavelets = {}
    
    for well_id in vertical_wells.keys():
        df = vertical_wells[well_id]
        
        df = df.select("gr").collect().to_numpy()
        
        coeffs = pywt.wavedec(df.flatten(), wavelet, level=level)
        for i, coeff in enumerate(coeffs):
            stats = [
                np.mean(coeff),
                np.std(coeff),
                np.min(coeff),
                np.max(coeff),
                coeff**2 / coeff.shape[0]
            ]
            if i == 0:
                gr_well_wavelets[well_id] = pl.DataFrame(
                    {"global": stats}, schema_overrides={"global": pl.Array(pl.Float64)}
                )
            else:
                gr_well_wavelets[well_id] = gr_well_wavelets[well_id].with_columns(
                    pl.DataFrame({f"level{i}": stats}, schema_overrides={f"level{i}": pl.Array(pl.Float64)})
                )

    return gr_well_wavelets

def _compute_dipping_coeffs(horizontal_wells: Dict[str, pl.LazyFrame], window: int) -> pl.DataFrame:
    def compute_coeffs(carry, inputs):
        diffs, tvt_target = carry
        
        diffs_window = jax.lax.dynamic_slice(diffs, (inputs,0), (window,2))
        tvt_target_window = jax.lax.dynamic_slice(tvt_target, (inputs,), (window,))
        
        (dip_x, dip_y), _, _, _ = jnp.linalg.lstsq(
            diffs_window, tvt_target_window, rcond=None
        )
        return (diffs, tvt_target), jnp.stack((dip_x, dip_y))
    
    for well_id in horizontal_wells.keys():
        df = horizontal_wells[well_id]
        
        # Extract x and y differences and colomn stack
        diffs = jnp.asarray(df.select("x_diff", "y_diff").collect().to_jax(), dtype=jnp.float32)
        tvt_target = jnp.asarray(df.select("tvt_diff").collect().to_jax().flatten(), dtype=jnp.float32)
        
        start_indices = jnp.arange(0, diffs.shape[0] - window + 1)
        _, dipping_coeffs = jax.lax.scan(compute_coeffs, (diffs, tvt_target), start_indices)
        
        # Pad dipping_coeffs with NaN values to match the original DataFrame length
        dipping_coeffs = jnp.pad(dipping_coeffs, ((window - 1, 0), (0, 0)), constant_values=jnp.nan)
    
        df = df.with_columns(
            pl.Series("dip_x", np.asarray(dipping_coeffs[:, 0])),
            pl.Series("dip_y", np.asarray(dipping_coeffs[:, 1]))
        )
        
        horizontal_wells[well_id] = df.lazy()

    return horizontal_wells
    
def _compute_kriging_interpolation(
    horizontal_wells: Dict[str, pl.LazyFrame], 
    bbox_dict: Dict[str, Tuple[float, float, float, float]]
) -> Dict[str, pl.LazyFrame]:
    p = index.Property()
    idx = index.Index(properties=p)
    well_id_map: dict[int, str] = {}
    
    for i, (well_id, bbox) in enumerate(bbox_dict.items()):
        idx.insert(i, bbox)
        well_id_map[i] = well_id
        
    for well_id in horizontal_wells.keys():
        df = horizontal_wells[well_id]
        
        # Get the bounding box of the current well
        target_bbox = bbox_dict[well_id]
        
        # Query the R-tree index for nearby wells
        nearby_well_indices = list(idx.nearest(target_bbox, num_results=4))
        nearby_well_ids = [well_id_map[i] for i in nearby_well_indices if well_id_map[i] != well_id]
        nearby_well_ids = nearby_well_ids[:3]  # Limit to 3 nearest wells
        
        nearby_well_x = np.array([])
        nearby_well_y = np.array([])
        nearby_well_tvt = np.array([])
        
        for nearby_well_id in nearby_well_ids:
            nearby_df = horizontal_wells[nearby_well_id]
            # Gather coordinates and tvt values from well
            x = nearby_df.select("x").collect().to_numpy().flatten()
            y = nearby_df.select("y").collect().to_numpy().flatten()
            tvt = nearby_df.select("tvt").collect().to_numpy().flatten()
            
            nearby_well_x = np.concatenate([nearby_well_x, x])
            nearby_well_y = np.concatenate([nearby_well_y, y])
            nearby_well_tvt = np.concatenate([nearby_well_tvt, tvt])

        OK = OrdinaryKriging(
            nearby_well_x,
            nearby_well_y,
            nearby_well_tvt,
            variogram_model="spherical",
        )

        target_trajectory = df.select("x", "y").collect().to_numpy()
        tvt_pred, tvt_pred_var = OK.execute(
            "points", target_trajectory[:, 0], target_trajectory[:, 1],
            backend="loop", n_closest_points=64
        )

        df = df.with_columns(
            pl.Series("tvt_kriged", tvt_pred),
            pl.Series("tvt_kriged_var", tvt_pred_var)
        )
        
        horizontal_wells[well_id] = df.lazy()
    
    return horizontal_wells

def extract_features(
    raw_horizontal_wells: Dict[str, pl.LazyFrame], 
    raw_vertical_wells: Dict[str, pl.LazyFrame], 
) -> Tuple[Dict[str, pl.LazyFrame], Dict[str, pl.LazyFrame], Dict[str, pl.DataFrame]]:
    bbox_dict: Dict[str, Tuple[float, float, float, float]] = {}
    
    print("Extracting features from horizontal wells...")
    for well_id in raw_horizontal_wells.keys():
        df = raw_horizontal_wells[well_id]
        
        # Cast operations
        df = df.with_columns(
            pl.col("md").cast(pl.Float64).alias("md"),
            pl.col("x").cast(pl.Float64).alias("x"),
            pl.col("y").cast(pl.Float64).alias("y"),
            pl.col("z").cast(pl.Float64).alias("z"),
            pl.col("tvt_input").cast(pl.Float64).alias("tvt_input"),
            pl.col("tvt").cast(pl.Float64).alias("tvt"),
            pl.col("gr").cast(pl.Float64).alias("gr")
        )
        
        # Diff operations
        df = df.with_columns(
            pl.col("md").diff(1).cast(pl.Float64).alias("md_diff"),
            pl.col("x").diff(1).cast(pl.Float64).alias("x_diff"),
            pl.col("y").diff(1).cast(pl.Float64).alias("y_diff"),
            pl.col("z").diff(1).cast(pl.Float64).alias("z_diff"),
            pl.col("tvt_input").cast(pl.Float64).diff(1).alias("tvt_input_diff"),
            pl.col("tvt").cast(pl.Float64).diff(1).alias("tvt_diff")
        )
        
        # Compute inclination and azimuth feature
        df = df.with_columns(
            # Inclination
            (
                ((pl.col("x_diff").pow(2) + pl.col("y_diff").pow(2)).sqrt() 
                / (pl.col("x_diff").pow(2) + pl.col("y_diff").pow(2) + pl.col("z_diff").pow(2)).sqrt()
                ).arccos()
            ).alias("inclination_rad"),
            # Azimuth
            (
                pl.arctan2(pl.col("y_diff"), pl.col("x_diff"))
            ).alias("azimuth_rad")
        )
        
        # Compute signed azimuth
        df = df.with_columns(
            pl.when(pl.col("azimuth_rad") < 0)
            .then(pl.col("azimuth_rad") + 2 * jnp.pi)
            .otherwise(pl.col("azimuth_rad"))
            .alias("signed_azimuth_rad")
        )
        
        # Interpolate missing log gamma ray
        df = df.with_columns(
            pl.col("gr").interpolate().alias("gr_interpolated")
        )
        
        # Scale gamma rays
        df = df.with_columns(
            (pl.col("gr_interpolated") / 200).alias("gr_scaled")
        )
        
        raw_horizontal_wells[well_id] = df.lazy()
        
        x_np = df.select("x").collect().to_numpy().flatten()
        y_np = df.select("y").collect().to_numpy().flatten()
        bbox_dict[well_id] = (x_np.min(), y_np.min(), x_np.max(), y_np.max())
            
    # Compute dipping coefficients
    print("Computing dipping coefficients for horizontal wells...")
    raw_horizontal_wells = _compute_dipping_coeffs(raw_horizontal_wells, window=5)
    
    # Compute kriging interpolation for tvt values
    print("Computing kriging interpolation for horizontal wells...")
    raw_horizontal_wells = _compute_kriging_interpolation(raw_horizontal_wells, bbox_dict)
    
    # Compute wavelet features of vertical reference log gamma ray
    print("Computing wavelet features for vertical wells...")
    wavelet_features = _compute_gr_wavelet_levels(raw_vertical_wells, wavelet="", level=3)
    
    print("Feature extraction completed.")
    return raw_horizontal_wells, raw_vertical_wells, wavelet_features

if __name__ == "__main__":
    args = define_args()
    dir_path = args.dir
    target_dir_path = args.target_dir
    
    horizontal_wells, vertical_wells = load_file(dir_path)
    
    horizontal_wells, vertical_wells, wavelet_features = extract_features(horizontal_wells, vertical_wells)
    
    # Check if the target directory exists, if not create it
    Path(target_dir_path).mkdir(parents=True, exist_ok=True)
    
    # Save the processed data to disk
    for well_id, df in horizontal_wells.items():
        df.collect().write_csv(f"{target_dir_path}/{well_id}__horizontal_well_processed.csv")
    
    for well_id, df in vertical_wells.items():
        df.collect().write_csv(f"{target_dir_path}/{well_id}__typewell_processed.csv")
    
    for well_id, df in wavelet_features.items():
        df.write_csv(f"{target_dir_path}/{well_id}__wavelet_features.csv")
