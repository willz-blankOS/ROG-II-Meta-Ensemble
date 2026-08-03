from pathlib import Path

import polars as pl
import jax.numpy as jnp

def load_file(path: str | Path) -> pl.DataFrame:
    df = pl.read_csv(path)
    return df

def extract_features(raw_horizontal_df: pl.DataFrame, raw_vertical_df: pl.DataFrame):
    # Diff operations
    raw_horizontal_df = raw_horizontal_df.with_columns(
        pl.col("md").diff(1).alias("md_diff"),
        pl.col("x").diff(1).alias("x_diff"),
        pl.col("y").diff(1).alias("y_diff"),
        pl.col("z").diff(1).alias("z_diff"),
        pl.col("tvt_input").diff(1).alias("tvt_input_diff"),
        pl.col("tvt").diff(1).alias("tvt_diff")
    )
    
    # Compute inclination and azimuth feature
    raw_horizontal_df = raw_horizontal_df.with_columns(
        # Inclination
        (
            ((pl.col("x_diff").pow(2) + pl.col("y_diff").pow(2)).sqrt() 
             / (pl.col("x_diff").pow(2) + pl.col("y_diff").pow(2) 
                + pl.col("z_diff").pow(2)).sqrt()
            ).arccos()
        ).alias("inclination_rad"),
        # Azimuth
        (
            pl.arctan2(pl.col("y_diff"), pl.col("x_diff"))
        ).alias("azimuth_rad")
    )
    
    # Compute signed azimuth
    raw_horizontal_df = raw_horizontal_df.with_columns(
        
    )
    
    # Interpolate missing log gamma ray
    
    # Scale gamma rays
    raw_horizontal_df = raw_horizontal_df.with_colomms(
        (pl.col("gr") / 200).alias("gr_scaled")
    )
    
    # Calculate low rank approximation of vertical reference log gamma ray and tvt
    
    # Grab necessary features