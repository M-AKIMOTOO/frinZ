#![allow(dead_code)]
#![allow(clippy::too_many_arguments)]

// Plot utilities for frinZ:
// - delay/rate/frequency planes and diagnostics
// - UV-related plots
// - multi-sideband summary plot (merged from former plot_msb.rs)
use crate::args::Args;
use crate::npy_output::{npz_sidecar_path, write_named_real_1d_npz, NamedNpz, NpyMeta};
use crate::output::{generate_output_names, insert_product_before_processing_suffixes};
use crate::plot_bitmap::PlotBitmap;
use crate::png_compress::CompressQuality;
use crate::processing::ProcessResult;
use crate::utils::safe_arg;
use chrono::{DateTime, TimeZone, Utc};
use ndarray::{Array2, ArrayBase, Data, Ix2};
use num_complex::Complex;
use plotters::backend::RGBPixel;
use plotters::coord::Shift;
use plotters::prelude::*;
use plotters::style::colors::colormaps::ViridisRGB;
use plotters::style::text_anchor::{HPos, Pos, VPos};
use rayon::prelude::*;
use std::error::Error;
use std::f64::consts::PI;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::{fs::File, io::Write};

static PLOT_POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
const PLOT_MAX_THREADS: usize = 3;

fn plot_pool() -> &'static rayon::ThreadPool {
    PLOT_POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(PLOT_MAX_THREADS)
            .build()
            .expect("failed to build plot thread pool")
    })
}

/// Only independent images with distinct paths belong in a batch. Share
/// the three rendering workers with the inner rasterizer to bound concurrency.
pub(crate) fn render_batch<T: Sync>(
    jobs: &[T],
    draw: impl Fn(&T) -> Result<(), Box<dyn Error>> + Sync,
) -> Result<(), Box<dyn Error>> {
    if crate::plot_bitmap::legacy_png() || jobs.len() <= 1 {
        return jobs.iter().try_for_each(draw);
    }
    plot_pool().install(|| {
        jobs.par_iter()
            .try_for_each(|job| draw(job).map_err(|e| e.to_string()))
    })?;
    Ok(())
}

// The old label family had a trailing space and triggered a second
// system font lookup in addition to Plotters' default sans-serif mesh.
fn fringe_font(size: u32) -> FontDesc<'static> {
    let family = if crate::plot_bitmap::legacy_png() {
        "sans-serif "
    } else {
        "sans-serif"
    };
    (family, size).into_font()
}

fn amplitude_colorbar(max_amplitude: f64) -> impl Iterator<Item = Rectangle<(f64, f64)>> {
    const STEPS: usize = 100;
    (0..STEPS).map(move |i| {
        let value = i as f64 / (STEPS - 1) as f64;
        let color = HSLColor((1.0 - value) * 0.7, 1.0, 0.5);
        Rectangle::new(
            [
                (0.0, value * max_amplitude),
                (1.0, (value + 1.0 / STEPS as f64) * max_amplitude),
            ],
            color.filled(),
        )
    })
}

fn build_heatmap_rgb_buffer<F>(
    width: u32,
    height: u32,
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
    amplitude_norm: f64,
    heatmap_func: &F,
) -> Vec<u8>
where
    F: Fn(f64, f64) -> f64 + Sync,
{
    let width_usize = width as usize;
    let height_usize = height as usize;
    let x_den = (width_usize.saturating_sub(1)).max(1) as f64;
    let y_den = (height_usize.saturating_sub(1)).max(1) as f64;
    let amp = amplitude_norm.max(1e-30);
    if width_usize == 0 || height_usize == 0 {
        return Vec::new();
    }
    let xs: Vec<_> = (0..width_usize)
        .map(|px| x_min + (x_max - x_min) * px as f64 / x_den)
        .collect();
    let mut buffer = vec![0u8; width_usize * height_usize * 3];
    plot_pool().install(|| {
        buffer
            .par_chunks_mut(width_usize * 3)
            .enumerate()
            .for_each(|(py, row)| {
                let y = y_max - (y_max - y_min) * py as f64 / y_den;
                for (pixel, &x) in row.chunks_exact_mut(3).zip(&xs) {
                    let normalized = (heatmap_func(x, y) / amp).clamp(0.0, 1.0);
                    let (r, g, b) = HSLColor((1.0 - normalized) * 0.7, 1.0, 0.5).rgb();
                    pixel.copy_from_slice(&[r, g, b]);
                }
            });
    });
    buffer
}

// Preserve the original endpoint-inclusive floor mapping, including for
// flipped axes. Several consecutive pixels can refer to one source cell.
fn grid_indices(pixels: usize, samples: usize, flip: bool) -> Vec<usize> {
    let last = samples - 1;
    let den = (pixels - 1).max(1) as f64;
    (0..pixels)
        .map(|pixel| {
            let index = (pixel as f64 * last as f64 / den).floor() as usize;
            if flip {
                last - index
            } else {
                index
            }
        })
        .collect()
}

pub(crate) fn rasterize_rgb_grid(
    output_width: u32,
    output_height: u32,
    sample_width: usize,
    sample_height: usize,
    flip_x: bool,
    flip_y: bool,
    color: impl Fn(usize, usize) -> (u8, u8, u8) + Sync,
) -> Vec<u8> {
    let width = output_width as usize;
    let height = output_height as usize;
    if width == 0 || height == 0 || sample_width == 0 || sample_height == 0 {
        return Vec::new();
    }
    let xs = grid_indices(width, sample_width, flip_x);
    let ys = grid_indices(height, sample_height, flip_y);
    let stride = width * 3;
    let mut buffer = vec![0u8; stride * height];
    let mut rows = buffer.as_mut_slice();
    let mut bands = Vec::with_capacity(height.min(sample_height));
    for run in ys.chunk_by(|a, b| a == b) {
        let (band, rest) = rows.split_at_mut(run.len() * stride);
        bands.push((run[0], band));
        rows = rest;
    }
    plot_pool().install(|| {
        bands.into_par_iter().for_each(|(y, band)| {
            let (first, rest) = band.split_at_mut(stride);
            let mut previous = usize::MAX;
            let mut rgb = [0; 3];
            for (pixel, &x) in first.chunks_exact_mut(3).zip(&xs) {
                if x != previous {
                    let (r, g, b) = color(x, y);
                    rgb = [r, g, b];
                    previous = x;
                }
                pixel.copy_from_slice(&rgb);
            }
            for row in rest.chunks_exact_mut(stride) {
                row.copy_from_slice(first);
            }
        });
    });
    buffer
}

pub(crate) fn rasterize_rgb_grid_on_axes<F>(
    output_width: u32,
    output_height: u32,
    x_edges: &[f64],
    y_edges: &[f64],
    values: &[f64],
    x_range: (f64, f64),
    y_range: (f64, f64),
    log_y: bool,
    colorize: &F,
) -> Vec<u8>
where
    F: Fn(f64) -> (u8, u8, u8) + Sync,
{
    rasterize_rgb_grid_on_axes_with_overlay(
        output_width,
        output_height,
        x_edges,
        y_edges,
        values,
        x_range,
        y_range,
        log_y,
        &|_, _, _, _, _, _| None,
        colorize,
    )
}

pub(crate) fn rasterize_rgb_grid_on_axes_with_overlay<T: Copy + Into<f64> + Sync, F, O>(
    output_width: u32,
    output_height: u32,
    x_edges: &[f64],
    y_edges: &[f64],
    values: &[T],
    x_range: (f64, f64),
    y_range: (f64, f64),
    log_y: bool,
    overlay: &O,
    colorize: &F,
) -> Vec<u8>
where
    F: Fn(f64) -> (u8, u8, u8) + Sync,
    O: Fn(usize, usize, usize, usize, f64, f64) -> Option<(u8, u8, u8)> + Sync,
{
    let width = output_width as usize;
    let height = output_height as usize;
    let x_cells = x_edges.len().saturating_sub(1);
    let y_cells = y_edges.len().saturating_sub(1);
    let mut buffer = vec![255u8; width.saturating_mul(height).saturating_mul(3)];
    if width == 0
        || height == 0
        || x_cells == 0
        || y_cells == 0
        || values.len() < x_cells.saturating_mul(y_cells)
    {
        return buffer;
    }

    let edge_x_min = x_edges[0].min(*x_edges.last().unwrap());
    let edge_x_max = x_edges[0].max(*x_edges.last().unwrap());
    let edge_y_min = y_edges[0].min(*y_edges.last().unwrap());
    let edge_y_max = y_edges[0].max(*y_edges.last().unwrap());
    let (x_min, x_max) = x_range;
    let (y_min, y_max) = y_range;
    let x_den = (width.saturating_sub(1)).max(1) as f64;
    let y_den = (height.saturating_sub(1)).max(1) as f64;
    let x_ascending = x_edges[0] <= x_edges[x_cells];
    let y_ascending = y_edges[0] <= y_edges[y_cells];
    let x_span = x_max - x_min;
    let y_span = if log_y {
        y_max.ln() - y_min.ln()
    } else {
        y_max - y_min
    };

    // The axes can be irregular or descending. Resolve each position only
    // once, but evaluate overlays for each pixel (borders depend on px/py).
    let xs: Vec<_> = (0..width)
        .map(|px| {
            let x = x_min + x_span * px as f64 / x_den;
            let cell = if x < edge_x_min || x > edge_x_max {
                None
            } else {
                Some(axis_cell_index(x_edges, x, x_ascending))
            };
            (x, cell)
        })
        .collect();
    plot_pool().install(|| {
        buffer
            .par_chunks_mut(width * 3)
            .enumerate()
            .for_each(|(py, row)| {
                let y = if log_y {
                    (y_max.ln() - y_span * py as f64 / y_den).exp()
                } else {
                    y_max - y_span * py as f64 / y_den
                };
                if y < edge_y_min || y > edge_y_max {
                    return;
                }
                let y_cell = axis_cell_index(y_edges, y, y_ascending);
                let samples = &values[y_cell * x_cells..(y_cell + 1) * x_cells];
                let mut previous = usize::MAX;
                let mut base = (0, 0, 0);
                for (px, (pixel, &(x, cell))) in row.chunks_exact_mut(3).zip(&xs).enumerate() {
                    let Some(x_cell) = cell else { continue };
                    let (r, g, b) = overlay(x_cell, y_cell, px, py, x, y).unwrap_or_else(|| {
                        if x_cell != previous {
                            base = colorize(samples[x_cell].into());
                            previous = x_cell;
                        }
                        base
                    });
                    pixel.copy_from_slice(&[r, g, b]);
                }
            });
    });

    buffer
}

fn axis_cell_index(edges: &[f64], value: f64, ascending: bool) -> usize {
    let cell_count = edges.len().saturating_sub(1);
    if cell_count == 0 {
        return 0;
    }
    let mut low = 0usize;
    let mut high = edges.len();
    while low < high {
        let middle = low + (high - low) / 2;
        let precedes = if ascending {
            edges[middle] <= value
        } else {
            edges[middle] >= value
        };
        if precedes {
            low = middle + 1;
        } else {
            high = middle;
        }
    }
    low.saturating_sub(1).min(cell_count - 1)
}

fn rasterize_scatter_rgb_buffer<X, Y>(
    width: u32,
    height: u32,
    x_values: &[X],
    y_values: &[Y],
    x_range: (f64, f64),
    y_range: (f64, f64),
) -> Vec<u8>
where
    X: Copy + Into<f64>,
    Y: Copy + Into<f64>,
{
    let buffer = vec![
        255u8;
        (width as usize)
            .saturating_mul(height as usize)
            .saturating_mul(3)
    ];
    if x_values.len() != y_values.len() {
        return buffer;
    }
    rasterize_scatter_layer_rgb_buffer(
        buffer,
        width,
        height,
        x_values
            .iter()
            .zip(y_values)
            .map(|(&x, &y)| (x.into(), y.into())),
        x_range,
        y_range,
        (0, 0, 255),
        0.4,
        1,
    )
}

fn rasterize_scatter_layer_rgb_buffer(
    mut buffer: Vec<u8>,
    width: u32,
    height: u32,
    points: impl ExactSizeIterator<Item = (f64, f64)>,
    x_range: (f64, f64),
    y_range: (f64, f64),
    color: (u8, u8, u8),
    opacity: f64,
    radius: isize,
) -> Vec<u8> {
    let width = width as usize;
    let height = height as usize;
    if width == 0 || height == 0 || buffer.len() < width.saturating_mul(height).saturating_mul(3) {
        return buffer;
    }

    let (x_min, x_max) = x_range;
    let (y_min, y_max) = y_range;
    let x_span = x_max - x_min;
    let y_span = y_max - y_min;
    if !x_span.is_finite() || !y_span.is_finite() || x_span <= 0.0 || y_span <= 0.0 {
        return buffer;
    }

    let max_points = 200_000usize;
    let stride = points.len().div_ceil(max_points).max(1);
    let color = [color.0, color.1, color.2];
    let opacity = opacity.clamp(0.0, 1.0);
    // A layer has a single color and opacity. Precompute the exact rounded
    // blend for each possible background byte, preserving draw order.
    let blend: [[u8; 256]; 3] = color.map(|foreground| {
        std::array::from_fn(|background| {
            (background as f64 * (1.0 - opacity) + foreground as f64 * opacity).round() as u8
        })
    });
    for (x, y) in points.step_by(stride) {
        if !x.is_finite() || !y.is_finite() || x < x_min || x > x_max || y < y_min || y > y_max {
            continue;
        }
        let px = ((x - x_min) / x_span * width.saturating_sub(1) as f64).round() as isize;
        let py = ((y_max - y) / y_span * height.saturating_sub(1) as f64).round() as isize;
        for dy in -radius..=radius {
            for dx in -radius..=radius {
                if dx * dx + dy * dy > radius * radius {
                    continue;
                }
                let pixel_x = px + dx;
                let pixel_y = py + dy;
                if pixel_x < 0
                    || pixel_y < 0
                    || pixel_x >= width as isize
                    || pixel_y >= height as isize
                {
                    continue;
                }
                let offset = (pixel_y as usize * width + pixel_x as usize) * 3;
                for channel in 0..3 {
                    // Composite in input order so repeated samples retain density.
                    let value = &mut buffer[offset + channel];
                    *value = blend[channel][*value as usize];
                }
            }
        }
    }

    buffer
}

// Regular spectra only sample displayed pixels. The fixed 400 x 400 MSB
// view needs the exact peak of its grid, so retain those samples for drawing.
fn build_sampled_heatmap_rgb_buffer<F>(
    output_width: u32,
    output_height: u32,
    sample_width: usize,
    sample_height: usize,
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
    max_amplitude: Option<f64>,
    heatmap_func: &F,
) -> Vec<u8>
where
    F: Fn(f64, f64) -> f64 + Sync,
{
    let sample_x_den = (sample_width.saturating_sub(1)).max(1) as f64;
    let sample_y_den = (sample_height.saturating_sub(1)).max(1) as f64;
    if sample_width == 0 || sample_height == 0 || output_width == 0 || output_height == 0 {
        return Vec::new();
    }
    let sample = |px: usize, py: usize| {
        let x = x_min + (x_max - x_min) * px as f64 / sample_x_den;
        let y = y_min + (y_max - y_min) * py as f64 / sample_y_den;
        heatmap_func(x, y)
    };
    let mut samples = Vec::new();
    let amp = max_amplitude
        .unwrap_or_else(|| {
            samples.resize(sample_width * sample_height, 0.0);
            plot_pool().install(|| {
                samples
                    .par_chunks_mut(sample_width)
                    .enumerate()
                    .map(|(y, row)| {
                        let mut peak = f64::NEG_INFINITY;
                        for (x, value) in row.iter_mut().enumerate() {
                            *value = sample(x, y);
                            peak = peak.max(*value);
                        }
                        peak
                    })
                    .reduce(|| f64::NEG_INFINITY, f64::max)
            })
        })
        .max(1e-30);
    rasterize_rgb_grid(
        output_width,
        output_height,
        sample_width,
        sample_height,
        false,
        true,
        |x, y| {
            let value = if samples.is_empty() {
                sample(x, y)
            } else {
                samples[y * sample_width + x]
            };
            let normalized = (value / amp).clamp(0.0, 1.0);
            HSLColor((1.0 - normalized) * 0.7, 1.0, 0.5).rgb()
        },
    )
}

pub fn delay_plane(
    delay_profile: &[(f64, f64)],
    delay_profile_pre_bp: Option<&[(f64, f64)]>,
    rate_profile: &[(f64, f64)],
    rate_profile_pre_bp: Option<&[(f64, f64)]>,
    heatmap_func: impl Fn(f64, f64) -> f64 + Sync,
    stat_keys: &[&str],
    stat_vals: &[&str],
    output_path: &str,
    rate_range: &[f32],
    length: f32,
    effective_integration_length: f32,
    drange: &[f32],
    rrange: &[f32],
    mask: Option<(f32, f32, f32, f32)>,
    max_amplitude: f64,
    _heatmap_res_x: usize,
    _heatmap_res_y: usize,
    heatmap_only: bool,
    //cmap_time: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let width = 1400;
    let height = 1000;
    let root = PlotBitmap::new(output_path, (width, height))
        .with_legacy_compression(CompressQuality::High)
        .into_drawing_area();
    root.fill(&WHITE)?;

    let (upper, lower) = root.split_vertically(height / 2);
    let (upper_left, upper_right) = upper.split_horizontally(width / 2 - 10);
    let (lower_left, lower_right) = lower.split_horizontally(width / 2 - 10);
    let (heatmap_area, colorbar_area) = upper_right.split_horizontally((width / 2) - 110);

    // --- Determine axis ranges ---
    let delay_max = delay_profile
        .iter()
        .map(|(_, y)| *y)
        .chain(
            delay_profile_pre_bp
                .into_iter()
                .flat_map(|profile| profile.iter().map(|(_, y)| *y)),
        )
        .fold(f64::NEG_INFINITY, f64::max)
        * 1.1;
    let rate_max = rate_profile
        .iter()
        .map(|(_, y)| *y)
        .chain(
            rate_profile_pre_bp
                .into_iter()
                .flat_map(|profile| profile.iter().map(|(_, y)| *y)),
        )
        .fold(f64::NEG_INFINITY, f64::max)
        * 1.1;

    let (delay_line_min, delay_line_max, heatmap_delay_min, heatmap_delay_max) =
        if drange.is_empty() {
            (-32.0, 32.0, -10.0, 10.0)
        } else {
            (
                drange[0] as f64,
                drange[1] as f64,
                drange[0] as f64,
                drange[1] as f64,
            )
        };

    let (rate_line_min, rate_line_max, heatmap_rate_min, heatmap_rate_max) = if rrange.is_empty() {
        let rate_min_x = rate_profile
            .iter()
            .map(|(x, _)| *x)
            .fold(f64::INFINITY, f64::min);
        let rate_max_x = rate_profile
            .iter()
            .map(|(x, _)| *x)
            .fold(f64::NEG_INFINITY, f64::max);
        let rate_win_range_low = if (-8.0 / length as f64) < rate_range[0] as f64 {
            rate_range[0] as f64 * effective_integration_length as f64
        } else {
            -4.0 / (length as f64 * effective_integration_length as f64)
        };
        let rate_win_range_high = if (8.0 / length as f64) > *rate_range.last().unwrap() as f64 {
            *rate_range.last().unwrap() as f64 * effective_integration_length as f64
        } else {
            4.0 / (length as f64 * effective_integration_length as f64)
        };
        (
            rate_min_x,
            rate_max_x,
            rate_win_range_low,
            rate_win_range_high,
        )
    } else {
        (
            rrange[0] as f64,
            rrange[1] as f64,
            rrange[0] as f64,
            rrange[1] as f64,
        )
    };

    if heatmap_only {
        let (heatmap_area, colorbar_area) = root.split_horizontally(width - 120);
        let mut chart = ChartBuilder::on(&heatmap_area)
            .margin(20)
            .x_label_area_size(65)
            .y_label_area_size(95)
            .build_cartesian_2d(
                heatmap_delay_min..heatmap_delay_max,
                heatmap_rate_min..heatmap_rate_max,
            )?;

        chart
            .configure_mesh()
            .x_desc("Delay [Sample]")
            .y_desc("Rate [Hz]")
            .x_labels(9)
            .y_labels(10)
            .x_max_light_lines(0)
            .y_max_light_lines(0)
            .label_style(fringe_font(28))
            .x_label_formatter(&|v| format!("{:.0}", v))
            .y_label_formatter(&|v| format!("{:.2e}", v))
            .draw()?;

        let amplitude_norm = if max_amplitude.is_finite() && max_amplitude > 0.0 {
            max_amplitude
        } else {
            1e-30
        };
        let (plot_x, plot_y) = chart.plotting_area().get_pixel_range();
        let bitmap_width = plot_x.len().max(1) as u32;
        let bitmap_height = plot_y.len().max(1) as u32;
        let heatmap_buffer = build_heatmap_rgb_buffer(
            bitmap_width,
            bitmap_height,
            heatmap_delay_min,
            heatmap_delay_max,
            heatmap_rate_min,
            heatmap_rate_max,
            amplitude_norm,
            &heatmap_func,
        );
        let bitmap = BitMapElement::<_, RGBPixel>::with_owned_buffer(
            (heatmap_delay_min, heatmap_rate_max),
            (bitmap_width, bitmap_height),
            heatmap_buffer,
        )
        .ok_or("failed to create heatmap bitmap")?;
        chart.draw_series(std::iter::once(bitmap))?;
        if let Some((mask_delay_min, mask_delay_max, mask_rate_min, mask_rate_max)) = mask {
            let x0 = mask_delay_min as f64;
            let x1 = mask_delay_max as f64;
            let y0 = mask_rate_min as f64;
            let y1 = mask_rate_max as f64;
            chart.draw_series(std::iter::once(Rectangle::new(
                [(x0, y0), (x1, y1)],
                WHITE.mix(0.18).filled(),
            )))?;
            let span_x = (x1 - x0).abs();
            let span_y = (y1 - y0).abs();
            let hatch_step = (span_x.min(span_y) / 12.0).max(0.2);
            let mut offset = -span_y;
            while offset <= span_x {
                let sx = x0 + offset.max(0.0);
                let sy = y0 + (-offset).max(0.0);
                let ex = x0 + (offset + span_y).min(span_x);
                let ey = y0 + (span_y + offset).min(span_y);
                chart.draw_series(std::iter::once(PathElement::new(
                    vec![(sx, sy), (ex, ey)],
                    BLACK.mix(0.35).stroke_width(1),
                )))?;
                offset += hatch_step;
            }
            chart.draw_series(std::iter::once(Rectangle::new(
                [(x0, y0), (x1, y1)],
                BLACK.mix(0.45).stroke_width(1),
            )))?;
        }

        let mut colorbar = ChartBuilder::on(&colorbar_area)
            .margin_top(15)
            .margin_bottom(35)
            .set_label_area_size(LabelAreaPosition::Right, 90)
            .set_label_area_size(LabelAreaPosition::Left, 0)
            .set_label_area_size(LabelAreaPosition::Top, 10)
            .set_label_area_size(LabelAreaPosition::Bottom, 20)
            .build_cartesian_2d(0.0..1.0, 0.0..max_amplitude)?;

        colorbar.draw_series(amplitude_colorbar(max_amplitude))?;

        colorbar
            .configure_mesh()
            .disable_x_mesh()
            .disable_y_mesh()
            .disable_x_axis()
            .y_labels(7)
            .y_label_style(fringe_font(24))
            .y_label_formatter(&|v| format!("{:.1e}", v))
            .draw()?;

        root.present()?;
        return Ok(());
    }

    // 1. Horizontal slice (Delay Profile)
    let mut chart1 = ChartBuilder::on(&upper_left)
        .margin_top(20)
        .margin_left(15)
        .x_label_area_size(65)
        .y_label_area_size(120)
        .build_cartesian_2d(delay_line_min..delay_line_max, 0.0..delay_max)?;

    chart1
        .configure_mesh()
        .x_desc("Delay [Sample]")
        .y_desc("Amplitude")
        .x_labels(7)
        //.y_labels(7)
        .x_max_light_lines(0)
        .y_max_light_lines(0)
        .axis_style(BLACK.stroke_width(1))
        .x_label_formatter(&|v| format!("{:.0}", v))
        .y_label_formatter(&|v| format!("{:.1e}", v))
        .label_style(fringe_font(30))
        .draw()?;

    chart1.draw_series(LineSeries::new(
        delay_profile
            .iter()
            .filter(|(x, y)| {
                *x >= delay_line_min && *x <= delay_line_max && x.is_finite() && y.is_finite()
            })
            .cloned(),
        GREEN,
    ))?;
    if let Some(pre_bp) = delay_profile_pre_bp {
        chart1.draw_series(LineSeries::new(
            pre_bp
                .iter()
                .filter(|(x, y)| {
                    *x >= delay_line_min && *x <= delay_line_max && x.is_finite() && y.is_finite()
                })
                .cloned(),
            RED.stroke_width(1),
        ))?;
    }
    if let Some((mask_delay_min, mask_delay_max, _, _)) = mask {
        let x0 = mask_delay_min as f64;
        let x1 = mask_delay_max as f64;
        chart1.draw_series(std::iter::once(Rectangle::new(
            [(x0, 0.0), (x1, delay_max)],
            WHITE.mix(0.18).filled(),
        )))?;
        let hatch_step = ((x1 - x0).abs() / 20.0).max(0.1);
        let mut x = x0 - delay_max;
        while x <= x1 {
            let sx = x.max(x0);
            let sy = (x0 - x).max(0.0);
            let ex = (x + delay_max).min(x1);
            let ey = (ex - x).max(0.0).min(delay_max);
            chart1.draw_series(std::iter::once(PathElement::new(
                vec![(sx, sy), (ex, ey)],
                BLACK.mix(0.35).stroke_width(1),
            )))?;
            x += hatch_step;
        }
        chart1.draw_series(std::iter::once(Rectangle::new(
            [(x0, 0.0), (x1, delay_max)],
            BLACK.mix(0.45).stroke_width(1),
        )))?;
    }

    // Draw bounding box for chart1
    let x_spec = chart1.x_range();
    let y_spec = chart1.y_range();
    chart1.draw_series(std::iter::once(Rectangle::new(
        [(x_spec.start, y_spec.start), (x_spec.end, y_spec.end)],
        BLACK.stroke_width(1),
    )))?;

    // 2. Vertical slice (Rate Profile)
    let mut chart2 = ChartBuilder::on(&lower_left)
        .margin_top(10)
        .margin_left(15)
        .x_label_area_size(65)
        .y_label_area_size(120)
        .build_cartesian_2d(rate_line_min..rate_line_max, 0.0..rate_max)?;

    chart2
        .configure_mesh()
        .x_desc("Rate [Hz]")
        .y_desc("Amplitude")
        .x_labels(5)
        //.y_labels(7)
        .x_max_light_lines(0)
        .y_max_light_lines(0)
        .axis_style(BLACK.stroke_width(1))
        //.x_label_formatter(&|v| format!("{:.1}", v))
        .y_label_formatter(&|v| format!("{:.1e}", v))
        .label_style(fringe_font(30))
        .draw()?;

    chart2.draw_series(LineSeries::new(
        rate_profile
            .iter()
            .filter(|(x, y)| {
                *x >= rate_line_min && *x <= rate_line_max && x.is_finite() && y.is_finite()
            })
            .cloned(),
        GREEN,
    ))?;
    if let Some(pre_bp) = rate_profile_pre_bp {
        chart2.draw_series(LineSeries::new(
            pre_bp
                .iter()
                .filter(|(x, y)| {
                    *x >= rate_line_min && *x <= rate_line_max && x.is_finite() && y.is_finite()
                })
                .cloned(),
            RED.stroke_width(1),
        ))?;
    }
    if let Some((_, _, mask_rate_min, mask_rate_max)) = mask {
        let x0 = mask_rate_min as f64;
        let x1 = mask_rate_max as f64;
        chart2.draw_series(std::iter::once(Rectangle::new(
            [(x0, 0.0), (x1, rate_max)],
            WHITE.mix(0.18).filled(),
        )))?;
        let hatch_step = ((x1 - x0).abs() / 20.0).max(0.001);
        let mut x = x0 - rate_max;
        while x <= x1 {
            let sx = x.max(x0);
            let sy = (x0 - x).max(0.0);
            let ex = (x + rate_max).min(x1);
            let ey = (ex - x).max(0.0).min(rate_max);
            chart2.draw_series(std::iter::once(PathElement::new(
                vec![(sx, sy), (ex, ey)],
                BLACK.mix(0.35).stroke_width(1),
            )))?;
            x += hatch_step;
        }
        chart2.draw_series(std::iter::once(Rectangle::new(
            [(x0, 0.0), (x1, rate_max)],
            BLACK.mix(0.45).stroke_width(1),
        )))?;
    }

    // Draw bounding box for chart2
    let x_spec = chart2.x_range();
    let y_spec = chart2.y_range();
    chart2.draw_series(std::iter::once(Rectangle::new(
        [(x_spec.start, y_spec.start), (x_spec.end, y_spec.end)],
        BLACK.stroke_width(1),
    )))?;

    // 3. 2D heatmap
    let mut chart3 = ChartBuilder::on(&heatmap_area)
        .margin(20)
        .x_label_area_size(55)
        .y_label_area_size(120)
        .build_cartesian_2d(
            heatmap_delay_min..heatmap_delay_max,
            heatmap_rate_min..heatmap_rate_max,
        )?;

    chart3
        .configure_mesh()
        .x_desc("Delay [Sample]")
        .y_desc("Rate [Hz]")
        .x_labels(7)
        .y_labels(10)
        .x_max_light_lines(0)
        .y_max_light_lines(0)
        .label_style(fringe_font(30))
        .x_label_formatter(&|v| format!("{:.0}", v))
        .y_label_formatter(&|v| format!("{:.2e}", v))
        .draw()?;

    let (delay_min, delay_max_hm) = (heatmap_delay_min, heatmap_delay_max);
    let (rate_min_hm, rate_max_hm) = (heatmap_rate_min, heatmap_rate_max);

    let amplitude_norm = if max_amplitude.is_finite() && max_amplitude > 0.0 {
        max_amplitude
    } else {
        1e-30
    };

    let (plot_x, plot_y) = chart3.plotting_area().get_pixel_range();
    let bitmap_width = plot_x.len().max(1) as u32;
    let bitmap_height = plot_y.len().max(1) as u32;
    let heatmap_buffer = build_heatmap_rgb_buffer(
        bitmap_width,
        bitmap_height,
        delay_min,
        delay_max_hm,
        rate_min_hm,
        rate_max_hm,
        amplitude_norm,
        &heatmap_func,
    );
    let bitmap = BitMapElement::<_, RGBPixel>::with_owned_buffer(
        (delay_min, rate_max_hm),
        (bitmap_width, bitmap_height),
        heatmap_buffer,
    )
    .ok_or("failed to create heatmap bitmap")?;
    chart3.draw_series(std::iter::once(bitmap))?;
    if let Some((mask_delay_min, mask_delay_max, mask_rate_min, mask_rate_max)) = mask {
        let x0 = mask_delay_min as f64;
        let x1 = mask_delay_max as f64;
        let y0 = mask_rate_min as f64;
        let y1 = mask_rate_max as f64;
        chart3.draw_series(std::iter::once(Rectangle::new(
            [(x0, y0), (x1, y1)],
            WHITE.mix(0.18).filled(),
        )))?;
        let span_x = (x1 - x0).abs();
        let span_y = (y1 - y0).abs();
        let hatch_step = (span_x.min(span_y) / 12.0).max(0.2);
        let mut offset = -span_y;
        while offset <= span_x {
            let sx = x0 + offset.max(0.0);
            let sy = y0 + (-offset).max(0.0);
            let ex = x0 + (offset + span_y).min(span_x);
            let ey = y0 + (span_y + offset).min(span_y);
            chart3.draw_series(std::iter::once(PathElement::new(
                vec![(sx, sy), (ex, ey)],
                BLACK.mix(0.35).stroke_width(1),
            )))?;
            offset += hatch_step;
        }
        chart3.draw_series(std::iter::once(Rectangle::new(
            [(x0, y0), (x1, y1)],
            BLACK.mix(0.45).stroke_width(1),
        )))?;
    }

    // 4. Colorbar
    let mut colorbar = ChartBuilder::on(&colorbar_area)
        .margin_top(10)
        .margin_bottom(50)
        .set_label_area_size(LabelAreaPosition::Right, 100)
        .set_label_area_size(LabelAreaPosition::Left, 0)
        .set_label_area_size(LabelAreaPosition::Top, 10)
        .set_label_area_size(LabelAreaPosition::Bottom, 25)
        .build_cartesian_2d(0.0..1.0, 0.0..max_amplitude)?;

    colorbar.draw_series(amplitude_colorbar(max_amplitude))?;

    colorbar
        .configure_mesh()
        .disable_x_mesh()
        .disable_y_mesh()
        .disable_x_axis()
        .y_labels(7)
        .y_label_style(fringe_font(30))
        .y_label_formatter(&|v| format!("{:.1e}", v))
        .draw()?;

    // 5. Stats
    let font = fringe_font(35);
    let left_x = 30;
    let right_x = 670;
    let mut y = 20;
    let text_style = TextStyle::from(font.clone()).color(&BLACK);
    for (k, v) in stat_keys.iter().zip(stat_vals.iter()) {
        lower_right.draw(&Text::new(k.to_string(), (left_x, y), text_style.clone()))?;
        lower_right.draw(&Text::new(
            v.to_string(),
            (right_x, y + 15),
            text_style.clone().pos(Pos::new(HPos::Right, VPos::Center)),
        ))?;
        y += 35;
    }
    if delay_profile_pre_bp.is_some() || rate_profile_pre_bp.is_some() {
        let legend_font = fringe_font(28);
        lower_right.draw(&Text::new(
            "Green: BP corrected / Red: pre-BP",
            (left_x, y + 20),
            TextStyle::from(legend_font).color(&BLACK),
        ))?;
    }

    root.present()?;
    Ok(())
}

pub fn frequency_plane(
    freq_amp_profile: &[(f64, f64)],
    freq_amp_profile_pre_bp: Option<&[(f64, f64)]>,
    freq_phase_profile: &[(f64, f64)],
    freq_phase_profile_pre_bp: Option<&[(f64, f64)]>,
    rate_profile: &[(f64, f64)],
    rate_profile_pre_bp: Option<&[(f64, f64)]>,
    heatmap_func: impl Fn(f64, f64) -> f64 + Sync,
    stat_keys: &[&str],
    stat_vals: &[&str],
    output_path: &str,
    bw: f64,
    max_amplitude: f64,
    frange: &[f32],
    heatmap_res_x: usize,
    heatmap_res_y: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let width = 1400;
    let height = 1000;
    let root = PlotBitmap::new(output_path, (width, height))
        .with_legacy_compression(CompressQuality::High)
        .into_drawing_area();
    root.fill(&WHITE)?;

    let (left_area, right_area) = root.split_horizontally(width / 2);
    let (top_left_area, rate_area) = left_area.split_vertically(height / 2 + 50);
    let (phase_area, amp_area) =
        top_left_area.split_vertically(top_left_area.get_pixel_range().1.len() as u32 / 4 - 10);
    let (heatmap_and_colorbar_area, stats_area) = right_area.split_vertically(height / 2 + 50);
    let (heatmap_area, colorbar_area) = heatmap_and_colorbar_area
        .split_horizontally(heatmap_and_colorbar_area.get_pixel_range().0.len() as u32 - 120);

    // --- Determine axis ranges ---
    let amp_max_y = freq_amp_profile
        .iter()
        .map(|(_, y)| *y)
        .chain(
            freq_amp_profile_pre_bp
                .into_iter()
                .flat_map(|profile| profile.iter().map(|(_, y)| *y)),
        )
        .fold(f64::NEG_INFINITY, f64::max)
        * 1.1;
    let rate_max_y = rate_profile
        .iter()
        .map(|(_, y)| *y)
        .chain(
            rate_profile_pre_bp
                .into_iter()
                .flat_map(|profile| profile.iter().map(|(_, y)| *y)),
        )
        .fold(f64::NEG_INFINITY, f64::max)
        * 1.1;
    let rate_min_x = rate_profile
        .iter()
        .map(|(x, _)| *x)
        .fold(f64::INFINITY, f64::min);
    let rate_max_x = rate_profile
        .iter()
        .map(|(x, _)| *x)
        .fold(f64::NEG_INFINITY, f64::max);

    let (freq_min, freq_max) = if frange.len() == 2 {
        (frange[0] as f64, frange[1] as f64)
    } else {
        (0.0, bw)
    };

    // --- Phase Chart ---
    let mut phase_chart = ChartBuilder::on(&phase_area)
        .margin_top(20)
        .margin_left(15)
        .x_label_area_size(0)
        .y_label_area_size(120)
        .build_cartesian_2d(freq_min..freq_max, -180.0..180.0)?;
    phase_chart
        .configure_mesh()
        //.disable_x_mesh()
        //.x_labels(0)
        .x_labels(7)
        .x_max_light_lines(0)
        .y_max_light_lines(0)
        .axis_style(BLACK.stroke_width(1))
        .y_desc("Phase")
        .y_label_formatter(&|y| format!("{:.0}", y))
        .y_labels(6)
        .label_style(fringe_font(30))
        .draw()?;
    phase_chart.draw_series(LineSeries::new(
        freq_phase_profile
            .iter()
            .filter(|(x, y)| *x >= freq_min && *x <= freq_max && x.is_finite() && y.is_finite())
            .cloned(),
        GREEN.stroke_width(1),
    ))?;
    if let Some(pre_bp) = freq_phase_profile_pre_bp {
        phase_chart.draw_series(LineSeries::new(
            pre_bp
                .iter()
                .filter(|(x, y)| *x >= freq_min && *x <= freq_max && x.is_finite() && y.is_finite())
                .cloned(),
            RED.stroke_width(1),
        ))?;
    }

    // Draw bounding box for phase_chart
    let x_spec = phase_chart.x_range();
    let y_spec = phase_chart.y_range();
    phase_chart.draw_series(std::iter::once(Rectangle::new(
        [(x_spec.start, y_spec.start), (x_spec.end, y_spec.end)],
        BLACK.stroke_width(1),
    )))?;

    // --- Amplitude Chart ---
    let mut amp_chart = ChartBuilder::on(&amp_area)
        .margin_left(15)
        .x_label_area_size(65)
        .y_label_area_size(120)
        .build_cartesian_2d(freq_min..freq_max, 0.0..amp_max_y)?;
    amp_chart
        .configure_mesh()
        .x_desc("Frequency [MHz]")
        .y_desc("Amplitude")
        .x_max_light_lines(0)
        .y_max_light_lines(0)
        .x_labels(7)
        .y_labels(7)
        .axis_style(BLACK.stroke_width(1))
        .label_style(fringe_font(30))
        .x_label_formatter(&|y| format!("{:.0}", y))
        .y_label_formatter(&|y| format!("{:.1e}", y))
        .draw()?;
    amp_chart.draw_series(LineSeries::new(
        freq_amp_profile
            .iter()
            .filter(|(x, y)| *x >= freq_min && *x <= freq_max && x.is_finite() && y.is_finite())
            .cloned(),
        GREEN.stroke_width(1),
    ))?;
    if let Some(pre_bp) = freq_amp_profile_pre_bp {
        amp_chart.draw_series(LineSeries::new(
            pre_bp
                .iter()
                .filter(|(x, y)| *x >= freq_min && *x <= freq_max && x.is_finite() && y.is_finite())
                .cloned(),
            RED.stroke_width(1),
        ))?;
    }

    // Draw bounding box for amp_chart
    let x_spec = amp_chart.x_range();
    let y_spec = amp_chart.y_range();
    amp_chart.draw_series(std::iter::once(Rectangle::new(
        [(x_spec.start, y_spec.start), (x_spec.end, y_spec.end)],
        BLACK.stroke_width(1),
    )))?;

    // --- Rate Chart ---
    let mut rate_chart = ChartBuilder::on(&rate_area)
        .margin_top(10)
        .margin_left(15)
        .x_label_area_size(75)
        .y_label_area_size(120)
        .build_cartesian_2d(rate_min_x..rate_max_x, 0.0..rate_max_y)?;
    rate_chart
        .configure_mesh()
        .x_desc("Rate [Hz]")
        .y_desc("Amplitude")
        .x_max_light_lines(0)
        .y_max_light_lines(0)
        .x_labels(7)
        //.y_labels(7)
        .axis_style(BLACK.stroke_width(1))
        .label_style(fringe_font(30))
        .y_label_formatter(&|y| format!("{:.1e}", y))
        .draw()?;
    rate_chart.draw_series(LineSeries::new(
        rate_profile
            .iter()
            .filter(|(x, y)| *x >= rate_min_x && *x <= rate_max_x && x.is_finite() && y.is_finite())
            .cloned(),
        GREEN.stroke_width(1),
    ))?;
    if let Some(pre_bp) = rate_profile_pre_bp {
        rate_chart.draw_series(LineSeries::new(
            pre_bp
                .iter()
                .filter(|(x, y)| {
                    *x >= rate_min_x && *x <= rate_max_x && x.is_finite() && y.is_finite()
                })
                .cloned(),
            RED.stroke_width(1),
        ))?;
    }

    // Draw bounding box for rate_chart
    let x_spec = rate_chart.x_range();
    let y_spec = rate_chart.y_range();
    rate_chart.draw_series(std::iter::once(Rectangle::new(
        [(x_spec.start, y_spec.start), (x_spec.end, y_spec.end)],
        BLACK.stroke_width(1),
    )))?;

    // --- Heatmap Chart ---
    let mut heatmap_chart = ChartBuilder::on(&heatmap_area)
        .margin(20)
        .x_label_area_size(55)
        .y_label_area_size(85)
        .build_cartesian_2d(0.0..bw, rate_min_x..rate_max_x)?;
    heatmap_chart
        .configure_mesh()
        .x_desc("Frequency [MHz]")
        .y_desc("Rate [Hz]")
        .x_labels(7)
        .y_labels(7)
        .x_max_light_lines(0)
        .y_max_light_lines(0)
        .x_label_formatter(&|y| format!("{:.0}", y))
        .y_label_formatter(&|y| format!("{:.1}", y))
        .label_style(fringe_font(30))
        .draw()?;

    let resolution_x = heatmap_res_x.max(2);
    let resolution_y = heatmap_res_y.max(2);
    let (plot_x, plot_y) = heatmap_chart.plotting_area().get_pixel_range();
    let bitmap_width = plot_x.len().max(1) as u32;
    let bitmap_height = plot_y.len().max(1) as u32;
    let heatmap_buffer = build_sampled_heatmap_rgb_buffer(
        bitmap_width,
        bitmap_height,
        resolution_x,
        resolution_y,
        0.0,
        bw,
        rate_min_x,
        rate_max_x,
        Some(max_amplitude),
        &heatmap_func,
    );
    let bitmap = BitMapElement::<_, RGBPixel>::with_owned_buffer(
        (0.0, rate_max_x),
        (bitmap_width, bitmap_height),
        heatmap_buffer,
    )
    .ok_or("failed to create frequency heatmap bitmap")?;
    heatmap_chart.draw_series(std::iter::once(bitmap))?;

    // 4. Colorbar
    let mut colorbar = ChartBuilder::on(&colorbar_area)
        .margin_top(10)
        .margin_bottom(50)
        .set_label_area_size(LabelAreaPosition::Right, 100)
        .set_label_area_size(LabelAreaPosition::Left, 0)
        .set_label_area_size(LabelAreaPosition::Top, 10)
        .set_label_area_size(LabelAreaPosition::Bottom, 25)
        .build_cartesian_2d(0.0..1.0, 0.0..max_amplitude)?;

    colorbar.draw_series(amplitude_colorbar(max_amplitude))?;

    colorbar
        .configure_mesh()
        .disable_x_mesh()
        .disable_y_mesh()
        .disable_x_axis()
        .y_labels(7)
        .y_label_style(fringe_font(30))
        .y_label_formatter(&|v| format!("{:.1e}", v))
        .draw()?;

    // 5. Stats
    let font = fringe_font(35);
    let left_x = 30;
    let right_x = stats_area.get_pixel_range().0.len() as i32 - 30;
    let mut y = 20;
    let text_style = TextStyle::from(font.clone()).color(&BLACK);
    for (k, v) in stat_keys.iter().zip(stat_vals.iter()) {
        stats_area.draw(&Text::new(k.to_string(), (left_x, y), text_style.clone()))?;
        stats_area.draw(&Text::new(
            v.to_string(),
            (right_x, y),
            text_style.clone().pos(Pos::new(HPos::Right, VPos::Top)),
        ))?;
        y += 35;
    }
    if freq_amp_profile_pre_bp.is_some()
        || freq_phase_profile_pre_bp.is_some()
        || rate_profile_pre_bp.is_some()
    {
        let legend_font = fringe_font(28);
        stats_area.draw(&Text::new(
            "Green: BP corrected / Red: pre-BP",
            (left_x, y + 20),
            TextStyle::from(legend_font).color(&BLACK),
        ))?;
    }

    root.present()?;
    Ok(())
}

use crate::utils;

fn make_base_filename(args: &Args, result: &ProcessResult) -> String {
    let mut base = generate_output_names(
        &result.header,
        &result.obs_time,
        &result
            .label
            .iter()
            .map(|s| s.as_str())
            .collect::<Vec<&str>>(),
        !args.rfi.is_empty(),
        args.frequency,
        args.bandpass.is_some(),
        result.length_arg,
    );
    if args.spike34m.is_some() && !base.ends_with("_spike34") {
        base.push_str("_spike34");
    }
    if args.in_beam && !base.ends_with("_inbeam") {
        base.push_str("_inbeam");
    }
    base
}

pub fn write_cumulate_outputs(
    args: &Args,
    result: &ProcessResult,
    frinz_dir: &Path,
) -> Result<(), Box<dyn Error>> {
    if args.cumulate == 0 {
        return Ok(());
    }

    let path = if args.in_beam {
        frinz_dir.to_path_buf()
    } else {
        frinz_dir.join(format!("cumulate/len{}s", args.cumulate))
    };
    std::fs::create_dir_all(&path)?;
    cumulate_plot(
        &result.cumulate_len,
        &result.cumulate_snr,
        &path,
        &result.header,
        &result
            .label
            .iter()
            .map(|s| s.as_str())
            .collect::<Vec<&str>>(),
        &result.obs_time,
        args.cumulate,
        args.in_beam,
        !args.rfi.is_empty(),
        args.bandpass.is_some(),
        args.spike34m.is_some(),
    )?;
    if args.npz
        && !result.cumulate_len.is_empty()
        && result.cumulate_len.len() == result.cumulate_snr.len()
    {
        let axis: Vec<f64> = result
            .cumulate_len
            .iter()
            .map(|&value| value as f64)
            .collect();
        let base_filename = make_base_filename(args, result);
        let output_stem = insert_product_before_processing_suffixes(&base_filename, "cumulate");
        let npy_path = path.join(format!("{output_stem}.npz"));
        let mut npz = NamedNpz::new(NpyMeta::new(
            "cumulate",
            result.header.fft_point as u32,
            result.header.number_of_sector as u32,
        ));
        npz.add_f64_1d("integration_time_s", &axis);
        npz.add_f32_1d("snr", &result.cumulate_snr);
        npz.write(&npy_path)?;
    }
    Ok(())
}

pub fn write_add_plot_outputs(
    args: &Args,
    result: &ProcessResult,
    frinz_dir: &Path,
) -> Result<String, Box<dyn Error>> {
    let base_filename = make_base_filename(args, result);
    if !args.add_plot && args.cumulate == 0 {
        return Ok(base_filename);
    }

    let path: PathBuf = if args.in_beam {
        frinz_dir.to_path_buf()
    } else if args.cumulate != 0 {
        frinz_dir.join(format!("cumulate/len{}s", args.cumulate))
    } else {
        frinz_dir.join("add_plot")
    };
    std::fs::create_dir_all(&path)?;
    let add_plot_stem = if args.cumulate != 0 {
        insert_product_before_processing_suffixes(&base_filename, "cumulate")
    } else {
        base_filename.clone()
    };
    let add_plot_filepath = path.join(&add_plot_stem);
    let legacy_stem = insert_product_before_processing_suffixes(&base_filename, "add_plot_data");
    let _ = std::fs::remove_file(path.join(format!("{legacy_stem}.tsv")));
    if args.cumulate != 0 {
        let legacy_add_plot_path = path.join(&base_filename);
        for suffix in [
            "amp",
            "snr",
            "phase",
            "freq",
            "phase_unwrapped",
            "noise",
            "resdelay",
            "resrate",
        ] {
            let legacy_plot_stem = insert_product_before_processing_suffixes(
                legacy_add_plot_path.to_str().unwrap(),
                suffix,
            );
            let _ = std::fs::remove_file(format!("{legacy_plot_stem}.png"));
        }
        let legacy_tsv_stem = insert_product_before_processing_suffixes(
            legacy_add_plot_path.to_str().unwrap(),
            "add_plot",
        );
        let _ = std::fs::remove_file(format!("{legacy_tsv_stem}.tsv"));
    }

    if !result.add_plot_times.is_empty() {
        let elapsed_times_f32: Vec<f32> = if args.cumulate != 0 {
            if let Some(first_length) = result.cumulate_len.first() {
                result
                    .cumulate_len
                    .iter()
                    .map(|value| value - first_length)
                    .collect()
            } else {
                Vec::new()
            }
        } else {
            let first_time = result.add_plot_times[0];
            result
                .add_plot_times
                .iter()
                .map(|dt| (*dt - first_time).num_seconds() as f32)
                .collect()
        };

        add_plot(
            add_plot_filepath.to_str().unwrap(),
            &elapsed_times_f32,
            &result.add_plot_amp,
            &result.add_plot_snr,
            &result.add_plot_phase,
            &result.add_plot_freq,
            &result.add_plot_noise,
            &result.add_plot_res_delay,
            &result.add_plot_res_rate,
            &result.header.source_name,
            result.length_sec,
            &result.obs_time,
        )?;

        let tsv_stem = insert_product_before_processing_suffixes(
            add_plot_filepath.to_str().unwrap(),
            "add_plot",
        );
        write_add_plot_tsv(
            &PathBuf::from(format!("{tsv_stem}.tsv")),
            &elapsed_times_f32,
            &result.add_plot_amp,
            &result.add_plot_snr,
            &result.add_plot_phase,
            &result.add_plot_freq,
            &result.add_plot_noise,
            &result.add_plot_res_delay,
            &result.add_plot_res_rate,
        )?;

        let axis: Vec<f64> = elapsed_times_f32
            .iter()
            .map(|&value| value as f64)
            .collect();
        if args.npz {
            let rows = [
                axis.len(),
                result.add_plot_amp.len(),
                result.add_plot_snr.len(),
                result.add_plot_phase.len(),
                result.add_plot_noise.len(),
                result.add_plot_res_delay.len(),
                result.add_plot_res_rate.len(),
            ]
            .into_iter()
            .min()
            .unwrap_or(0);

            let old_flags = [
                "add_plot_amp",
                "add_plot_snr",
                "add_plot_phase",
                "add_plot_noise",
                "add_plot_resdelay",
                "add_plot_resrate",
            ];
            for flag in old_flags {
                let _ = std::fs::remove_file(npz_sidecar_path(&add_plot_filepath, flag));
            }

            let time_s: Vec<f64> = axis[..rows].to_vec();
            let amp_percent: Vec<f64> = result.add_plot_amp[..rows]
                .iter()
                .map(|&value| value as f64)
                .collect();
            let phase_deg: Vec<f64> = result.add_plot_phase[..rows]
                .iter()
                .map(|&value| value as f64)
                .collect();
            let snr: Vec<f64> = result.add_plot_snr[..rows]
                .iter()
                .map(|&value| value as f64)
                .collect();
            let res_delay_sample: Vec<f64> = result.add_plot_res_delay[..rows]
                .iter()
                .map(|&value| value as f64)
                .collect();
            let res_rate_hz: Vec<f64> = result.add_plot_res_rate[..rows]
                .iter()
                .map(|&value| value as f64)
                .collect();
            let noise_percent: Vec<f64> = result.add_plot_noise[..rows]
                .iter()
                .map(|&value| value as f64)
                .collect();
            write_named_real_1d_npz(
                &npz_sidecar_path(&add_plot_filepath, "add_plot"),
                NpyMeta::new(
                    "add_plot",
                    result.header.fft_point.max(0) as u32,
                    result.header.number_of_sector.max(0) as u32,
                ),
                &[
                    ("time_s", &time_s),
                    ("amp_percent", &amp_percent),
                    ("phase_deg", &phase_deg),
                    ("snr", &snr),
                    ("res_delay_sample", &res_delay_sample),
                    ("res_rate_hz", &res_rate_hz),
                    ("noise_percent", &noise_percent),
                ],
            )?;
        }
    }

    Ok(base_filename)
}

fn write_add_plot_tsv(
    output_path: &Path,
    length: &[f32],
    amp: &[f32],
    snr: &[f32],
    phase: &[f32],
    freq: &[f32],
    noise: &[f32],
    res_delay: &[f32],
    res_rate: &[f32],
) -> Result<(), Box<dyn Error>> {
    let rows = [
        length.len(),
        amp.len(),
        snr.len(),
        phase.len(),
        noise.len(),
        res_delay.len(),
        res_rate.len(),
    ]
    .into_iter()
    .min()
    .unwrap_or(0);

    let mut file = File::create(output_path)?;
    writeln!(
        file,
        "# Time\tAmp\tSNR\tPhase\tFrequency\tNoise-level\tRes-Delay\tRes-Rate"
    )?;
    writeln!(
        file,
        "# [s]\t[%]\t-\t[deg]\t[MHz]\t1-sigma[%]\t[sample]\t[Hz]"
    )?;
    for idx in 0..rows {
        let frequency = if freq.len() == rows {
            format!("{:.7}", freq[idx])
        } else {
            "-".to_string()
        };
        writeln!(
            file,
            "{:.5}\t{:.8e}\t{:.1}\t{:.3}\t{}\t{:.5e}\t{:.8}\t{:.8}",
            length[idx],
            amp[idx],
            snr[idx],
            phase[idx],
            frequency,
            noise[idx],
            res_delay[idx],
            res_rate[idx]
        )?;
    }
    Ok(())
}

pub fn add_plot(
    output_path: &str,
    length: &[f32],
    amp: &[f32],
    snr: &[f32],
    phase: &[f32],
    freq: &[f32],
    noise: &[f32],
    res_delay: &[f32],
    res_rate: &[f32],
    source_name: &str,
    len_val_sec: f32,
    obs_start_time: &DateTime<Utc>,
) -> Result<(), Box<dyn std::error::Error>> {
    let phase_unwrapped = utils::unwrap_phase_with_rate(phase, length, res_rate);
    let phase_unwrapped_slice: &[f32] = phase_unwrapped.as_slice();

    let plots = vec![
        (amp, "Amplitude [%]", "amp"),
        (snr, "SNR", "snr"),
        (phase, "Phase [deg]", "phase"),
        (freq, "Peak Frequency [MHz]", "freq"),
        (
            phase_unwrapped_slice,
            "Phase (unwrapped) [deg]",
            "phase_unwrapped",
        ),
        (noise, "Noise Level [%]", "noise"),
        (res_delay, "Residual Delay [sample]", "resdelay"),
        (res_rate, "Residual Rate [Hz]", "resrate"),
    ];

    plot_pool()
        .install(|| {
            plots.par_iter().try_for_each(
                |&(data, y_label, filename_suffix)| -> Result<(), String> {
                    if data.is_empty() {
                        return Ok(());
                    }
                    let output_stem =
                        insert_product_before_processing_suffixes(output_path, filename_suffix);
                    let file_path = format!("{output_stem}.png");
                    let root = PlotBitmap::new(&file_path, (900, 600))
                        .with_legacy_compression(CompressQuality::Low)
                        .into_drawing_area();
                    root.fill(&WHITE).map_err(|error| error.to_string())?;

                    let mut y_min = data.iter().cloned().fold(f32::INFINITY, f32::min);
                    let mut y_max = data.iter().cloned().fold(f32::NEG_INFINITY, f32::max);

                    if filename_suffix == "phase" {
                        y_min = -180.0;
                        y_max = 180.0;
                    } else if (y_max - y_min).abs() <= f32::EPSILON {
                        let margin = (y_min.abs() * 1.0e-6).max(1.0e-6);
                        y_min -= margin;
                        y_max += margin;
                    }

                    let x_range = if length.len() > 1 {
                        *length.first().unwrap()..*length.last().unwrap()
                    } else {
                        let center = length.first().unwrap_or(&0.0);
                        (center - 1.0)..(center + 1.0)
                    };

                    let mut chart = ChartBuilder::on(&root)
                        .caption(
                            format!("{}, length: {:.3} s", source_name, len_val_sec),
                            fringe_font(25),
                        )
                        .margin(10)
                        .x_label_area_size(60)
                        .y_label_area_size(100)
                        .build_cartesian_2d(x_range, y_min..y_max)
                        .map_err(|error| error.to_string())?;

                    chart
                        .configure_mesh()
                        .x_desc(format!(
                            "The elapsed time since {} UT",
                            obs_start_time.format("%Y/%j %H:%M:%S")
                        ))
                        .y_desc(y_label)
                        .x_label_formatter(&|v| format!("{:.0}", v))
                        .y_label_formatter(&|v| {
                            if matches!(filename_suffix, "phase" | "snr") {
                                format!("{:.0}", v)
                            } else if matches!(filename_suffix, "resdelay" | "freq") {
                                format!("{:.3}", v)
                            } else if filename_suffix == "resrate" {
                                format!("{:.2e}", v)
                            } else {
                                format!("{:.1e}", v)
                            }
                        })
                        .y_labels(if filename_suffix == "phase" { 7 } else { 5 })
                        .x_max_light_lines(0)
                        .y_max_light_lines(0)
                        .label_style(fringe_font(25))
                        .draw()
                        .map_err(|error| error.to_string())?;

                    chart
                        .draw_series(PointSeries::of_element(
                            length.iter().zip(data.iter()).map(|(x, y)| (*x, *y)),
                            5,
                            GREEN,
                            &|c, s, st| EmptyElement::at(c) + Circle::new((0, 0), s, st.filled()),
                        ))
                        .map_err(|error| error.to_string())?;

                    root.present().map_err(|error| error.to_string())?;
                    drop(chart);
                    drop(root);
                    Ok(())
                },
            )
        })
        .map_err(|error| -> Box<dyn std::error::Error> { error.into() })?;

    Ok(())
}

pub fn cumulate_plot(
    cumulate_len: &[f32],
    cumulate_snr: &[f32],
    cumulate_path: &std::path::Path,
    header: &crate::header::CorHeader,
    label: &[&str],
    obs_time: &chrono::DateTime<chrono::Utc>,
    cumulate_arg: i32,
    in_beam: bool,
    is_rfi_filtered: bool,
    is_bandpass_corrected: bool,
    is_spike34m_corrected: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut base_filename = crate::output::generate_output_names(
        header,
        obs_time,
        label,
        is_rfi_filtered,
        false,
        is_bandpass_corrected,
        cumulate_arg,
    );
    if is_spike34m_corrected && !base_filename.ends_with("_spike34") {
        base_filename.push_str("_spike34");
    }
    if in_beam && !base_filename.ends_with("_inbeam") {
        base_filename.push_str("_inbeam");
    }
    let product = format!("{}_cumulate{}", header.source_name, cumulate_arg);
    let output_stem = insert_product_before_processing_suffixes(&base_filename, &product);
    let cumulate_filename = format!("{output_stem}.png");
    let cumulate_filepath = cumulate_path.join(cumulate_filename);

    let root = PlotBitmap::new(&cumulate_filepath, (900, 600))
        .with_legacy_compression(CompressQuality::Low)
        .into_drawing_area();
    root.fill(&WHITE)?;

    // Determine the Y-axis range dynamically
    let data_min_snr = cumulate_snr
        .iter()
        .cloned()
        .filter(|&x| x > 0.0)
        .fold(f32::INFINITY, f32::min);
    let data_max_snr = *cumulate_snr
        .iter()
        .max_by(|a, b| a.partial_cmp(b).unwrap())
        .unwrap_or(&100.0);

    let y_axis_start = if data_min_snr.is_finite() && data_min_snr > 0.0 {
        // Calculate the nearest power of 10 below the minimum data point
        10.0_f32.powf(data_min_snr.log10().floor())
    } else {
        // Fallback if data is empty or contains no positive values
        1.0
    };
    let y_axis_end = data_max_snr * 1.05;

    let mut chart = ChartBuilder::on(&root)
        .margin(10)
        .x_label_area_size(60)
        .y_label_area_size(100)
        .build_cartesian_2d(
            (*cumulate_len.first().unwrap()..*cumulate_len.last().unwrap()).log_scale(),
            (y_axis_start..y_axis_end).log_scale(),
        )?;

    chart
        .configure_mesh()
        .x_desc("Integration Time [s]")
        .y_desc("S/N ")
        .x_label_formatter(&|v| format!("{:.0}", v))
        .y_label_formatter(&|v| format!("{:.0}", v))
        .x_labels(10)
        .y_labels(10)
        .label_style(fringe_font(25))
        .max_light_lines(9)
        .light_line_style(BLACK.mix(0.15))
        .draw()?;

    chart
        .draw_series(
            LineSeries::new(
                cumulate_len
                    .iter()
                    .zip(cumulate_snr.iter())
                    .map(|(x, y)| (*x, *y)),
                GREEN.filled(),
            )
            .point_size(5),
        )
        .unwrap();

    // Power-law fitting on log-log scale: y = a * x^b
    if cumulate_len.len() >= 2 {
        let ln_x: Vec<f64> = cumulate_len
            .iter()
            .filter(|&&v| v > 0.0)
            .map(|&v| (v as f64).ln())
            .collect();
        let ln_y: Vec<f64> = cumulate_snr
            .iter()
            .zip(cumulate_len.iter())
            .filter_map(|(&y, &x)| {
                if x > 0.0 && y > 0.0 {
                    Some((y as f64).ln())
                } else {
                    None
                }
            })
            .collect();
        if ln_x.len() == ln_y.len() && ln_x.len() >= 2 {
            let n = ln_x.len() as f64;
            let mean_x = ln_x.iter().sum::<f64>() / n;
            let mean_y = ln_y.iter().sum::<f64>() / n;
            let cov_xy = ln_x
                .iter()
                .zip(ln_y.iter())
                .map(|(x, y)| (x - mean_x) * (y - mean_y))
                .sum::<f64>();
            let var_x = ln_x
                .iter()
                .map(|x| (x - mean_x) * (x - mean_x))
                .sum::<f64>();
            if var_x > 0.0 {
                let b_fit = cov_xy / var_x;
                let a_fit = (mean_y - b_fit * mean_x).exp();
                let x_min = *cumulate_len.first().unwrap() as f64;
                let x_max = *cumulate_len.last().unwrap() as f64;
                let fit_series = LineSeries::new(
                    (0..200).map(|i| {
                        let t = i as f64 / 199.0;
                        let x = x_min * (x_max / x_min).powf(t);
                        let y = a_fit * x.powf(b_fit);
                        (x as f32, y as f32)
                    }),
                    &RED,
                );
                chart
                    .draw_series(fit_series)?
                    .label(format!("fit: y = {:.2e} x^{:.3}", a_fit, b_fit));

                // Reference line with b = 0.5, forced to pass the first point
                let a_ref = (cumulate_snr[0] as f64) / (cumulate_len[0] as f64).powf(0.5);
                let ref_series = LineSeries::new(
                    (0..200).map(|i| {
                        let t = i as f64 / 199.0;
                        let x = x_min * (x_max / x_min).powf(t);
                        let y = a_ref * x.powf(0.5);
                        (x as f32, y as f32)
                    }),
                    &BLUE,
                );
                chart
                    .draw_series(ref_series)?
                    .label(format!("b=0.5: y = {:.2e} x^{:.1}", a_ref, 0.5));

                chart
                    .configure_series_labels()
                    .background_style(WHITE.mix(0.8))
                    .border_style(BLACK)
                    .label_font(("sans-serif", 18).into_font())
                    .draw()?;
            }
        }
    }

    root.present()?;
    Ok(())
}

pub fn phase_reference_plot(
    cal_times: &[DateTime<Utc>],
    original_cal_phases: &[f32],
    fitted_cal_phases: &[f32],
    target_times: &[DateTime<Utc>],
    original_target_phases: &[f32],
    residual_target_phases: &[f32],
    output_path: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let root = PlotBitmap::new(output_path, (900, 600))
        .with_legacy_compression(CompressQuality::Low)
        .into_drawing_area();
    root.fill(&WHITE)?;

    let all_times: Vec<&DateTime<Utc>> = cal_times.iter().chain(target_times.iter()).collect();
    if all_times.is_empty() {
        println!("Warning: No data to plot in phase_reference_plot.");
        root.present()?;
        return Ok(());
    }
    let mut x_min = **all_times.iter().min().unwrap();
    let mut x_max = **all_times.iter().max().unwrap();

    if x_max == x_min {
        let duration = chrono::Duration::seconds(1);
        x_min -= duration;
        x_max += duration;
    }

    // Determine y-axis range from all relevant phase data
    let all_phases: Vec<f32> = original_cal_phases
        .iter()
        .chain(fitted_cal_phases.iter())
        .chain(original_target_phases.iter())
        .chain(residual_target_phases.iter())
        .cloned()
        .collect();

    let y_min = all_phases.iter().cloned().fold(f32::INFINITY, f32::min);
    let y_max = all_phases.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let y_range_padding = (y_max - y_min) * 0.1;

    let mut chart = ChartBuilder::on(&root)
        //.caption("Phase Reference Plot", ("sans-serif", 40).into_font())
        .margin(10)
        .x_label_area_size(60)
        .y_label_area_size(100)
        .build_cartesian_2d(
            x_min.timestamp_millis() as f64 / 1000.0..x_max.timestamp_millis() as f64 / 1000.0,
            (y_min - y_range_padding)..(y_max + y_range_padding),
        )?;

    chart
        .configure_mesh()
        .x_desc("Time [UTC]")
        .y_desc("Phase [deg]")
        .x_max_light_lines(0)
        .y_max_light_lines(0)
        .light_line_style(TRANSPARENT)
        .x_label_formatter(&|ts| {
            chrono::Utc
                .timestamp_opt(*ts as i64, 0)
                .unwrap()
                .format("%H:%M:%S")
                .to_string()
        })
        .y_label_formatter(&|v| format!("{:.0}", v))
        .y_labels(7)
        .label_style(("sans-serif", 25).into_font())
        .draw()?;

    // 1. Original Calibrator Phase (Red Points)
    chart
        .draw_series(PointSeries::of_element(
            cal_times
                .iter()
                .zip(original_cal_phases.iter())
                .map(|(x, y)| (x.timestamp_millis() as f64 / 1000.0, *y)),
            5,
            &RED,
            &|c, s, st| Circle::new(c, s, st.filled()),
        ))?
        .label("Calibrator (Original)")
        .legend(|(x, y)| Circle::new((x, y), 5, RED.filled()));

    // 2. Fitted Calibrator Phase (Blue Line)
    if !fitted_cal_phases.is_empty() {
        chart
            .draw_series(LineSeries::new(
                cal_times
                    .iter()
                    .zip(fitted_cal_phases.iter())
                    .map(|(x, y)| (x.timestamp_millis() as f64 / 1000.0, *y)),
                &BLUE,
            ))?
            .label("Calibrator (Fitted)")
            .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 20, y)], BLUE.filled()));
    }

    // 3. Original Target Phase (Green Circles)
    chart
        .draw_series(PointSeries::of_element(
            target_times
                .iter()
                .zip(original_target_phases.iter())
                .map(|(x, y)| (x.timestamp_millis() as f64 / 1000.0, *y)),
            5,
            &GREEN,
            &|c, s, st| Circle::new(c, s, st.filled()),
        ))?
        .label("Target (Original)")
        .legend(|(x, y)| Circle::new((x, y), 5, GREEN.filled()));

    // 4. Residual Phases from Calibrator Fit (Black Circles)
    chart
        .draw_series(PointSeries::of_element(
            target_times
                .iter()
                .zip(residual_target_phases.iter())
                .map(|(x, y)| (x.timestamp_millis() as f64 / 1000.0, *y)),
            5,
            &BLACK,
            &|c, s, st| Circle::new(c, s, st.filled()),
        ))?
        .label("Residual (Calibrator Fit)")
        .legend(|(x, y)| Circle::new((x, y), 5, BLACK.filled()));

    chart
        .configure_series_labels()
        .background_style(WHITE.mix(0.8))
        .border_style(BLACK)
        .draw()?;

    root.present()?;
    Ok(())
}

pub fn plot_allan_deviation(
    output_path: &str,
    data: &[(f32, f32)],
    source_name: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let root = PlotBitmap::new(output_path, (900, 600))
        .with_legacy_compression(CompressQuality::Low)
        .into_drawing_area();
    root.fill(&WHITE)?;

    if data.is_empty() {
        root.present()?;
        return Ok(());
    }

    let (min_tau, max_tau) = data
        .iter()
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(min, max), (t, _)| {
            (min.min(*t), max.max(*t))
        });
    let (min_adev, max_adev) = data
        .iter()
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(min, max), (_, a)| {
            (min.min(*a), max.max(*a))
        });

    let mut chart = ChartBuilder::on(&root)
        .caption(
            format!("Allan Deviation for {}", source_name),
            ("sans-serif", 25).into_font(),
        )
        .margin(10)
        .x_label_area_size(60)
        .y_label_area_size(100)
        .build_cartesian_2d(
            (min_tau..max_tau).log_scale(),
            (min_adev..max_adev * 1.1).log_scale(),
        )?;

    chart
        .configure_mesh()
        .x_desc("Averaging Time (τ) [s]")
        .y_desc("Allan Deviation (σ_y(τ))")
        .x_labels(10)
        .y_labels(10)
        .label_style(("sans-serif", 25).into_font())
        .draw()?;

    chart.draw_series(LineSeries::new(data.iter().map(|(t, a)| (*t, *a)), &RED))?;
    chart.draw_series(PointSeries::of_element(
        data.iter().map(|(t, a)| (*t, *a)),
        5,
        &RED,
        &|c, s, st| Circle::new(c, s, st.filled()),
    ))?;

    root.present()?;
    Ok(())
}

pub fn plot_acel_search_result<P: AsRef<Path>>(
    output_path: P,
    times: &[f64],
    observed: &[f64],
    fitted: Option<&[f64]>,
    residuals: Option<&[f64]>,
    title: &str,
    y_label: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    if times.is_empty() || observed.is_empty() {
        println!("Warning: No data to plot for {}.", title);
        return Ok(());
    }

    let mut min_time = f64::INFINITY;
    let mut max_time = f64::NEG_INFINITY;
    let mut min_val = f64::INFINITY;
    let mut max_val = f64::NEG_INFINITY;

    for (&t, &y) in times.iter().zip(observed.iter()) {
        min_time = min_time.min(t);
        max_time = max_time.max(t);
        min_val = min_val.min(y);
        max_val = max_val.max(y);
    }

    if let Some(fit) = fitted {
        for &y in fit {
            min_val = min_val.min(y);
            max_val = max_val.max(y);
        }
    }

    if (max_time - min_time).abs() < f64::EPSILON {
        max_time = min_time + 1.0;
    }
    if (max_val - min_val).abs() < f64::EPSILON {
        max_val += 1.0;
        min_val -= 1.0;
    } else {
        let pad = (max_val - min_val).abs() * 0.08;
        max_val += pad;
        min_val -= pad;
    }

    let rate_like = y_label.contains("Rate");
    let left_formatter = move |v: &f64| {
        if rate_like {
            format!("{:.2e}", v)
        } else {
            format!("{:.2}", v)
        }
    };
    let right_formatter = move |v: &f64| {
        if rate_like {
            format!("{:.2e}", v)
        } else {
            format!("{:.2}", v)
        }
    };

    let root = PlotBitmap::new(output_path.as_ref(), (900, 600))
        .with_legacy_compression(CompressQuality::Low)
        .into_drawing_area();
    root.fill(&WHITE)?;

    if let Some(res) = residuals.filter(|r| !r.is_empty()) {
        let mut min_res = f64::INFINITY;
        let mut max_res = f64::NEG_INFINITY;
        for &y in res {
            min_res = min_res.min(y);
            max_res = max_res.max(y);
        }
        if (max_res - min_res).abs() < f64::EPSILON {
            max_res += 1.0;
            min_res -= 1.0;
        } else {
            let pad = (max_res - min_res).abs() * 0.12;
            max_res += pad;
            min_res -= pad;
        }

        let mut chart = ChartBuilder::on(&root)
            .caption(title, ("sans-serif", 25).into_font())
            .margin(10)
            .x_label_area_size(60)
            .y_label_area_size(100)
            .right_y_label_area_size(100)
            .build_cartesian_2d(min_time..max_time, min_val..max_val)?
            .set_secondary_coord(min_time..max_time, min_res..max_res);

        chart
            .configure_mesh()
            .x_desc("Time [s]")
            .y_desc(y_label)
            .x_label_formatter(&|v| format!("{:.0}", v))
            .y_label_formatter(&left_formatter)
            .x_labels(10)
            .y_labels(10)
            .x_max_light_lines(0)
            .y_max_light_lines(0)
            .label_style(("sans-serif", 20).into_font())
            .draw()?;

        chart
            .configure_secondary_axes()
            .y_desc(format!("Residual ({})", y_label))
            .y_label_formatter(&right_formatter)
            .label_style(("sans-serif", 20).into_font())
            .draw()?;

        chart
            .draw_series(PointSeries::of_element(
                times.iter().zip(observed.iter()).map(|(&t, &y)| (t, y)),
                3,
                &BLUE,
                &|c, s, st| Circle::new(c, s, st.filled()),
            ))?
            .label("Observed")
            .legend(|(x, y)| Circle::new((x, y), 4, BLUE.filled()));

        if let Some(fit) = fitted {
            chart
                .draw_series(LineSeries::new(
                    times.iter().zip(fit.iter()).map(|(&t, &y)| (t, y)),
                    &RED,
                ))?
                .label("Fitted")
                .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 20, y)], RED));
        }

        chart
            .draw_secondary_series(LineSeries::new(
                times.iter().zip(res.iter()).map(|(&t, &y)| (t, y)),
                &GREEN,
            ))?
            .label("Residual (right)")
            .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 20, y)], GREEN));

        chart
            .configure_series_labels()
            .background_style(WHITE.mix(0.8))
            .border_style(BLACK)
            .label_font(("sans-serif", 18).into_font())
            .draw()?;
    } else {
        let mut chart = ChartBuilder::on(&root)
            .caption(title, ("sans-serif", 25).into_font())
            .margin(10)
            .x_label_area_size(60)
            .y_label_area_size(100)
            .build_cartesian_2d(min_time..max_time, min_val..max_val)?;

        chart
            .configure_mesh()
            .x_desc("Time [s]")
            .y_desc(y_label)
            .x_label_formatter(&|v| format!("{:.0}", v))
            .y_label_formatter(&left_formatter)
            .x_labels(10)
            .y_labels(10)
            .x_max_light_lines(0)
            .y_max_light_lines(0)
            .label_style(("sans-serif", 20).into_font())
            .draw()?;

        chart
            .draw_series(PointSeries::of_element(
                times.iter().zip(observed.iter()).map(|(&t, &y)| (t, y)),
                3,
                &BLUE,
                &|c, s, st| Circle::new(c, s, st.filled()),
            ))?
            .label("Observed")
            .legend(|(x, y)| Circle::new((x, y), 4, BLUE.filled()));

        if let Some(fit) = fitted {
            chart
                .draw_series(LineSeries::new(
                    times.iter().zip(fit.iter()).map(|(&t, &y)| (t, y)),
                    &RED,
                ))?
                .label("Fitted")
                .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 20, y)], RED));
        }

        chart
            .configure_series_labels()
            .background_style(WHITE.mix(0.8))
            .border_style(BLACK)
            .label_font(("sans-serif", 18).into_font())
            .draw()?;
    }

    root.present()?;
    Ok(())
}

pub fn plot_sky_map<P: AsRef<Path>>(
    output_path: P,
    map_data: &ndarray::Array2<f32>,
    cell_size_rad: f64,
    max_x_idx: usize,
    max_y_idx: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    plot_sky_map_candidate(
        output_path,
        map_data,
        cell_size_rad,
        Some((max_x_idx, max_y_idx)),
    )
}

pub(crate) fn plot_sky_map_candidate<P: AsRef<Path>>(
    output_path: P,
    map_data: &ndarray::Array2<f32>,
    cell_size_rad: f64,
    peak: Option<(usize, usize)>,
) -> Result<(), Box<dyn std::error::Error>> {
    let (height, width) = map_data.dim();
    // Define a fixed output image size for consistent plot appearance
    let backend_width = 1024;
    let backend_height = 800;
    let root = PlotBitmap::new(output_path.as_ref(), (backend_width, backend_height))
        .with_legacy_compression(CompressQuality::Low)
        .into_drawing_area();
    root.fill(&WHITE)?;

    let (main_area, colorbar_area) = root.split_horizontally(backend_width - 120);

    let max_val = map_data.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    let min_val = map_data.iter().fold(f32::INFINITY, |a, &b| a.min(b));

    let rad_to_mas = 180.0 / PI * 3600.0 * 1_000.0;
    let cell = cell_size_rad * rad_to_mas;
    let l = |x: f64| (x - (width / 2) as f64) * cell;
    let m = |y: f64| ((height / 2) as f64 - y) * cell;
    let l_range = l(width as f64 - 0.5)..l(-0.5);
    let m_range = m(height as f64 - 0.5)..m(-0.5);

    let mut chart = ChartBuilder::on(&main_area)
        .x_label_area_size(65)
        .y_label_area_size(80)
        .margin(10)
        .caption("Fringe Rate Map", ("sans-serif", 25))
        .build_cartesian_2d(l_range.clone(), m_range.clone())?;

    chart
        .configure_mesh()
        .x_desc("l (east, mas)")
        .y_desc("m (north, mas)")
        .x_label_formatter(&|x| format!("{:.0}", x))
        .y_label_formatter(&|y| format!("{:.0}", y))
        .label_style(("sans-serif", 30))
        .draw()?;

    // Rasterize the map at the plot area's pixel size instead of drawing every cell.
    let (plot_x, plot_y) = chart.plotting_area().get_pixel_range();
    let bitmap_width = plot_x.len().max(1) as u32;
    let bitmap_height = plot_y.len().max(1) as u32;
    let heatmap_buffer = rasterize_rgb_grid(
        bitmap_width,
        bitmap_height,
        width,
        height,
        true,
        false,
        |x, y| {
            let value = map_data[[y, x]];
            let mut norm_val = if max_val > min_val {
                (value - min_val) / (max_val - min_val)
            } else {
                0.0
            };
            if norm_val.is_nan() {
                norm_val = 0.0;
            }
            ViridisRGB.get_color(norm_val.clamp(0.0, 1.0) as f64).rgb()
        },
    );
    let bitmap = BitMapElement::<_, RGBPixel>::with_owned_buffer(
        (l_range.start, m_range.end),
        (bitmap_width, bitmap_height),
        heatmap_buffer,
    )
    .ok_or("failed to create sky-map bitmap")?;
    chart.draw_series(std::iter::once(bitmap))?;

    // Add a white 'X' mark at (0,0)
    chart.draw_series(PointSeries::of_element(
        vec![(0.0, 0.0)],                                 // Center of the 'X'
        10,                                               // Size of the 'X'
        &WHITE,                                           // Color of the 'X'
        &|c, s, st| Cross::new(c, s, st.stroke_width(2)), // Draw a cross
    ))?;

    if let Some((x, y)) = peak {
        chart.draw_series(PointSeries::of_element(
            vec![(l(x as f64), m(y as f64))],
            10,
            &RED,
            &|c, s, st| Cross::new(c, s, st.stroke_width(2)),
        ))?;
    }

    // Draw color bar
    let mut colorbar_chart = ChartBuilder::on(&colorbar_area)
        .margin(20)
        .set_label_area_size(LabelAreaPosition::Right, 40)
        .build_cartesian_2d(0f32..1f32, min_val..max_val)?;

    colorbar_chart
        .configure_mesh()
        .disable_x_mesh()
        .disable_x_axis()
        .y_label_formatter(&|y| format!("{:.1e}", y))
        .y_label_style(("sans-serif", 20))
        .draw()?;

    let color_map = ViridisRGB;
    colorbar_chart.draw_series((0..200).map(|y| {
        let y_val = min_val + (max_val - min_val) * y as f32 / 199.0;
        let mut norm_val = if max_val > min_val {
            (y_val - min_val) / (max_val - min_val)
        } else {
            0.0
        };
        if norm_val.is_nan() {
            norm_val = 0.0;
        }
        norm_val = norm_val.clamp(0.0, 1.0);
        let color = color_map.get_color(norm_val as f64);
        Rectangle::new(
            [(0.0, y_val), (1.0, y_val + (max_val - min_val) / 199.0)],
            color.filled(),
        )
    }))?;

    root.present()?;
    Ok(())
}

pub fn plot_dynamic_spectrum_freq<S: Data<Elem = Complex<f32>>>(
    output_path: &str,
    spectrum_array: &ArrayBase<S, Ix2>,
    header: &crate::header::CorHeader,
    obs_time: &DateTime<Utc>,
    _length: i32,
    _effective_integration_time: f32,
) -> Result<(), Box<dyn std::error::Error>> {
    let (time_samples, freq_channels) = spectrum_array.dim();

    let width = 1200;
    let height = 1000;
    let root = PlotBitmap::new(output_path, (width, height))
        .with_legacy_compression(CompressQuality::High)
        .into_drawing_area();
    root.fill(&WHITE)?;

    let (upper, lower) = root.split_vertically(height / 2);

    let freq_range = 0..freq_channels;
    let time_range = 0..time_samples;

    // --- Amplitude Heatmap ---
    let spectrum = spectrum_array.view();
    let (min_amp, max_amp) =
        spectrum
            .iter()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), z| {
                let value = z.norm();
                (lo.min(value), hi.max(value))
            });

    let mut amp_chart = ChartBuilder::on(&upper)
        .caption(
            format!(
                "Dynamic Spectrum (Amplitude) - {} - {}",
                header.source_name,
                obs_time.format("%Y-%m-%d %H:%M:%S")
            ),
            ("sans-serif", 20),
        )
        .margin(10)
        .x_label_area_size(5)
        .y_label_area_size(100)
        .build_cartesian_2d(freq_range.clone(), time_range.clone())?;

    amp_chart
        .configure_mesh()
        .y_desc("Time [PP]")
        //.x_desc("Frequency [channels]")
        .label_style(("sans-serif", 25).into_font())
        .draw()?;

    let (plot_x, plot_y) = amp_chart.plotting_area().get_pixel_range();
    let bitmap_width = plot_x.len().max(1) as u32;
    let bitmap_height = plot_y.len().max(1) as u32;
    let amplitude_buffer = rasterize_rgb_grid(
        bitmap_width,
        bitmap_height,
        freq_channels,
        time_samples,
        false,
        true,
        |x, y| {
            let value = spectrum[[y, x]].norm();
            let norm_val = if max_amp > min_amp {
                (value - min_amp) / (max_amp - min_amp)
            } else {
                0.0
            };
            ViridisRGB.get_color(norm_val.clamp(0.0, 1.0)).rgb()
        },
    );
    let amplitude_bitmap = BitMapElement::<_, RGBPixel>::with_owned_buffer(
        (0, time_samples),
        (bitmap_width, bitmap_height),
        amplitude_buffer,
    )
    .ok_or("failed to create dynamic-spectrum amplitude bitmap")?;
    amp_chart.draw_series(std::iter::once(amplitude_bitmap))?;

    // --- Phase Heatmap ---
    let mut phase_chart = ChartBuilder::on(&lower)
        .caption(
            format!(
                "Dynamic Spectrum (Phase) - {} - {}",
                header.source_name,
                obs_time.format("%Y-%m-%d %H:%M:%S")
            ),
            ("sans-serif", 20),
        )
        .margin(10)
        .x_label_area_size(55)
        .y_label_area_size(100)
        .build_cartesian_2d(freq_range.clone(), time_range.clone())?;

    phase_chart
        .configure_mesh()
        .y_desc("Time [PP]")
        .x_desc("Frequency [channels]")
        .label_style(("sans-serif", 25).into_font())
        .draw()?;

    let (plot_x, plot_y) = phase_chart.plotting_area().get_pixel_range();
    let bitmap_width = plot_x.len().max(1) as u32;
    let bitmap_height = plot_y.len().max(1) as u32;
    let phase_buffer = rasterize_rgb_grid(
        bitmap_width,
        bitmap_height,
        freq_channels,
        time_samples,
        false,
        true,
        |x, y| {
            let normalized = (safe_arg(&spectrum[[y, x]]).to_degrees() + 180.0) / 360.0;
            ViridisRGB
                .get_color((normalized as f64).clamp(0.0, 1.0))
                .rgb()
        },
    );
    let phase_bitmap = BitMapElement::<_, RGBPixel>::with_owned_buffer(
        (0, time_samples),
        (bitmap_width, bitmap_height),
        phase_buffer,
    )
    .ok_or("failed to create dynamic-spectrum phase bitmap")?;
    phase_chart.draw_series(std::iter::once(phase_bitmap))?;

    root.present()?;
    Ok(())
}

pub fn plot_dynamic_spectrum_lag(
    output_path: &str,
    lag_data: &Array2<f32>,
    header: &crate::header::CorHeader,
    obs_time: &DateTime<Utc>,
    _length: i32,
    _effective_integration_time: f32,
) -> Result<(), Box<dyn std::error::Error>> {
    let (time_samples, lag_samples) = lag_data.dim();

    let width = 1200;
    let height = 600;
    let root = PlotBitmap::new(output_path, (width, height))
        .with_legacy_compression(CompressQuality::High)
        .into_drawing_area();
    root.fill(&WHITE)?;

    let lag_range_min = -(lag_samples as i32 / 2);
    let lag_range_max = lag_samples as i32 / 2;
    let lag_range = lag_range_min..lag_range_max;
    let time_range = 0..time_samples;

    let max_val = lag_data.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    let min_val = lag_data.iter().fold(f32::INFINITY, |a, &b| a.min(b));

    let mut chart = ChartBuilder::on(&root)
        .caption(
            format!(
                "Dynamic Spectrum (Time Lag) - {} - {}",
                header.source_name,
                obs_time.format("%Y-%m-%d %H:%M:%S")
            ),
            ("sans-serif", 20),
        )
        .margin(10)
        .x_label_area_size(55)
        .y_label_area_size(100)
        .build_cartesian_2d(lag_range.clone(), time_range.clone())?;

    chart
        .configure_mesh()
        .y_desc("Time [PP]")
        .x_desc("Lag [samples]")
        .label_style(("sans-serif", 25).into_font())
        .draw()?;

    let (plot_x, plot_y) = chart.plotting_area().get_pixel_range();
    let bitmap_width = plot_x.len().max(1) as u32;
    let bitmap_height = plot_y.len().max(1) as u32;
    let heatmap_buffer = rasterize_rgb_grid(
        bitmap_width,
        bitmap_height,
        lag_samples,
        time_samples,
        false,
        true,
        |x, y| {
            let value = lag_data[[y, x]];
            let norm_val = if max_val > min_val {
                (value - min_val) / (max_val - min_val)
            } else {
                0.0
            };
            ViridisRGB.get_color(norm_val.clamp(0.0, 1.0) as f64).rgb()
        },
    );
    let bitmap = BitMapElement::<_, RGBPixel>::with_owned_buffer(
        (lag_range_min, time_samples),
        (bitmap_width, bitmap_height),
        heatmap_buffer,
    )
    .ok_or("failed to create dynamic-spectrum lag bitmap")?;
    chart.draw_series(std::iter::once(bitmap))?;

    root.present()?;
    Ok(())
}

fn gaussian_blur_2d(data: &[Vec<f32>], sigma: f32) -> std::borrow::Cow<'_, [Vec<f32>]> {
    if sigma <= 0.0 {
        return std::borrow::Cow::Borrowed(data);
    }

    let rows = data.len();
    if rows == 0 {
        return std::borrow::Cow::Borrowed(data);
    }
    let cols = data[0].len();
    if cols == 0 {
        return std::borrow::Cow::Borrowed(data);
    }

    let kernel_radius = (sigma * 3.0).ceil() as usize;
    let kernel_size = 2 * kernel_radius + 1;
    let mut kernel = vec![0.0; kernel_size];
    let mut kernel_sum = 0.0;

    for (i, value) in kernel.iter_mut().enumerate() {
        let x = i as f32 - kernel_radius as f32;
        *value = (-0.5 * (x / sigma).powi(2)).exp();
        kernel_sum += *value;
    }

    for value in &mut kernel {
        *value /= kernel_sum;
    }

    let mut blurred_data = vec![vec![0.0; cols]; rows];
    let mut temp_data = vec![vec![0.0; cols]; rows];

    // Apply horizontal blur
    for (r, row) in data.iter().enumerate() {
        for (c, cell) in temp_data[r].iter_mut().enumerate() {
            let mut sum = 0.0;
            for (k_idx, &kernel_value) in kernel.iter().enumerate() {
                let col_idx = (c as isize + k_idx as isize - kernel_radius as isize)
                    .clamp(0, cols as isize - 1) as usize;
                sum += row[col_idx] * kernel_value;
            }
            *cell = sum;
        }
    }

    // Apply vertical blur
    for (r, row) in blurred_data.iter_mut().enumerate() {
        for (c, cell) in row.iter_mut().enumerate() {
            let mut sum = 0.0;
            for (k_idx, &kernel_value) in kernel.iter().enumerate() {
                let row_idx = (r as isize + k_idx as isize - kernel_radius as isize)
                    .clamp(0, rows as isize - 1) as usize;
                sum += temp_data[row_idx][c] * kernel_value;
            }
            *cell = sum;
        }
    }

    std::borrow::Cow::Owned(blurred_data)
}

fn draw_heatmap_with_colorbar(
    area: &DrawingArea<PlotBitmap<'_>, Shift>,
    (rows, cols): (usize, usize),
    sample: impl Fn(usize, usize) -> f32 + Sync,
    x_desc: &str,
    y_desc: &str,
    y_label_formatter: impl Fn(&usize) -> String,
    color_bar_title: &str,
    min_val: f32,
    max_val: f32,
    num_color_bar_labels: usize,
    color_value_normalizer: impl Fn(f32) -> f64 + Sync,
    color_bar_label_formatter: impl Fn(f32) -> String,
    spike_channels: &[usize],
) -> Result<(), Box<dyn std::error::Error>> {
    let (area_width, _area_height) = area.dim_in_pixel();
    let color_bar_area_width: u32 = 150;
    let chart_width = area_width.saturating_sub(color_bar_area_width);

    area.fill(&WHITE)?;

    let (chart_area, color_bar_area) = area.split_horizontally(chart_width);

    let top_margin = 10;
    let bottom_margin = 10;
    let x_label_area_size = 35;
    let y_label_area_size = 45;

    let mut chart = ChartBuilder::on(&chart_area)
        //.caption(title, ("sans-serif", 20).into_font())
        .margin_top(top_margin)
        .margin_bottom(bottom_margin)
        .margin_left(10)
        .margin_right(10)
        .x_label_area_size(x_label_area_size)
        .y_label_area_size(y_label_area_size)
        .build_cartesian_2d(0..cols, 0..rows)?;

    chart
        .configure_mesh()
        .x_desc(x_desc)
        .y_desc(y_desc)
        .x_label_style(("sans-serif", 18).into_font())
        .y_label_style(("sans-serif", 18).into_font())
        .x_label_formatter(&|v| format!("{v}"))
        .y_label_formatter(&y_label_formatter)
        .draw()?;

    let (plot_x, plot_y) = chart.plotting_area().get_pixel_range();
    let bitmap_width = plot_x.len().max(1) as u32;
    let bitmap_height = plot_y.len().max(1) as u32;
    let heatmap_buffer = rasterize_rgb_grid(
        bitmap_width,
        bitmap_height,
        cols,
        rows,
        false,
        true,
        |column, row| {
            let normalized = color_value_normalizer(sample(row, column)).clamp(0.0, 1.0);
            ViridisRGB.get_color(normalized).rgb()
        },
    );
    let bitmap = BitMapElement::<_, RGBPixel>::with_owned_buffer(
        (0, rows),
        (bitmap_width, bitmap_height),
        heatmap_buffer,
    )
    .ok_or("failed to create spectrum heatmap bitmap")?;
    chart.draw_series(std::iter::once(bitmap))?;

    let dash_len = (rows / 60).max(3);
    let gap_len = dash_len;
    chart.draw_series(
        spike_channels
            .iter()
            .copied()
            .filter(|&channel| channel < cols)
            .flat_map(|channel| {
                (0..rows).step_by(dash_len + gap_len).map(move |y0| {
                    let y1 = (y0 + dash_len).min(rows);
                    PathElement::new(vec![(channel, y0), (channel, y1)], WHITE.stroke_width(2))
                })
            }),
    )?;

    // Draw color bar aligned with plotting area height
    if num_color_bar_labels == 0 {
        return Ok(());
    }
    let color_bar_left_pad: u32 = 12;
    let color_bar_width: u32 = 30;
    let axis_bottom_pad = bottom_margin + x_label_area_size;

    let (_, remainder_area) = color_bar_area.split_horizontally(color_bar_left_pad);
    let (bar_strip_raw, label_strip_raw) = if remainder_area.dim_in_pixel().0 > color_bar_width {
        remainder_area.split_horizontally(color_bar_width)
    } else {
        let width = remainder_area.dim_in_pixel().0;
        remainder_area.split_horizontally(width)
    };
    let bar_strip = bar_strip_raw.margin(top_margin as u32, axis_bottom_pad as u32, 0, 0);
    let label_strip = label_strip_raw.margin(top_margin as u32, axis_bottom_pad as u32, 6, 0);

    let (bar_strip_width, bar_strip_height) = bar_strip.dim_in_pixel();
    if bar_strip_height == 0 {
        return Ok(());
    }
    let height_norm = (bar_strip_height.saturating_sub(1)).max(1) as f64;

    for i in 0..bar_strip_height as i32 {
        let frac = 1.0 - (i as f64 / height_norm);
        let color = ViridisRGB.get_color(frac);
        bar_strip.draw(&Rectangle::new(
            [(0, i), (bar_strip_width as i32, i + 1)],
            color.filled(),
        ))?;
    }

    let step = std::cmp::max(1, bar_strip_height / 80);
    let mut label_count = std::cmp::max(5usize, step as usize);
    if label_count == 1 {
        label_count = 2;
    }
    for i in 0..label_count {
        let frac = if label_count <= 1 {
            0.0
        } else {
            i as f64 / (label_count - 1) as f64
        };
        let value = min_val + (max_val - min_val) * (1.0 - frac as f32);
        let y_pos = ((1.0 - frac) * height_norm).round() as i32;
        label_strip.draw_text(
            &color_bar_label_formatter(value),
            &TextStyle::from(("sans-serif", 18).into_font()).color(&BLACK),
            (4, y_pos - 9),
        )?;
    }

    let (label_strip_width, _) = label_strip.dim_in_pixel();
    let title_x = (label_strip_width as i32 - 34).max(24);
    label_strip.draw_text(
        color_bar_title,
        &TextStyle::from(("sans-serif", 18).into_font())
            .color(&BLACK)
            .transform(FontTransform::Rotate270),
        (title_x, (bar_strip_height / 2) as i32),
    )?;
    Ok(())
}

#[derive(Clone, Copy)]
enum SpectrumPanel {
    Amplitude,
    Phase,
}

fn draw_spectrum_panel(
    area: &DrawingArea<PlotBitmap<'_>, Shift>,
    data: &[Vec<Complex<f32>>],
    sigma: f32,
    panel: SpectrumPanel,
    spikes: &[usize],
) -> Result<(), Box<dyn Error>> {
    let rows = data.len();
    let cols = data.first().map_or(0, Vec::len);
    if cols == 0 {
        return Err("Spectrum data for heatmap is empty".into());
    }
    if data.iter().any(|row| row.len() != cols) {
        return Err("Spectrum rows have different channel counts".into());
    }
    let project = |z: &Complex<f32>| match panel {
        SpectrumPanel::Amplitude => z.norm(),
        SpectrumPanel::Phase => safe_arg(z).to_degrees(),
    };
    // Without smoothing the phase only needs to be evaluated at displayed
    // samples. The amplitude range still uses the entire observation.
    let blurred = (sigma > 0.0).then(|| {
        let values: Vec<Vec<f32>> = data
            .iter()
            .map(|row| row.iter().map(project).collect())
            .collect();
        gaussian_blur_2d(&values, sigma).into_owned()
    });
    let sample = |row: usize, col: usize| match &blurred {
        Some(field) => field[row][col],
        None => project(&data[row][col]),
    };
    match panel {
        SpectrumPanel::Amplitude => {
            let mut min_amp = f32::MAX;
            let mut max_amp = 0.0_f32;
            for row in 0..rows {
                for col in 0..cols {
                    let v = sample(row, col);
                    min_amp = min_amp.min(v);
                    max_amp = max_amp.max(v);
                }
            }
            draw_heatmap_with_colorbar(
                area,
                (rows, cols),
                sample,
                "Channels",
                "PP",
                |v| format!("{v}"),
                "Amplitude (a.u.)",
                min_amp,
                max_amp,
                5,
                |v| {
                    if max_amp > min_amp {
                        ((v - min_amp) / (max_amp - min_amp)) as f64
                    } else {
                        0.0
                    }
                },
                |v| format!("{:.1e}", v),
                spikes,
            )
        }
        SpectrumPanel::Phase => draw_heatmap_with_colorbar(
            area,
            (rows, cols),
            sample,
            "Channels",
            "PP",
            |v| format!("{v}"),
            "Phase (deg)",
            -180.0,
            180.0,
            9,
            |v| ((v + 180.0) / 360.0) as f64,
            |v| format!("{:.0}", v),
            spikes,
        ),
    }
}

pub fn plot_spectrum_heatmaps<P: AsRef<Path>>(
    output_path: P,
    spectrum_data: &[Vec<Complex<f32>>],
    sigma: f32,
) -> Result<(), Box<dyn Error>> {
    let root = PlotBitmap::new(output_path.as_ref(), (1220, 384))
        .with_legacy_compression(CompressQuality::High)
        .into_drawing_area();
    root.fill(&WHITE)?;
    let (left, right) = root.split_horizontally(610);
    draw_spectrum_panel(&left, spectrum_data, sigma, SpectrumPanel::Amplitude, &[])?;
    draw_spectrum_panel(&right, spectrum_data, sigma, SpectrumPanel::Phase, &[])?;
    root.present()?;
    Ok(())
}

pub fn plot_spectrum_amplitude_heatmap<P: AsRef<Path>>(
    output_path: P,
    spectrum_data: &[Vec<Complex<f32>>],
    sigma: f32,
) -> Result<(), Box<dyn Error>> {
    plot_spectrum_amplitude_heatmap_with_spikes(output_path, spectrum_data, sigma, &[])
}

pub fn plot_spectrum_phase_heatmap<P: AsRef<Path>>(
    output_path: P,
    spectrum_data: &[Vec<Complex<f32>>],
    sigma: f32,
) -> Result<(), Box<dyn Error>> {
    plot_spectrum_phase_heatmap_with_spikes(output_path, spectrum_data, sigma, &[])
}

fn save_spectrum_panel(
    path: &Path,
    data: &[Vec<Complex<f32>>],
    sigma: f32,
    panel: SpectrumPanel,
    spikes: &[usize],
) -> Result<(), Box<dyn Error>> {
    let root = PlotBitmap::new(path, (915, 576))
        .with_legacy_compression(CompressQuality::High)
        .into_drawing_area();
    root.fill(&WHITE)?;
    draw_spectrum_panel(&root, data, sigma, panel, spikes)?;
    root.present()?;
    Ok(())
}

pub(crate) fn plot_spectrum_pair(
    amplitude: &Path,
    phase: &Path,
    data: &[Vec<Complex<f32>>],
    spikes: &[usize],
) -> Result<(), Box<dyn Error>> {
    render_batch(
        &[
            (amplitude, SpectrumPanel::Amplitude),
            (phase, SpectrumPanel::Phase),
        ],
        |&(path, panel)| save_spectrum_panel(path, data, 0.0, panel, spikes),
    )
}

pub fn plot_complex_scatter<P: AsRef<Path>>(
    output_path: P,
    real_values: &[f32],
    imag_values: &[f32],
) -> Result<(), Box<dyn std::error::Error>> {
    if real_values.is_empty() || real_values.len() != imag_values.len() {
        return Err("散布図を描画するための複素データが不足しています".into());
    }

    let mut min_real = real_values.iter().fold(f32::INFINITY, |acc, &v| acc.min(v));
    let mut max_real = real_values
        .iter()
        .fold(f32::NEG_INFINITY, |acc, &v| acc.max(v));
    let mut min_imag = imag_values.iter().fold(f32::INFINITY, |acc, &v| acc.min(v));
    let mut max_imag = imag_values
        .iter()
        .fold(f32::NEG_INFINITY, |acc, &v| acc.max(v));

    min_real = min_real.min(0.0);
    max_real = max_real.max(0.0);
    min_imag = min_imag.min(0.0);
    max_imag = max_imag.max(0.0);

    let real_margin = ((max_real - min_real) * 0.05).max(1e-6);
    let imag_margin = ((max_imag - min_imag) * 0.05).max(1e-6);
    let x_min = (min_real - real_margin) as f64;
    let x_max = (max_real + real_margin) as f64;
    let y_min = (min_imag - imag_margin) as f64;
    let y_max = (max_imag + imag_margin) as f64;

    let root = PlotBitmap::new(output_path.as_ref(), (1000, 1000))
        .with_legacy_compression(CompressQuality::High)
        .into_drawing_area();
    root.fill(&WHITE)?;

    let mut chart = ChartBuilder::on(&root)
        .margin(25)
        .x_label_area_size(60)
        .y_label_area_size(60)
        .build_cartesian_2d(x_min..x_max, y_min..y_max)?;

    let (plot_x, plot_y) = chart.plotting_area().get_pixel_range();
    let bitmap_width = plot_x.len().max(1) as u32;
    let bitmap_height = plot_y.len().max(1) as u32;
    let scatter_buffer = rasterize_scatter_rgb_buffer(
        bitmap_width,
        bitmap_height,
        real_values,
        imag_values,
        (x_min, x_max),
        (y_min, y_max),
    );
    let scatter_bitmap = BitMapElement::<_, RGBPixel>::with_owned_buffer(
        (x_min, y_max),
        (bitmap_width, bitmap_height),
        scatter_buffer,
    )
    .ok_or("failed to create complex scatter bitmap")?;
    chart.draw_series(std::iter::once(scatter_bitmap))?;
    // Repaint axes and grid over the rasterized points, matching the chart's
    // original layering while keeping point rendering to a single bitmap.
    chart
        .configure_mesh()
        .x_desc("Real")
        .y_desc("Imag")
        .label_style(("sans-serif", 30))
        .x_label_formatter(&|v| format!("{:.2e}", v))
        .y_label_formatter(&|v| format!("{:.2e}", v))
        .draw()?;

    chart.draw_series(std::iter::once(Circle::new((0.0, 0.0), 6, RED.filled())))?;

    root.present()?;
    Ok(())
}

pub fn plot_amp_phase_scatter<P: AsRef<Path>>(
    output_path: P,
    amp_values: &[f32],
    phase_values_rad: &[f32],
) -> Result<(), Box<dyn std::error::Error>> {
    if amp_values.is_empty() || amp_values.len() != phase_values_rad.len() {
        return Err("Amp-Phase 散布図を描画するためのデータが不足しています".into());
    }

    let phase_deg: Vec<f64> = phase_values_rad
        .iter()
        .map(|&phi| wrap_degrees((phi as f64).to_degrees()))
        .collect();

    let min_amp = amp_values.iter().fold(f32::INFINITY, |acc, &v| acc.min(v));
    let max_amp = amp_values
        .iter()
        .fold(f32::NEG_INFINITY, |acc, &v| acc.max(v));

    let amp_margin = ((max_amp - min_amp) * 0.05).max(1e-6);
    let x_min = (min_amp - amp_margin) as f64;
    let x_max = (max_amp + amp_margin) as f64;
    let y_min = -180.0f64;
    let y_max = 180.0f64;

    let root = PlotBitmap::new(output_path.as_ref(), (1000, 600))
        .with_legacy_compression(CompressQuality::High)
        .into_drawing_area();
    root.fill(&WHITE)?;

    let mut chart = ChartBuilder::on(&root)
        .margin(25)
        .x_label_area_size(60)
        .y_label_area_size(60)
        .build_cartesian_2d(x_min..x_max, y_min..y_max)?;

    let (plot_x, plot_y) = chart.plotting_area().get_pixel_range();
    let bitmap_width = plot_x.len().max(1) as u32;
    let bitmap_height = plot_y.len().max(1) as u32;
    let scatter_buffer = rasterize_scatter_rgb_buffer(
        bitmap_width,
        bitmap_height,
        amp_values,
        &phase_deg,
        (x_min, x_max),
        (y_min, y_max),
    );
    let scatter_bitmap = BitMapElement::<_, RGBPixel>::with_owned_buffer(
        (x_min, y_max),
        (bitmap_width, bitmap_height),
        scatter_buffer,
    )
    .ok_or("failed to create amp-phase scatter bitmap")?;
    chart.draw_series(std::iter::once(scatter_bitmap))?;
    chart
        .configure_mesh()
        .disable_mesh()
        .x_desc("Amplitude")
        .y_desc("Phase (deg)")
        .label_style(("sans-serif", 30))
        .x_label_formatter(&|v| format!("{:.2e}", v))
        .y_label_formatter(&|v| format!("{:.0}", v))
        .draw()?;

    root.present()?;
    Ok(())
}

pub fn plot_complex_histograms<P: AsRef<Path>, Q: AsRef<Path>>(
    output_path: P,
    log_output_path: Q,
    real_values: &[f32],
    imag_values: &[f32],
    amp_values: &[f32],
    phase_values: &[f32],
) -> Result<(), Box<dyn std::error::Error>> {
    if real_values.is_empty()
        || imag_values.is_empty()
        || amp_values.is_empty()
        || real_values.len() != imag_values.len()
        || real_values.len() != amp_values.len()
        || phase_values.len() != real_values.len()
        || phase_values.is_empty()
    {
        return Err("ヒストグラムを描画するための複素データが不足しています".into());
    }

    let log_path = log_output_path.as_ref();

    let root = PlotBitmap::new(output_path.as_ref(), (1600, 900)).into_drawing_area();
    root.fill(&WHITE)?;
    let (upper, lower) = root.split_vertically(450);
    let (left, right) = upper.split_horizontally(800);
    let (lower_left, lower_right) = lower.split_horizontally(800);

    let reports = vec![
        plot_histogram_panel(&left, "Real", real_values)?,
        plot_histogram_panel(&right, "Imag", imag_values)?,
        plot_histogram_panel(&lower_left, "Amplitude", amp_values)?,
        plot_phase_histogram_panel(&lower_right, phase_values)?,
    ];

    root.present()?;
    write_histogram_report(&reports, log_path)?;

    Ok(())
}

fn plot_histogram_panel(
    area: &DrawingArea<PlotBitmap<'_>, Shift>,
    label: &str,
    values: &[f32],
) -> Result<HistogramReport, Box<dyn std::error::Error>> {
    let values_f64: Vec<f64> = values.iter().map(|&v| v as f64).collect();
    let mut min_val = values_f64.iter().fold(f64::INFINITY, |acc, &v| acc.min(v));
    let mut max_val = values_f64
        .iter()
        .fold(f64::NEG_INFINITY, |acc, &v| acc.max(v));

    if (max_val - min_val).abs() < f64::EPSILON {
        let center = values_f64.first().copied().unwrap_or(0.0);
        min_val = center - 1.0;
        max_val = center + 1.0;
    }

    let bin_count = select_histogram_bins(&values_f64, min_val, max_val);
    let (hist_data, bin_width) = compute_histogram(&values_f64, bin_count, min_val, max_val);
    let max_count = hist_data
        .iter()
        .fold(0.0f64, |acc, (_, count)| acc.max(*count));

    let mut chart = ChartBuilder::on(area)
        .margin(20)
        .x_label_area_size(60)
        .y_label_area_size(80)
        .build_cartesian_2d(min_val..max_val, 0.0..max_count * 1.2)?;

    chart
        .configure_mesh()
        .x_desc(label)
        .y_desc("Counts")
        .disable_mesh()
        .label_style(("sans-serif", 30))
        .x_label_formatter(&|v| format!("{:.2e}", v))
        .y_label_formatter(&|v| format!("{:.1e}", v))
        .draw()?;

    chart.draw_series(hist_data.iter().map(|(center, count)| {
        let half_bin = bin_width / 2.0;
        let left = center - half_bin;
        let right = center + half_bin;
        Rectangle::new([(left, 0.0), (right, *count)], BLUE.mix(0.4).filled())
    }))?;

    let n = values_f64.len() as f64;
    let mean = values_f64.iter().sum::<f64>() / n;
    let variance = values_f64.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
    let sigma = variance.sqrt();

    Ok(HistogramReport::from_lines(
        label,
        vec![
            format!("Samples: {}", values_f64.len()),
            format!("Mean: {:.6e}", mean),
            format!("Sigma: {:.6e}", sigma),
            format!("Min: {:.6e}", min_val),
            format!("Max: {:.6e}", max_val),
        ],
    ))
}

fn plot_phase_histogram_panel(
    area: &DrawingArea<PlotBitmap<'_>, Shift>,
    phase_values: &[f32],
) -> Result<HistogramReport, Box<dyn std::error::Error>> {
    let values_rad: Vec<f64> = phase_values.iter().map(|&v| v as f64).collect();
    let values_deg: Vec<f64> = values_rad
        .iter()
        .map(|rad| wrap_degrees(rad.to_degrees()))
        .collect();
    let min_val = -180.0;
    let max_val = 180.0;
    let bin_count = 180usize;
    let (hist_data, bin_width) = compute_histogram(&values_deg, bin_count, min_val, max_val);
    let max_count = hist_data
        .iter()
        .fold(0.0f64, |acc, (_, count)| acc.max(*count));

    let mut chart = ChartBuilder::on(area)
        .margin(20)
        .x_label_area_size(65)
        .y_label_area_size(80)
        .build_cartesian_2d(min_val..max_val, 0.0..max_count * 1.2)?;

    chart
        .configure_mesh()
        .x_desc("Phase (deg)")
        .y_desc("Counts")
        .disable_mesh()
        .label_style(("sans-serif", 30))
        .x_labels(7)
        .x_label_formatter(&|v| format!("{:.0}", v))
        .y_label_formatter(&|v| format!("{:.1e}", v))
        .draw()?;

    chart.draw_series(hist_data.iter().map(|(center_deg, count)| {
        let half_bin = bin_width / 2.0;
        let left = center_deg - half_bin;
        let right = center_deg + half_bin;
        Rectangle::new([(left, 0.0), (right, *count)], BLUE.mix(0.4).filled())
    }))?;

    let total_count = values_deg.len() as f64;
    let expected_uniform = if bin_count > 0 {
        total_count / bin_count as f64
    } else {
        0.0
    };
    chart
        .draw_series(LineSeries::new(
            vec![(min_val, expected_uniform), (max_val, expected_uniform)],
            GREEN.stroke_width(3),
        ))?
        .label(format!("Uniform N/bin={:.1e}", expected_uniform))
        .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 30, y)], GREEN));

    let circular_mean = compute_circular_mean(&values_rad);
    let circular_sigma = compute_circular_sigma(&values_rad);

    Ok(HistogramReport::from_lines(
        "Phase",
        vec![
            format!("Samples: {}", values_rad.len()),
            format!(
                "Circular mean (deg): {:.2}",
                wrap_degrees(circular_mean.to_degrees())
            ),
            format!("Circular sigma (deg): {:.2}", circular_sigma.to_degrees()),
        ],
    ))
}

pub fn plot_cross_section(
    output_path: &str,
    horizontal_data: &[(f64, f32)], // (RA offset, Intensity)
    vertical_data: &[(f64, f32)],   // (Dec offset, Intensity)
    max_intensity: f32,
    delta_ra_mas: f64,
    delta_dec_mas: f64,
) -> Result<(), Box<dyn std::error::Error>> {
    let root = PlotBitmap::new(output_path, (1000, 700))
        .with_legacy_compression(CompressQuality::High)
        .into_drawing_area();
    root.fill(&WHITE)?;

    let (h_min, h_max) = horizontal_data
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(min, max), (x, _)| {
            (min.min(*x), max.max(*x))
        });
    let (v_min, v_max) = vertical_data
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(min, max), (x, _)| {
            (min.min(*x), max.max(*x))
        });
    let x_min = h_min.min(v_min);
    let x_max = h_max.max(v_max);

    let mut chart = ChartBuilder::on(&root)
        .caption(
            "Fringe Rate Map Cross-section at Peak",
            ("sans-serif", 25).into_font(),
        )
        .margin(10)
        .x_label_area_size(60)
        .y_label_area_size(80)
        .build_cartesian_2d(x_max..x_min, 0.0..1.1f64)?;

    chart
        .configure_mesh()
        .x_desc("Offset (mas)")
        .y_desc("Normalized Intensity")
        .x_label_formatter(&|v| format!("{:.0}", v))
        .y_label_formatter(&|v| format!("{:.1}", v))
        .label_style(("sans-serif", 30).into_font())
        .draw()?;

    chart
        .draw_series(LineSeries::new(
            horizontal_data
                .iter()
                .map(|(x, y)| (*x, (*y / max_intensity) as f64)),
            &BLUE,
        ))?
        .label("East (l)")
        .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 20, y)], BLUE.filled()));

    chart
        .draw_series(LineSeries::new(
            vertical_data
                .iter()
                .map(|(x, y)| (*x, (*y / max_intensity) as f64)),
            &RED,
        ))?
        .label("North (m)")
        .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 20, y)], RED.filled()));

    chart
        .configure_series_labels()
        .background_style(WHITE.mix(0.8))
        .border_style(BLACK)
        .draw()?;

    let font = ("sans-serif", 35).into_font();
    let text_style = TextStyle::from(font.clone()).color(&BLACK);
    let x_pos = root.get_pixel_range().0.end - 300;
    let mut y_pos = root.get_pixel_range().1.start + 20;

    root.draw(&Text::new(
        format!("l = {:.3} mas", delta_ra_mas),
        (x_pos, y_pos),
        text_style.clone(),
    ))?;
    y_pos += 25;
    root.draw(&Text::new(
        format!("m = {:.3} mas", delta_dec_mas),
        (x_pos, y_pos),
        text_style.clone(),
    ))?;

    root.present()?;
    Ok(())
}

pub fn plot_uv_coverage<P: AsRef<Path>>(
    output_path: P,
    uv_data: &[(f32, f32)],
) -> Result<(), Box<dyn std::error::Error>> {
    let root = PlotBitmap::new(output_path.as_ref(), (800, 800)).into_drawing_area();
    root.fill(&WHITE)?;

    if uv_data.is_empty() {
        root.present()?;
        return Ok(());
    }

    let u_max = uv_data.iter().map(|(u, _)| u.abs()).fold(0.0, f32::max);
    let v_max = uv_data.iter().map(|(_, v)| v.abs()).fold(0.0, f32::max);
    let max_abs = (u_max.max(v_max) * 1.1).max(1.0e-6);

    let mut chart = ChartBuilder::on(&root)
        .caption("UV Coverage", ("sans-serif", 30))
        .margin(10)
        .x_label_area_size(60)
        .y_label_area_size(80)
        .build_cartesian_2d(-max_abs..max_abs, -max_abs..max_abs)?;

    let (plot_x, plot_y) = chart.plotting_area().get_pixel_range();
    let bitmap_width = plot_x.len().max(1) as u32;
    let bitmap_height = plot_y.len().max(1) as u32;
    let scatter_buffer = vec![255u8; bitmap_width as usize * bitmap_height as usize * 3];
    let scatter_buffer = rasterize_scatter_layer_rgb_buffer(
        scatter_buffer,
        bitmap_width,
        bitmap_height,
        uv_data.iter().map(|&(u, v)| (u as f64, v as f64)),
        (-(max_abs as f64), max_abs as f64),
        (-(max_abs as f64), max_abs as f64),
        (0, 0, 255),
        1.0,
        2,
    );
    let scatter_buffer = rasterize_scatter_layer_rgb_buffer(
        scatter_buffer,
        bitmap_width,
        bitmap_height,
        uv_data.iter().map(|&(u, v)| (-u as f64, -v as f64)),
        (-(max_abs as f64), max_abs as f64),
        (-(max_abs as f64), max_abs as f64),
        (255, 0, 0),
        1.0,
        2,
    );
    let bitmap = BitMapElement::<_, RGBPixel>::with_owned_buffer(
        (-max_abs, max_abs),
        (bitmap_width, bitmap_height),
        scatter_buffer,
    )
    .ok_or("failed to create UV-coverage bitmap")?;
    chart.draw_series(std::iter::once(bitmap))?;
    chart
        .configure_mesh()
        .x_desc("U (meters)")
        .y_desc("V (meters)")
        .x_label_formatter(&|x| format!("{:.0}", x))
        .y_label_formatter(&|y| format!("{:.0}", y))
        .label_style(("sans-serif", 25))
        .draw()?;

    root.present()?;
    Ok(())
}

pub fn plot_uv_tracks<P: AsRef<Path>>(
    output_path: P,
    accessible: &[(f32, f32)],
    observed: &[(f32, f32)],
    accessible_baseline: &[(f32, f32)],
    observed_baseline: &[(f32, f32)],
    center_frequency_hz: f64,
    uv_mode: i32,
) -> Result<(), Box<dyn std::error::Error>> {
    const SIZE: (u32, u32) = (1500, 600);
    let mut pixels = vec![0; (SIZE.0 * SIZE.1 * 3) as usize];
    draw_uv_tracks(
        BitMapBackend::with_buffer(&mut pixels, SIZE).into_drawing_area(),
        accessible,
        observed,
        accessible_baseline,
        observed_baseline,
        center_frequency_hz,
        uv_mode,
    )?;
    let mut output = std::io::BufWriter::new(std::fs::File::create(output_path)?);
    let mut encoder = png::Encoder::new(&mut output, SIZE.0, SIZE.1);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    // Coverage plots have long solid-color runs. The lossless fast encoder
    // avoids applying adaptive filters to every scanline.
    encoder.set_compression(png::Compression::Fast);
    encoder.set_filter(if crate::plot_bitmap::legacy_png() {
        png::FilterType::NoFilter
    } else {
        png::FilterType::Paeth
    });
    let mut writer = encoder.write_header()?;
    writer.write_image_data(&pixels)?;
    writer.finish()?;
    output.flush()?;
    Ok(())
}

fn draw_uv_tracks(
    root: DrawingArea<BitMapBackend<'_>, plotters::coord::Shift>,
    accessible: &[(f32, f32)],
    observed: &[(f32, f32)],
    accessible_baseline: &[(f32, f32)],
    observed_baseline: &[(f32, f32)],
    center_frequency_hz: f64,
    uv_mode: i32,
) -> Result<(), Box<dyn std::error::Error>> {
    root.fill(&WHITE)?;

    let (left_area, right_area) = root.split_horizontally(700);
    let finite = |&(x, y): &(f32, f32)| x.is_finite() && y.is_finite();
    let gap = |point: &(f32, f32)| !finite(point);

    let max_uv_value = accessible
        .iter()
        .chain(observed.iter())
        .flat_map(|(u, v)| [u.abs(), v.abs()])
        .fold(0.0f32, f32::max)
        .max(1.0);

    let (uv_scale, uv_unit) = if max_uv_value >= 1_000_000.0 {
        (1_000_000.0, "Mm")
    } else if max_uv_value >= 1_000.0 {
        (1_000.0, "km")
    } else {
        (1.0, "m")
    };

    let axis_limit = (max_uv_value / uv_scale) * 1.1;

    let scaled_accessible: Vec<(f32, f32)> = accessible
        .iter()
        .map(|(u, v)| (*u / uv_scale, *v / uv_scale))
        .collect();
    let scaled_observed: Vec<(f32, f32)> = observed
        .iter()
        .map(|(u, v)| (*u / uv_scale, *v / uv_scale))
        .collect();

    let mut uv_chart = ChartBuilder::on(&left_area)
        .caption("UV Coverage", ("sans-serif", 30))
        .margin(15)
        .x_label_area_size(60)
        .y_label_area_size(80)
        .build_cartesian_2d(-axis_limit..axis_limit, -axis_limit..axis_limit)?;

    uv_chart
        .configure_mesh()
        .x_desc(format!("U ({})", uv_unit))
        .y_desc(format!("V ({})", uv_unit))
        .x_label_formatter(&|x| format!("{:.0}", x))
        .y_label_formatter(&|y| format!("{:.0}", y))
        .label_style(("sans-serif", 24))
        .light_line_style(WHITE)
        .draw()?;

    let accessible_style = ShapeStyle::from(&BLACK).stroke_width(2);
    for segment in scaled_accessible.split(gap) {
        uv_chart.draw_series(segment.windows(2).step_by(2).flat_map(|pair| {
            let [(u, v), (u_next, v_next)] = [pair[0], pair[1]];
            [
                PathElement::new([(u, v), (u_next, v_next)], accessible_style),
                PathElement::new([(-u, -v), (-u_next, -v_next)], accessible_style),
            ]
        }))?;
    }

    let observed_style = ShapeStyle::from(&RED).stroke_width(2);
    for segment in scaled_observed
        .split(gap)
        .filter(|points| points.len() >= 2)
    {
        uv_chart.draw_series(LineSeries::new(segment.iter().copied(), observed_style))?;
        uv_chart.draw_series(LineSeries::new(
            segment.iter().rev().map(|&(u, v)| (-u, -v)),
            observed_style,
        ))?;
    }

    if !scaled_accessible.is_empty() {
        let accessible_points = scaled_accessible
            .iter()
            .filter(|point| finite(point))
            .flat_map(|&(u, v)| [(u, v), (-u, -v)]);
        uv_chart
            .draw_series(PointSeries::of_element(
                accessible_points,
                4,
                ShapeStyle::from(&BLACK),
                &|coord, size, style| EmptyElement::at(coord) + Circle::new((0, 0), size, style),
            ))?
            .label(format!("EL >= 5° (uv_3d={uv_mode})"))
            .legend(|(x, y)| Circle::new((x, y), 5, ShapeStyle::from(&BLACK)));
    }

    if !scaled_observed.is_empty() {
        // Many high-cadence samples occupy the same pixel. Draw each marker once.
        let mut pixels = std::collections::HashSet::new();
        let observed_points: Vec<_> = scaled_observed
            .iter()
            .filter(|point| finite(point))
            .flat_map(|&(u, v)| [(u, v), (-u, -v)])
            .filter(|point| pixels.insert(uv_chart.backend_coord(point)))
            .collect();
        let red_style = ShapeStyle::from(&RED).filled();
        uv_chart
            .draw_series(PointSeries::of_element(
                observed_points.into_iter(),
                4,
                red_style,
                &|coord, size, style| EmptyElement::at(coord) + Circle::new((0, 0), size, style),
            ))?
            .label(format!("Observation (uv_3d={})", uv_mode))
            .legend(|(x, y)| Circle::new((x, y), 5, ShapeStyle::from(&RED).filled()));
    }

    uv_chart
        .configure_series_labels()
        .border_style(BLACK)
        .background_style(WHITE.mix(0.8))
        .draw()?;

    let max_baseline = accessible_baseline
        .iter()
        .chain(observed_baseline.iter())
        .map(|(_, b)| *b)
        .fold(0.0f32, f32::max)
        .max(1.0);

    let lambda = 299_792_458.0 / center_frequency_hz;
    let max_spatial = (max_baseline as f64 / lambda).max(1e-6) as f32;

    let baseline_scale = if max_baseline >= 1_000_000.0 {
        1_000_000.0
    } else if max_baseline >= 1_000.0 {
        1_000.0
    } else {
        1.0
    };
    let baseline_unit = if baseline_scale == 1_000_000.0 {
        "Mm"
    } else if baseline_scale == 1_000.0 {
        "km"
    } else {
        "m"
    };
    let baseline_label = format!("Projected Baseline ({})", baseline_unit);

    let spatial_scale = if max_spatial >= 1_000_000.0 {
        1_000_000.0
    } else if max_spatial >= 1_000.0 {
        1_000.0
    } else {
        1.0
    };
    let spatial_unit = if spatial_scale == 1_000_000.0 {
        "Mλ"
    } else if spatial_scale == 1_000.0 {
        "kλ"
    } else {
        "λ"
    };
    let spatial_label = format!("Spatial Frequency ({})", spatial_unit);

    let baseline_upper = (max_baseline / baseline_scale) * 1.05;
    let spatial_upper = (max_spatial / spatial_scale) * 1.05;

    let scaled_accessible_baseline: Vec<(f32, f32)> = accessible_baseline
        .iter()
        .map(|(t, b)| (*t, *b / baseline_scale))
        .collect();
    let scaled_observed_baseline: Vec<(f32, f32)> = observed_baseline
        .iter()
        .map(|(t, b)| (*t, *b / baseline_scale))
        .collect();

    let mut baseline_chart = ChartBuilder::on(&right_area)
        .margin(15)
        .x_label_area_size(50)
        .y_label_area_size(80)
        .right_y_label_area_size(80)
        .build_cartesian_2d(0f32..24f32, 0f32..baseline_upper)?
        .set_secondary_coord(0f32..24f32, 0f32..spatial_upper);

    baseline_chart
        .configure_mesh()
        .x_desc("UT (hour)")
        .y_desc(baseline_label.clone())
        .x_label_formatter(&|x| format!("{:.0}", x))
        .x_labels(25)
        .y_label_formatter(&|y| format!("{:.0}", y))
        .light_line_style(WHITE)
        .label_style(("sans-serif", 22))
        .draw()?;

    baseline_chart
        .configure_secondary_axes()
        .y_desc(spatial_label)
        .y_label_formatter(&|y| format!("{y:.1}"))
        .draw()?;

    let accessible_line_style = ShapeStyle::from(&BLACK).stroke_width(2);
    for segment in scaled_accessible_baseline.split(gap) {
        baseline_chart.draw_series(
            segment
                .windows(2)
                .step_by(2)
                .map(|pair| PathElement::new([pair[0], pair[1]], accessible_line_style)),
        )?;
    }
    for segment in scaled_observed_baseline
        .split(gap)
        .filter(|points| points.len() >= 2)
    {
        baseline_chart.draw_series(LineSeries::new(segment.iter().copied(), observed_style))?;
    }

    if !scaled_accessible_baseline.is_empty() {
        baseline_chart
            .draw_series(PointSeries::of_element(
                scaled_accessible_baseline.iter().copied().filter(finite),
                4,
                ShapeStyle::from(&BLACK),
                &|coord, size, style| EmptyElement::at(coord) + Circle::new((0, 0), size, style),
            ))?
            .label(format!("EL >= 5° (uv_3d={uv_mode})"))
            .legend(|(x, y)| Circle::new((x, y), 5, ShapeStyle::from(&BLACK)));
    }

    if !scaled_observed_baseline.is_empty() {
        let filled_style = ShapeStyle::from(&RED).filled();
        let mut pixels = std::collections::HashSet::new();
        let observed_points: Vec<_> = scaled_observed_baseline
            .iter()
            .copied()
            .filter(finite)
            .filter(|point| pixels.insert(baseline_chart.backend_coord(point)))
            .collect();
        baseline_chart
            .draw_series(PointSeries::of_element(
                observed_points,
                4,
                filled_style,
                &|coord, size, style| EmptyElement::at(coord) + Circle::new((0, 0), size, style),
            ))?
            .label(format!("Observation (uv_3d={})", uv_mode))
            .legend(|(x, y)| Circle::new((x, y), 5, ShapeStyle::from(&RED).filled()));
    }

    baseline_chart
        .configure_series_labels()
        .border_style(BLACK)
        .background_style(WHITE.mix(0.8))
        .draw()?;

    Ok(())
}

fn wrap_degrees(mut deg: f64) -> f64 {
    while deg <= -180.0 {
        deg += 360.0;
    }
    while deg > 180.0 {
        deg -= 360.0;
    }
    deg
}

fn compute_circular_mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let sum_sin: f64 = values.iter().map(|v| v.sin()).sum();
    let sum_cos: f64 = values.iter().map(|v| v.cos()).sum();
    sum_sin.atan2(sum_cos)
}

fn compute_circular_sigma(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let sum_sin: f64 = values.iter().map(|v| v.sin()).sum();
    let sum_cos: f64 = values.iter().map(|v| v.cos()).sum();
    let r = (sum_sin.powi(2) + sum_cos.powi(2)).sqrt() / values.len() as f64;
    if r < 1e-6 {
        PI / 2.0
    } else {
        (-2.0 * r.ln()).max(1e-8).sqrt()
    }
}

fn select_histogram_bins(values: &[f64], min_val: f64, max_val: f64) -> usize {
    let n = values.len();
    if n <= 1 {
        return 32;
    }

    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    let q1 = percentile(&sorted, 0.25);
    let q3 = percentile(&sorted, 0.75);
    let iqr = (q3 - q1).abs();

    let n_f64 = n as f64;
    let mut bin_width = if iqr > 0.0 {
        2.0 * iqr / n_f64.powf(1.0 / 3.0)
    } else {
        let (_, sigma) = compute_gaussian_params(values);
        if sigma > 0.0 {
            3.49 * sigma / n_f64.powf(1.0 / 3.0)
        } else {
            (max_val - min_val).abs() / n_f64.max(1.0)
        }
    };

    if !bin_width.is_finite() || bin_width <= 0.0 {
        bin_width = (max_val - min_val).abs() / n_f64.max(1.0);
    }

    let range = (max_val - min_val).abs();
    let mut bin_count = if bin_width > 0.0 {
        (range / bin_width).ceil() as usize
    } else {
        32
    };

    bin_count = bin_count.clamp(32, 512);
    if bin_count == 0 {
        bin_count = 32;
    }

    bin_count
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let clamped_p = p.clamp(0.0, 1.0);
    let pos = clamped_p * (sorted.len() - 1) as f64;
    let lower_idx = pos.floor() as usize;
    let upper_idx = pos.ceil() as usize;
    if lower_idx == upper_idx {
        return sorted[lower_idx];
    }
    let weight = pos - lower_idx as f64;
    sorted[lower_idx] * (1.0 - weight) + sorted[upper_idx] * weight
}

fn compute_histogram(
    values: &[f64],
    bin_count: usize,
    min_val: f64,
    max_val: f64,
) -> (Vec<(f64, f64)>, f64) {
    let mut counts = vec![0usize; bin_count];
    let mut centers = vec![0f64; bin_count];
    let range = max_val - min_val;
    let bin_width = if bin_count > 0 {
        let width = range / bin_count as f64;
        if width.is_finite() && width > 0.0 {
            width
        } else {
            1.0
        }
    } else {
        1.0
    };

    for (idx, count) in centers.iter_mut().enumerate() {
        *count = min_val + (idx as f64 + 0.5) * bin_width;
    }

    for &value in values {
        let mut bin_idx = ((value - min_val) / bin_width) as isize;
        if bin_idx < 0 {
            bin_idx = 0;
        } else if bin_idx as usize >= bin_count {
            bin_idx = bin_count as isize - 1;
        }
        counts[bin_idx as usize] += 1;
    }

    let hist_data = counts
        .into_iter()
        .zip(centers)
        .map(|(count, center)| (center, count as f64))
        .collect();

    (hist_data, bin_width)
}

fn compute_gaussian_params(values: &[f64]) -> (f64, f64) {
    let n = values.len() as f64;
    if n <= 1.0 {
        return (0.0, 0.0);
    }
    let mean = values.iter().sum::<f64>() / n;
    let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
    (mean, variance.sqrt())
}

#[derive(Clone, Debug)]
struct HistogramReport {
    title: String,
    lines: Vec<String>,
}

impl HistogramReport {
    fn from_lines(title: &str, mut lines: Vec<String>) -> Self {
        if lines.is_empty() {
            lines.push("(no data)".to_string());
        }
        Self {
            title: title.to_string(),
            lines,
        }
    }
}

fn write_histogram_report(
    reports: &[HistogramReport],
    output_path: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut aggregated = String::new();
    for report in reports {
        let header = format!("== {} ==", report.title);
        println!("{}", header);
        aggregated.push_str(&header);
        aggregated.push('\n');
        for line in &report.lines {
            println!("{}", line);
            aggregated.push_str(line);
            aggregated.push('\n');
        }
        println!();
        aggregated.push('\n');
    }
    let mut file = File::create(output_path)?;
    file.write_all(aggregated.as_bytes())?;
    Ok(())
}

// Multi-sideband (C/X) frequency-domain summary plot merged from former plot_msb.rs.
pub fn frequency_plane_msb(
    c_band_amp_profile: &[(f64, f64)],
    c_band_phase_profile: &[(f64, f64)],
    x_band_amp_profile: &[(f64, f64)],
    x_band_phase_profile: &[(f64, f64)],
    _x_band_uncalibrated_phase_profile: &[(f64, f64)],
    c_band_rate_profile: &[(f64, f64)], // New parameter for C-band rate
    x_band_rate_profile: &[(f64, f64)], // New parameter for X-band rate
    heatmap_func: impl Fn(f64, f64) -> f64 + Sync,
    stat_keys: &[&str],
    stat_vals: &[&str],
    output_path: &str,
    bw: f64,
    max_amplitude: f64,
) -> Result<(), Box<dyn std::error::Error>> {
    let width = 1400;
    let height = 1000;
    let root = PlotBitmap::new(output_path, (width, height)).into_drawing_area();
    root.fill(&WHITE)?;

    let (left_area, right_area) = root.split_horizontally(width / 2);
    let (top_left_area, rate_area) = left_area.split_vertically(height / 2 + 50);
    let (phase_area, amp_area) =
        top_left_area.split_vertically(top_left_area.get_pixel_range().1.len() as u32 / 4 - 10);
    let (heatmap_and_colorbar_area, stats_area) = right_area.split_vertically(height / 2 + 50);
    let (heatmap_area, colorbar_area) = heatmap_and_colorbar_area
        .split_horizontally(heatmap_and_colorbar_area.get_pixel_range().0.len() as u32 - 120);

    // --- Determine axis ranges ---
    let c_amp_max_y = c_band_amp_profile
        .iter()
        .map(|(_, y)| *y)
        .fold(f64::NEG_INFINITY, f64::max);
    let x_amp_max_y = x_band_amp_profile
        .iter()
        .map(|(_, y)| *y)
        .fold(f64::NEG_INFINITY, f64::max);
    let amp_max_y = c_amp_max_y.max(x_amp_max_y) * 1.1;
    let c_band_rate_max_y = c_band_rate_profile
        .iter()
        .map(|(_, y)| *y)
        .fold(f64::NEG_INFINITY, f64::max);
    let x_band_rate_max_y = x_band_rate_profile
        .iter()
        .map(|(_, y)| *y)
        .fold(f64::NEG_INFINITY, f64::max);
    let rate_max_y = c_band_rate_max_y.max(x_band_rate_max_y) * 1.1;

    let c_band_rate_min_x = c_band_rate_profile
        .iter()
        .map(|(x, _)| *x)
        .fold(f64::INFINITY, f64::min);
    let c_band_rate_max_x = c_band_rate_profile
        .iter()
        .map(|(x, _)| *x)
        .fold(f64::NEG_INFINITY, f64::max);
    let x_band_rate_min_x = x_band_rate_profile
        .iter()
        .map(|(x, _)| *x)
        .fold(f64::INFINITY, f64::min);
    let x_band_rate_max_x = x_band_rate_profile
        .iter()
        .map(|(x, _)| *x)
        .fold(f64::NEG_INFINITY, f64::max);

    let rate_min_x = c_band_rate_min_x.min(x_band_rate_min_x);
    let rate_max_x = c_band_rate_max_x.max(x_band_rate_max_x);

    // --- Phase Chart ---
    let mut phase_chart = ChartBuilder::on(&phase_area)
        .margin_top(20)
        .margin_left(15)
        .x_label_area_size(0)
        .y_label_area_size(120)
        .build_cartesian_2d(0.0..bw, -180.0..180.0)?;
    phase_chart
        .configure_mesh()
        //.disable_x_mesh()
        //.x_labels(0)
        .x_labels(7)
        .x_max_light_lines(0)
        .y_max_light_lines(0)
        .axis_style(BLACK.stroke_width(1))
        .y_desc("Phase")
        .y_label_formatter(&|y| format!("{:.0}", y))
        .y_labels(6)
        .label_style(fringe_font(30))
        .draw()?;
    phase_chart.draw_series(LineSeries::new(
        c_band_phase_profile.iter().cloned(),
        RED.stroke_width(1),
    ))?;
    phase_chart.draw_series(LineSeries::new(
        x_band_phase_profile.iter().cloned(),
        BLUE.stroke_width(1),
    ))?;
    //phase_chart.draw_series(LineSeries::new(x_band_uncalibrated_phase_profile.iter().cloned(), BLACK.stroke_width(1)))?;

    // Draw bounding box for phase_chart
    let x_spec = phase_chart.x_range();
    let y_spec = phase_chart.y_range();
    phase_chart.draw_series(std::iter::once(Rectangle::new(
        [(x_spec.start, y_spec.start), (x_spec.end, y_spec.end)],
        BLACK.stroke_width(1),
    )))?;

    // --- Amplitude Chart ---
    let mut amp_chart = ChartBuilder::on(&amp_area)
        .margin_left(15)
        .x_label_area_size(65)
        .y_label_area_size(120)
        .build_cartesian_2d(0.0..bw, 0.0..amp_max_y)?;
    amp_chart
        .configure_mesh()
        .x_desc("Frequency [MHz]")
        .y_desc("Amplitude")
        .x_max_light_lines(0)
        .y_max_light_lines(0)
        .x_labels(7)
        .y_labels(7)
        .axis_style(BLACK.stroke_width(1))
        .label_style(fringe_font(30))
        .x_label_formatter(&|y| format!("{:.0}", y))
        .y_label_formatter(&|y| format!("{:.1e}", y))
        .draw()?;
    amp_chart.draw_series(LineSeries::new(
        c_band_amp_profile.iter().cloned(),
        RED.stroke_width(1),
    ))?;
    amp_chart.draw_series(LineSeries::new(
        x_band_amp_profile.iter().cloned(),
        BLUE.stroke_width(1),
    ))?;

    // Draw bounding box for amp_chart
    let x_spec = amp_chart.x_range();
    let y_spec = amp_chart.y_range();
    amp_chart.draw_series(std::iter::once(Rectangle::new(
        [(x_spec.start, y_spec.start), (x_spec.end, y_spec.end)],
        BLACK.stroke_width(1),
    )))?;

    // --- Rate Chart ---
    let mut rate_chart = ChartBuilder::on(&rate_area)
        .margin_top(10)
        .margin_left(15)
        .x_label_area_size(75)
        .y_label_area_size(120)
        .build_cartesian_2d(rate_min_x..rate_max_x, 0.0..rate_max_y)?;
    rate_chart
        .configure_mesh()
        .x_desc("Rate [Hz]")
        .y_desc("Amplitude")
        .x_max_light_lines(0)
        .y_max_light_lines(0)
        .x_labels(7)
        //.y_labels(7)
        .axis_style(BLACK.stroke_width(1))
        .label_style(fringe_font(30))
        .y_label_formatter(&|y| format!("{:.1e}", y))
        .draw()?;
    rate_chart.draw_series(LineSeries::new(
        c_band_rate_profile.iter().cloned(),
        RED.stroke_width(1),
    ))?; // C-band in RED
         //.label("C-band Rate")
         //.legend(|(x, y)| PathElement::new(vec![(x, y), (x + 20, y)], RED.filled()));
    rate_chart.draw_series(LineSeries::new(
        x_band_rate_profile.iter().cloned(),
        BLUE.stroke_width(1),
    ))?; // X-band in BLUE
         //.label("X-band Rate")
         //.legend(|(x, y)| PathElement::new(vec![(x, y), (x + 20, y)], BLUE.filled()));

    //rate_chart.configure_series_labels()
    //    .background_style(&WHITE.mix(0.8))
    //    .border_style(&BLACK)
    //    .draw()?;

    // Draw bounding box for rate_chart
    let x_spec = rate_chart.x_range();
    let y_spec = rate_chart.y_range();
    rate_chart.draw_series(std::iter::once(Rectangle::new(
        [(x_spec.start, y_spec.start), (x_spec.end, y_spec.end)],
        BLACK.stroke_width(1),
    )))?;

    // --- Heatmap Chart ---
    let mut heatmap_chart = ChartBuilder::on(&heatmap_area)
        .margin(20)
        .x_label_area_size(55)
        .y_label_area_size(85)
        .build_cartesian_2d(0.0..bw, rate_min_x..rate_max_x)?;
    heatmap_chart
        .configure_mesh()
        .x_desc("Frequency [MHz]")
        .y_desc("Rate [Hz]")
        .x_labels(7)
        .y_labels(7)
        .x_label_formatter(&|y| format!("{:.0}", y))
        .y_label_formatter(&|y| format!("{:.1}", y))
        .label_style(fringe_font(30))
        .draw()?;

    let resolution = 400;
    let (plot_x, plot_y) = heatmap_chart.plotting_area().get_pixel_range();
    let bitmap_width = plot_x.len().max(1) as u32;
    let bitmap_height = plot_y.len().max(1) as u32;
    let heatmap_buffer = build_sampled_heatmap_rgb_buffer(
        bitmap_width,
        bitmap_height,
        resolution,
        resolution,
        0.0,
        bw,
        rate_min_x,
        rate_max_x,
        None,
        &heatmap_func,
    );
    let bitmap = BitMapElement::<_, RGBPixel>::with_owned_buffer(
        (0.0, rate_max_x),
        (bitmap_width, bitmap_height),
        heatmap_buffer,
    )
    .ok_or("failed to create multi-sideband frequency heatmap bitmap")?;
    heatmap_chart.draw_series(std::iter::once(bitmap))?;

    // 4. Colorbar
    let mut colorbar = ChartBuilder::on(&colorbar_area)
        .margin_top(10)
        .margin_bottom(50)
        .set_label_area_size(LabelAreaPosition::Right, 100)
        .set_label_area_size(LabelAreaPosition::Left, 0)
        .set_label_area_size(LabelAreaPosition::Top, 10)
        .set_label_area_size(LabelAreaPosition::Bottom, 25)
        .build_cartesian_2d(0.0..1.0, 0.0..max_amplitude)?;

    colorbar.draw_series(amplitude_colorbar(max_amplitude))?;

    colorbar
        .configure_mesh()
        .disable_x_mesh()
        .disable_y_mesh()
        .disable_x_axis()
        .y_labels(7)
        .y_label_style(fringe_font(30))
        .y_label_formatter(&|v| format!("{:.1e}", v))
        .draw()?;

    // 5. Stats
    let font_large = fringe_font(35);
    let font_small = fringe_font(25); // Smaller font
    let left_x = 30;
    let right_x = stats_area.get_pixel_range().0.len() as i32 - 30;
    let mut y = 20;

    for (k, v) in stat_keys.iter().zip(stat_vals.iter()) {
        let current_font = if v.contains(".cor") || v.contains(".bin") {
            &font_small
        } else {
            &font_large
        };
        let text_style = TextStyle::from(current_font.clone()).color(&BLACK);

        stats_area.draw(&Text::new(k.to_string(), (left_x, y), text_style.clone()))?;
        stats_area.draw(&Text::new(
            v.to_string(),
            (right_x, y),
            text_style.clone().pos(Pos::new(HPos::Right, VPos::Top)),
        ))?;
        y += 40;
    }

    root.present()?;
    Ok(())
}

pub fn plot_spike34_frequency_spectrum<P: AsRef<Path>>(
    output_path: P,
    frequency_mhz: &[f64],
    fullband_corrected: &[Complex<f32>],
    corrected: &[Complex<f32>],
    spike_frequencies_mhz: &[f64],
) -> Result<(), Box<dyn std::error::Error>> {
    plot_spike34_frequency_spectrum_with_phase(
        output_path,
        frequency_mhz,
        fullband_corrected,
        corrected,
        spike_frequencies_mhz,
        None,
        None,
    )
}

pub fn plot_spike34_frequency_spectrum_with_phase<P: AsRef<Path>>(
    output_path: P,
    frequency_mhz: &[f64],
    fullband_corrected: &[Complex<f32>],
    corrected: &[Complex<f32>],
    spike_frequencies_mhz: &[f64],
    before_phase_deg: Option<&[f32]>,
    after_phase_deg: Option<&[f32]>,
) -> Result<(), Box<dyn std::error::Error>> {
    if frequency_mhz.is_empty()
        || fullband_corrected.len() != frequency_mhz.len()
        || corrected.len() != frequency_mhz.len()
    {
        return Err("spike34 frequency spectrum data has inconsistent lengths".into());
    }
    let x_min = *frequency_mhz.first().unwrap_or(&0.0);
    let x_max = *frequency_mhz.last().unwrap_or(&1.0);
    let x_range = if x_max > x_min {
        x_min..x_max
    } else {
        (x_min - 1.0)..(x_max + 1.0)
    };
    let make_amp = |values: &[Complex<f32>]| -> Vec<(f64, f32)> {
        frequency_mhz
            .iter()
            .zip(values)
            .map(|(&x, value)| (x, value.norm()))
            .collect()
    };
    let make_phase = |values: &[Complex<f32>]| -> Vec<(f64, f32)> {
        frequency_mhz
            .iter()
            .zip(values)
            .map(|(&x, value)| (x, safe_arg(value).to_degrees()))
            .collect()
    };
    let fullband_amp = make_amp(fullband_corrected);
    let corrected_amp = make_amp(corrected);
    let fullband_phase = before_phase_deg
        .filter(|values| values.len() == frequency_mhz.len())
        .map(|values| {
            frequency_mhz
                .iter()
                .zip(values)
                .filter_map(|(&x, &value)| value.is_finite().then_some((x, value)))
                .collect::<Vec<_>>()
        })
        .unwrap_or_else(|| make_phase(fullband_corrected));
    let corrected_phase = after_phase_deg
        .filter(|values| values.len() == frequency_mhz.len())
        .map(|values| {
            frequency_mhz
                .iter()
                .zip(values)
                .filter_map(|(&x, &value)| value.is_finite().then_some((x, value)))
                .collect::<Vec<_>>()
        })
        .unwrap_or_else(|| make_phase(corrected));
    let amp_max = fullband_amp
        .iter()
        .chain(corrected_amp.iter())
        .map(|(_, y)| *y)
        .fold(0.0f32, f32::max)
        .max(1.0e-12)
        * 1.05;
    let phase_values = fullband_phase
        .iter()
        .chain(corrected_phase.iter())
        .map(|(_, value)| *value)
        .filter(|value| value.is_finite())
        .collect::<Vec<_>>();
    let (phase_min, phase_max) = if phase_values.is_empty() {
        (-180.0, 180.0)
    } else {
        let min_value = phase_values.iter().copied().fold(f32::INFINITY, f32::min);
        let max_value = phase_values
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let margin = ((max_value - min_value) * 0.08).max(5.0);
        (min_value - margin, max_value + margin)
    };

    let root = PlotBitmap::new(output_path.as_ref(), (1200, 800))
        .with_legacy_compression(CompressQuality::High)
        .into_drawing_area();
    root.fill(&WHITE)?;
    let (amp_area, phase_area) = root.split_vertically(400);

    let mut amp_chart = ChartBuilder::on(&amp_area)
        .caption(
            "Spike34 frequency spectrum: before / after",
            ("sans-serif", 30).into_font(),
        )
        .margin(14)
        .x_label_area_size(4)
        .y_label_area_size(105)
        .build_cartesian_2d(x_range.clone(), 0.0f32..amp_max)?;
    amp_chart
        .configure_mesh()
        .disable_mesh()
        .x_labels(0)
        .y_desc("Amplitude")
        .x_label_style(("sans-serif", 24).into_font())
        .y_label_style(("sans-serif", 24).into_font())
        .label_style(("sans-serif", 24).into_font())
        .y_label_formatter(&|value| format!("{value:.1e}"))
        .axis_style(BLACK.stroke_width(2))
        .draw()?;
    amp_chart
        .draw_series(LineSeries::new(fullband_amp, GREEN.stroke_width(2)))?
        .label("Before (full-band --search)")
        .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 28, y)], GREEN.stroke_width(2)));
    amp_chart
        .draw_series(LineSeries::new(corrected_amp, BLUE.stroke_width(2)))?
        .label("After (spike34)")
        .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 28, y)], BLUE.stroke_width(2)));
    let amp_dash_step = (amp_max / 40.0).max(1.0e-12);
    let mut amp_spike_lines = Vec::new();
    for &frequency in spike_frequencies_mhz {
        if frequency < x_min || frequency > x_max {
            continue;
        }
        for segment in 0..20 {
            let y0 = segment as f32 * amp_dash_step * 2.0;
            let y1 = (y0 + amp_dash_step).min(amp_max);
            amp_spike_lines.push(PathElement::new(
                vec![(frequency, y0), (frequency, y1)],
                BLACK.stroke_width(2),
            ));
        }
    }
    amp_chart.draw_series(amp_spike_lines)?;
    amp_chart
        .configure_series_labels()
        .background_style(WHITE.mix(0.9))
        .border_style(BLACK.stroke_width(2))
        .label_font(("sans-serif", 22).into_font())
        .draw()?;

    let mut phase_chart = ChartBuilder::on(&phase_area)
        .margin(14)
        .x_label_area_size(60)
        .y_label_area_size(105)
        .build_cartesian_2d(x_range, phase_min..phase_max)?;
    phase_chart
        .configure_mesh()
        .disable_mesh()
        .x_desc("Frequency [MHz]")
        .y_desc("Fringe phase [deg]")
        .x_labels(8)
        .x_label_style(("sans-serif", 24).into_font())
        .y_label_style(("sans-serif", 24).into_font())
        .label_style(("sans-serif", 24).into_font())
        .y_label_formatter(&|value| format!("{value:.0}"))
        .axis_style(BLACK.stroke_width(2))
        .draw()?;
    phase_chart
        .draw_series(LineSeries::new(fullband_phase, GREEN.stroke_width(2)))?
        .label("Before (full-band --search)")
        .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 28, y)], GREEN.stroke_width(2)));
    phase_chart
        .draw_series(LineSeries::new(corrected_phase, BLUE.stroke_width(2)))?
        .label("After (spike34)")
        .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 28, y)], BLUE.stroke_width(2)));
    let phase_step = ((phase_max - phase_min) / 40.0).max(1.0);
    let mut phase_spike_lines = Vec::new();
    for &frequency in spike_frequencies_mhz {
        if frequency < x_min || frequency > x_max {
            continue;
        }
        for segment in 0..20 {
            let y0 = phase_min + segment as f32 * phase_step * 2.0;
            let y1 = (y0 + phase_step).min(phase_max);
            phase_spike_lines.push(PathElement::new(
                vec![(frequency, y0), (frequency, y1)],
                BLACK.stroke_width(2),
            ));
        }
    }
    phase_chart.draw_series(phase_spike_lines)?;
    phase_chart
        .configure_series_labels()
        .background_style(WHITE.mix(0.9))
        .border_style(BLACK.stroke_width(2))
        .label_font(("sans-serif", 22).into_font())
        .draw()?;

    root.present()?;
    Ok(())
}

pub fn plot_spike34_delay_time_offset_phase_heatmap<P: AsRef<Path>>(
    output_path: P,
    before: &[Vec<Complex<f32>>],
    after: &[Vec<Complex<f32>>],
    effective_integ_time: f32,
    delay_sample: f32,
    reference_rate_hz: f32,
    spike_channels: &[usize],
) -> Result<(), Box<dyn std::error::Error>> {
    if before.is_empty()
        || after.is_empty()
        || before[0].is_empty()
        || before.len() != after.len()
        || before[0].len() != after[0].len()
        || before.iter().any(|row| row.len() != before[0].len())
        || after.iter().any(|row| row.len() != after[0].len())
    {
        return Err("spike34 delay/time-offset heatmap has inconsistent dimensions".into());
    }
    let root = PlotBitmap::new(output_path.as_ref(), (1400, 1120))
        .with_legacy_compression(CompressQuality::High)
        .into_drawing_area();
    root.fill(&WHITE)?;
    let (before_area, after_area) = root.split_vertically(560);
    let before_plot = before_area.margin(42, 0, 0, 0);
    let after_plot = after_area.margin(42, 0, 0, 0);
    before_area.draw(&Text::new(
        format!(
            "Before: --delay {delay_sample:.3} sample (rate preserved; R={reference_rate_hz:.6e} Hz)"
        ),
        (20, 25),
        ("sans-serif", 26).into_font(),
    ))?;
    after_area.draw(&Text::new(
        "After: interval phase shifted by equivalent time offsets (rate not corrected)",
        (20, 25),
        ("sans-serif", 26).into_font(),
    ))?;
    for (area, data) in [(&before_plot, before), (&after_plot, after)] {
        draw_heatmap_with_colorbar(
            area,
            (data.len(), data[0].len()),
            |row, column| safe_arg(&data[row][column]).to_degrees(),
            "Channels",
            "Elapsed time [s]",
            |v| format!("{:.0}", *v as f32 * effective_integ_time),
            "Phase (deg)",
            -180.0,
            180.0,
            9,
            |v| ((v + 180.0) / 360.0) as f64,
            |v| format!("{v:.0}"),
            spike_channels,
        )?;
    }
    root.present()?;
    Ok(())
}

pub fn plot_spike34_fit_residual<P: AsRef<Path>>(
    output_path: P,
    frequency_mhz: &[f64],
    phase0_unwrapped_deg: &[f32],
    global_fit_deg: &[f32],
    interval_fit_deg: &[f32],
    interval_delay_only_deg: &[f32],
    interval_phase_offset_deg: &[f32],
    interval_time_offset_s: &[f32],
    raw_phase_residual_deg: &[f32],
    final_phase_residual_deg: &[f32],
    raw_rate_residual_hz: &[f32],
    smoothed_rate_residual_hz: &[f32],
    spike_frequencies_mhz: &[f64],
) -> Result<(), Box<dyn std::error::Error>> {
    let n = frequency_mhz.len();
    if n == 0
        || phase0_unwrapped_deg.len() != n
        || global_fit_deg.len() != n
        || interval_fit_deg.len() != n
        || interval_delay_only_deg.len() != n
        || interval_phase_offset_deg.len() != n
        || interval_time_offset_s.len() != n
        || raw_phase_residual_deg.len() != n
        || final_phase_residual_deg.len() != n
        || raw_rate_residual_hz.len() != n
        || smoothed_rate_residual_hz.len() != n
    {
        return Err("spike34 fit/residual data has inconsistent lengths".into());
    }
    let x_min = *frequency_mhz.first().unwrap_or(&0.0);
    let x_max = *frequency_mhz.last().unwrap_or(&1.0);
    let x_range = if x_max > x_min {
        x_min..x_max
    } else {
        (x_min - 1.0)..(x_max + 1.0)
    };
    let to_series = |values: &[f32]| -> Vec<(f64, f32)> {
        frequency_mhz
            .iter()
            .zip(values)
            .filter_map(|(&x, &value)| value.is_finite().then_some((x, value)))
            .collect()
    };
    let phase0_series = to_series(phase0_unwrapped_deg);
    let fit_series = to_series(global_fit_deg);
    let interval_fit_series = to_series(interval_fit_deg);
    let delay_only_series = to_series(interval_delay_only_deg);
    let offset_series = to_series(interval_phase_offset_deg);
    let time_offset_series = to_series(interval_time_offset_s);
    let residual_series = to_series(raw_phase_residual_deg);
    let final_residual_series = to_series(final_phase_residual_deg);
    let raw_rate_residual_series = to_series(raw_rate_residual_hz);
    let smoothed_rate_residual_series = to_series(smoothed_rate_residual_hz);
    let bounds = |series: &[(f64, f32)], fallback: (f32, f32), min_margin: f32| -> (f32, f32) {
        if series.is_empty() {
            return fallback;
        }
        let min_value = series.iter().map(|(_, y)| *y).fold(f32::INFINITY, f32::min);
        let max_value = series
            .iter()
            .map(|(_, y)| *y)
            .fold(f32::NEG_INFINITY, f32::max);
        let margin = ((max_value - min_value) * 0.10).max(min_margin);
        (min_value - margin, max_value + margin)
    };
    let phase_bounds_series: Vec<(f64, f32)> = phase0_series
        .iter()
        .chain(fit_series.iter())
        .chain(interval_fit_series.iter())
        .copied()
        .collect();
    let (phase_min, phase_max) = bounds(&phase_bounds_series, (-180.0, 180.0), 5.0);
    let residual_bounds_series: Vec<(f64, f32)> = residual_series
        .iter()
        .chain(final_residual_series.iter())
        .copied()
        .collect();
    let (res_min, res_max) = bounds(&residual_bounds_series, (-10.0, 10.0), 1.0);
    let offset_bounds = bounds(&offset_series, (-10.0, 10.0), 1.0);
    let rate_bounds_series: Vec<(f64, f32)> = raw_rate_residual_series
        .iter()
        .chain(smoothed_rate_residual_series.iter())
        .copied()
        .collect();
    let (rate_min, rate_max) = bounds(&rate_bounds_series, (-1.0e-3, 1.0e-3), 1.0e-6);

    let root = PlotBitmap::new(output_path.as_ref(), (1400, 1400))
        .with_legacy_compression(CompressQuality::High)
        .into_drawing_area();
    root.fill(&WHITE)?;
    let areas = root.split_evenly((4, 1));
    let mut phase_chart = ChartBuilder::on(&areas[0])
        .caption(
            "Spike34 frequency-spectrum phase: cubic baseline and interval fit",
            ("sans-serif", 30).into_font(),
        )
        .margin(14)
        .x_label_area_size(4)
        .y_label_area_size(125)
        .build_cartesian_2d(x_range.clone(), phase_min..phase_max)?;
    phase_chart
        .configure_mesh()
        .disable_mesh()
        .x_labels(0)
        .y_desc("Fringe phase [deg]")
        .label_style(("sans-serif", 24).into_font())
        .y_label_formatter(&|value| format!("{value:.0}"))
        .axis_style(BLACK.stroke_width(2))
        .draw()?;
    phase_chart
        .draw_series(LineSeries::new(phase0_series, GREEN.stroke_width(2)))?
        .label("Integrated spectrum phase")
        .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 28, y)], GREEN.stroke_width(2)));
    phase_chart
        .draw_series(LineSeries::new(fit_series, BLUE.stroke_width(3)))?
        .label("Global robust cubic fit")
        .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 28, y)], BLUE.stroke_width(3)));
    phase_chart
        .draw_series(LineSeries::new(
            interval_fit_series,
            MAGENTA.stroke_width(2),
        ))?
        .label("Per-interval fit (cubic + delay + intercept)")
        .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 28, y)], MAGENTA.stroke_width(2)));

    let mut residual_chart = ChartBuilder::on(&areas[1])
        .margin(14)
        .x_label_area_size(4)
        .y_label_area_size(125)
        .build_cartesian_2d(x_range.clone(), res_min..res_max)?;
    residual_chart
        .configure_mesh()
        .disable_mesh()
        .x_labels(0)
        .y_desc("Phase residual [deg]")
        .label_style(("sans-serif", 24).into_font())
        .y_label_formatter(&|value| format!("{value:.0}"))
        .axis_style(BLACK.stroke_width(2))
        .draw()?;
    residual_chart
        .draw_series(LineSeries::new(residual_series, RED.stroke_width(2)))?
        .label("Raw = spectrum phase − cubic baseline")
        .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 28, y)], RED.stroke_width(2)));
    residual_chart
        .draw_series(LineSeries::new(final_residual_series, BLUE.stroke_width(2)))?
        .label("After interval delay + intercept fit")
        .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 28, y)], BLUE.stroke_width(2)));

    let mut offset_chart = ChartBuilder::on(&areas[2])
        .margin(14)
        .x_label_area_size(4)
        .y_label_area_size(125)
        .build_cartesian_2d(x_range.clone(), offset_bounds.0..offset_bounds.1)?;
    offset_chart
        .configure_mesh()
        .disable_mesh()
        .x_labels(0)
        .y_desc("Interval constant phase offset [deg]")
        .label_style(("sans-serif", 24).into_font())
        .y_label_formatter(&|value| format!("{value:.0}"))
        .axis_style(BLACK.stroke_width(2))
        .draw()?;
    offset_chart
        .draw_series(LineSeries::new(offset_series, MAGENTA.stroke_width(3)))?
        .label("Intercept after cubic baseline (delay-only stage leaves this)")
        .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 28, y)], MAGENTA.stroke_width(3)));
    offset_chart
        .draw_series(LineSeries::new(
            delay_only_series,
            BLUE.mix(0.65).stroke_width(1),
        ))?
        .label("Cubic + delay-only fit")
        .legend(|(x, y)| {
            PathElement::new(vec![(x, y), (x + 28, y)], BLUE.mix(0.65).stroke_width(1))
        });
    // Annotate each interval with the equivalent time offset.  The value is
    // derived from phase_offset/(2*pi*common_rate) and is also written to TSV.
    for &spike_frequency in spike_frequencies_mhz {
        if spike_frequency < x_min || spike_frequency > x_max {
            continue;
        }
        offset_chart.draw_series(std::iter::once(PathElement::new(
            vec![
                (spike_frequency, offset_bounds.0),
                (spike_frequency, offset_bounds.1),
            ],
            BLACK.stroke_width(2),
        )))?;
    }
    let mut interval_time_labels = Vec::new();
    let mut previous = x_min;
    for &spike_frequency in spike_frequencies_mhz.iter().chain(std::iter::once(&x_max)) {
        let center = 0.5 * (previous + spike_frequency);
        let values: Vec<f32> = frequency_mhz
            .iter()
            .zip(&time_offset_series)
            .filter_map(|(&frequency, &(_, value))| {
                (frequency >= previous && frequency <= spike_frequency && value.is_finite())
                    .then_some(value)
            })
            .collect();
        if !values.is_empty() {
            let time = values.iter().copied().sum::<f32>() / values.len() as f32;
            let phase = 0.5 * (offset_bounds.0 + offset_bounds.1);
            interval_time_labels.push((center, phase, time));
        }
        previous = spike_frequency;
    }
    for (x, y, time) in interval_time_labels {
        offset_chart.draw_series(std::iter::once(Text::new(
            format!("{time:+.2} s"),
            (x, y),
            ("sans-serif", 18).into_font(),
        )))?;
    }

    let mut rate_chart = ChartBuilder::on(&areas[3])
        .margin(14)
        .x_label_area_size(60)
        .y_label_area_size(125)
        .build_cartesian_2d(x_range.clone(), rate_min..rate_max)?;
    rate_chart
        .configure_mesh()
        .disable_mesh()
        .x_desc("Frequency [MHz]")
        .y_desc("Rate residual [Hz]")
        .label_style(("sans-serif", 24).into_font())
        .x_label_style(("sans-serif", 24).into_font())
        .y_label_style(("sans-serif", 24).into_font())
        .y_label_formatter(&|value| format!("{value:.3e}"))
        .axis_style(BLACK.stroke_width(2))
        .draw()?;
    rate_chart
        .draw_series(LineSeries::new(
            raw_rate_residual_series,
            RED.mix(0.55).stroke_width(1),
        ))?
        .label("Raw rate residual (per channel)")
        .legend(|(x, y)| {
            PathElement::new(vec![(x, y), (x + 28, y)], RED.mix(0.55).stroke_width(1))
        });
    rate_chart
        .draw_series(LineSeries::new(
            smoothed_rate_residual_series,
            BLUE.stroke_width(3),
        ))?
        .label("Smoothed rate residual (not applied in delay-only validation)")
        .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 28, y)], BLUE.stroke_width(3)));

    for chart_kind in 0..4 {
        let (y_min, y_max) = match chart_kind {
            0 => (phase_min, phase_max),
            1 => (res_min, res_max),
            2 => offset_bounds,
            _ => (rate_min, rate_max),
        };
        for &frequency in spike_frequencies_mhz {
            if frequency < x_min || frequency > x_max {
                continue;
            }
            let mut lines = Vec::new();
            let step = ((y_max - y_min) / 40.0).max(1.0e-12);
            for segment in 0..20 {
                let y0 = y_min + segment as f32 * step * 2.0;
                let y1 = (y0 + step).min(y_max);
                lines.push(PathElement::new(
                    vec![(frequency, y0), (frequency, y1)],
                    BLACK.stroke_width(2),
                ));
            }
            match chart_kind {
                0 => phase_chart.draw_series(lines)?,
                1 => residual_chart.draw_series(lines)?,
                2 => offset_chart.draw_series(lines)?,
                _ => rate_chart.draw_series(lines)?,
            };
        }
    }
    for chart in [
        &mut phase_chart,
        &mut residual_chart,
        &mut offset_chart,
        &mut rate_chart,
    ] {
        chart
            .configure_series_labels()
            .background_style(WHITE.mix(0.9))
            .border_style(BLACK.stroke_width(2))
            .label_font(("sans-serif", 18).into_font())
            .draw()?;
    }
    root.present()?;
    Ok(())
}

pub fn plot_spectrum_amplitude_heatmap_with_spikes<P: AsRef<Path>>(
    output_path: P,
    spectrum_data: &[Vec<Complex<f32>>],
    sigma: f32,
    spike_channels: &[usize],
) -> Result<(), Box<dyn std::error::Error>> {
    save_spectrum_panel(
        output_path.as_ref(),
        spectrum_data,
        sigma,
        SpectrumPanel::Amplitude,
        spike_channels,
    )
}

pub fn plot_spectrum_phase_heatmap_with_spikes<P: AsRef<Path>>(
    output_path: P,
    spectrum_data: &[Vec<Complex<f32>>],
    sigma: f32,
    spike_channels: &[usize],
) -> Result<(), Box<dyn std::error::Error>> {
    save_spectrum_panel(
        output_path.as_ref(),
        spectrum_data,
        sigma,
        SpectrumPanel::Phase,
        spike_channels,
    )
}

#[cfg(test)]
mod raster_tests {
    use super::*;

    #[test]
    fn regular_grid_matches_per_pixel_floor_mapping_in_both_directions() {
        for (width, height, cols, rows) in [
            (6u32, 7u32, 3usize, 2usize),
            (2, 3, 17, 11),
            (1, 1, 7, 4),
            (7, 8, 1, 1),
        ] {
            for flip_x in [false, true] {
                for flip_y in [false, true] {
                    let rgb =
                        rasterize_rgb_grid(width, height, cols, rows, flip_x, flip_y, |x, y| {
                            (x as u8, y as u8, 123)
                        });
                    let mut expected = Vec::new();
                    for py in 0..height {
                        for px in 0..width {
                            let x = px as usize * (cols - 1) / (width - 1).max(1) as usize;
                            let y = py as usize * (rows - 1) / (height - 1).max(1) as usize;
                            let x = if flip_x { cols - 1 - x } else { x };
                            let y = if flip_y { rows - 1 - y } else { y };
                            expected.extend([x as u8, y as u8, 123]);
                        }
                    }
                    assert_eq!(rgb, expected);
                }
            }
        }
        assert!(rasterize_rgb_grid(1, 1, 0, 1, false, false, |_, _| unreachable!()).is_empty());
    }

    #[test]
    fn irregular_grid_preserves_log_axis_edges_white_margins_and_per_pixel_overlays() {
        let rgb = rasterize_rgb_grid_on_axes_with_overlay(
            6,
            3,
            &[3.0, 2.0, 0.0],
            &[1.0, 2.0, 5.0],
            &[10f32, 11.0, 20.0, 21.0],
            (-1.0, 4.0),
            (1.0, 4.0),
            true,
            &|_, _, px, py, _, _| (px == 2 && py == 0).then_some((42, 42, 42)),
            &|v| (v as u8, v as u8, v as u8),
        );
        let values = [
            255, 21, 42, 21, 20, 255, 255, 21, 21, 21, 20, 255, 255, 11, 11, 11, 10, 255,
        ];
        assert_eq!(
            rgb,
            values.into_iter().flat_map(|v| [v; 3]).collect::<Vec<_>>()
        );
    }

    #[test]
    fn sampled_peak_includes_hidden_cells_without_evaluating_the_grid_twice() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let count = AtomicUsize::new(0);
        let samples = |x: f64, _y: f64| if x == 1.0 { 9.0 } else { 3.0 };
        let actual =
            build_sampled_heatmap_rgb_buffer(2, 3, 3, 2, 0.0, 2.0, 0.0, 1.0, None, &|x, y| {
                count.fetch_add(1, Ordering::Relaxed);
                samples(x, y)
            });
        assert_eq!(count.load(Ordering::Relaxed), 6);
        let expected =
            build_sampled_heatmap_rgb_buffer(2, 3, 3, 2, 0.0, 2.0, 0.0, 1.0, Some(9.0), &samples);
        assert_eq!(actual, expected);
    }

    #[test]
    fn overlapping_scatter_points_keep_the_same_rounded_alpha_blend() {
        let points = [(0.5, 0.5), (0.5, 0.5), (1.0, 0.0), (f64::NAN, 0.5)];
        let rgb = rasterize_scatter_layer_rgb_buffer(
            vec![255; 27],
            3,
            3,
            points.into_iter(),
            (0., 1.),
            (0., 1.),
            (0, 0, 255),
            0.4,
            0,
        );
        assert_eq!(&rgb[12..15], &[92, 92, 255]);
        assert_eq!(&rgb[24..27], &[153, 153, 255]);
        assert_eq!(&rgb[0..3], &[255; 3]);
    }

    #[test]
    fn invalid_spectrum_does_not_leave_a_truncated_image() {
        let dir = tempfile::tempdir().unwrap();
        let output = dir.path().join("spectrum.png");
        let data = [vec![Complex::new(1.0, 2.0)], vec![]];
        assert!(plot_spectrum_heatmaps(&output, &data, 0.0).is_err());
        assert!(!output.exists());
    }
}
