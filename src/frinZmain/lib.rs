#![allow(non_snake_case)]

pub mod analysis;
pub mod api;
pub mod args;
pub mod bandpass;
pub mod bispectrum;
pub mod contamination;
pub mod fft;
pub mod fits_output;
pub mod fitting;
pub mod folding;
pub mod frmap;
pub mod header;
pub mod history;
pub mod inband;
#[path = "inbeamVLBI.rs"]
pub mod inbeam_vlbi;
pub mod input_support;
pub mod logo;
pub mod maser;
pub mod measurement;
pub mod mkcor;
pub mod search;
pub mod spike34m;
pub mod stfft;

pub mod earth_rotation_imaging;
pub mod mbcor;
pub mod multisideband;
pub mod norm_acf;
#[path = "../noise.rs"]
mod noise;
pub mod npy_output;
pub mod output;
pub mod phsref;
pub mod plot;
pub mod plot_bitmap;
pub mod png_compress;
pub mod processing;
pub mod raw_visibility;
pub mod read;
pub mod rfi;
pub mod uptimeplot;
pub mod utils;
pub mod uv;
pub mod wwz;

pub use api::{
    apply_delay_rate_correction, delay_search, delay_search_at_times, frequency_spectrum,
    fringe_search, read_bandpass, read_cor, read_cor_with_options, search_cor_bytes,
    FrequencySpectrum, FringeSearchOutput, LibraryOptions, PhaseCorrection, SearchMode,
};
pub use header::CorHeader;
pub use read::{
    read_cor_bytes, read_cor_file, read_cor_file_with_options, CorData, CorReadOptions,
};
