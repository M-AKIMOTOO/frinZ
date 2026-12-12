use memmap2::{Mmap, MmapMut, MmapOptions};
use std::error::Error;
use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use zstd::stream::read::Decoder;

pub enum InputData {
    Mmap(Mmap),
    CopyOnWrite(MmapMut),
    Buffer(Vec<u8>),
}

impl InputData {
    pub fn as_slice(&self) -> &[u8] {
        match self {
            Self::Mmap(mmap) => &mmap[..],
            Self::CopyOnWrite(mmap) => &mmap[..],
            Self::Buffer(buffer) => buffer.as_slice(),
        }
    }

    pub fn as_mut_slice(&mut self) -> Option<&mut [u8]> {
        match self {
            Self::CopyOnWrite(mmap) => Some(&mut mmap[..]),
            Self::Buffer(buffer) => Some(buffer.as_mut_slice()),
            Self::Mmap(_) => None,
        }
    }
}

fn is_zstd_input(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| ext.eq_ignore_ascii_case("zst"))
        .unwrap_or(false)
}

pub fn read_input_prefix(path: &Path, len: usize) -> Result<Vec<u8>, Box<dyn Error>> {
    let mut buf = vec![0u8; len];
    if is_zstd_input(path) {
        let file = File::open(path)?;
        let mut decoder = Decoder::new(file)?;
        decoder.read_exact(&mut buf)?;
    } else {
        let mut file = File::open(path)?;
        file.read_exact(&mut buf)?;
    }
    Ok(buf)
}

pub fn read_input_bytes(path: &Path) -> Result<Vec<u8>, Box<dyn Error>> {
    if is_zstd_input(path) {
        let file = File::open(path)?;
        let mut decoder = Decoder::new(file)?;
        let mut buffer = Vec::new();
        decoder.read_to_end(&mut buffer)?;
        Ok(buffer)
    } else {
        Ok(fs::read(path)?)
    }
}

pub fn open_input_data(path: &Path) -> Result<InputData, Box<dyn Error>> {
    if is_zstd_input(path) {
        let decoded = decompress_to_file(path)?;
        let mmap = unsafe { Mmap::map(&decoded)? };
        Ok(InputData::Mmap(mmap))
    } else {
        let file = File::open(path)?;
        let mmap = unsafe { Mmap::map(&file)? };
        Ok(InputData::Mmap(mmap))
    }
}

/// Use the same raw, copy-on-write subtraction before any sky-domain analysis.
pub(crate) fn open_sky_data(
    path: &Path,
    args: &crate::args::Args,
) -> Result<InputData, Box<dyn Error>> {
    let Some(model) = &args.contamination_subtract else {
        return open_input_data(path);
    };
    let mut input = open_input_data_copy_on_write(path)?;
    crate::contamination::apply_contamination_subtract(
        input
            .as_mut_slice()
            .ok_or("expected writable private mapping")?,
        path,
        model,
        args.bandpass.as_deref(),
    )?;
    Ok(input)
}

pub fn open_input_data_copy_on_write(path: &Path) -> Result<InputData, Box<dyn Error>> {
    if is_zstd_input(path) {
        let decoded = decompress_to_file(path)?;
        let mmap = unsafe { MmapOptions::new().map_mut(&decoded)? };
        Ok(InputData::CopyOnWrite(mmap))
    } else {
        let file = File::open(path)?;
        let mmap = unsafe { MmapOptions::new().map_copy(&file)? };
        Ok(InputData::CopyOnWrite(mmap))
    }
}

// Keep decoded input in a temporary backing file instead of a file-sized Vec.
// TMPDIR can select a disk with enough space for large compressed observations.
fn decompress_to_file(path: &Path) -> Result<File, Box<dyn Error>> {
    let mut decoder = Decoder::new(File::open(path)?)?;
    let mut decoded = tempfile::tempfile()?;
    io::copy(&mut decoder, &mut decoded)?;
    Ok(decoded)
}

#[allow(dead_code)]
pub fn open_input_mmap(path: &Path) -> Result<Mmap, Box<dyn Error>> {
    if is_zstd_input(path) {
        return Err("zstd-compressed input cannot be memory-mapped directly; use open_input_data or read_input_bytes".into());
    }

    let file = File::open(path)?;
    let mmap = unsafe { Mmap::map(&file)? };
    Ok(mmap)
}

#[allow(dead_code)]
pub fn output_stem_from_path(path: &Path) -> Result<String, Box<dyn Error>> {
    let stem = if is_zstd_input(path) {
        PathBuf::from(path.file_stem().ok_or("Invalid input filename")?)
            .file_stem()
            .ok_or("Invalid compressed input filename")?
            .to_string_lossy()
            .to_string()
    } else {
        path.file_stem()
            .ok_or("Invalid input filename")?
            .to_string_lossy()
            .to_string()
    };
    Ok(stem)
}
