//! Plotters RGB drawing with a single lossless PNG write.
//!
//! Plotters' file backend always runs the adaptive PNG filters. Keeping the
//! RGB buffer here lets us use a fixed filter and propagate write errors
//! through `present`, while still using Plotters' rasterizer for every mark.
use crate::png_compress::{compress_png_with_mode, CompressQuality};
use plotters::prelude::{BitMapBackend, DrawingBackend};
use plotters_backend::{
    BackendColor, BackendCoord, BackendStyle, BackendTextStyle, DrawingErrorKind,
};
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

/// Select the previous encoder and any plot-specific palette compression.
pub fn legacy_png() -> bool {
    std::env::var_os("FRINZ_PNG_MODE").is_some_and(|v| v == "legacy")
}

/// RGB plot buffer. Call `present()` on the drawing area to write the image.
/// Dropping the buffer without presenting it discards a partial plot.
pub struct PlotBitmap<'a> {
    path: &'a Path,
    size: (u32, u32),
    pixels: Vec<u8>,
    legacy_compression: Option<CompressQuality>,
}

impl<'a> PlotBitmap<'a> {
    pub fn new<P: AsRef<Path> + ?Sized>(path: &'a P, size: (u32, u32)) -> Self {
        let (w, h) = size;
        let len = (w as usize)
            .checked_mul(h as usize)
            .and_then(|n| n.checked_mul(3))
            .expect("plot dimensions overflow");
        Self {
            path: path.as_ref(),
            size,
            pixels: vec![0; len],
            legacy_compression: None,
        }
    }

    pub(crate) fn with_legacy_compression(mut self, quality: CompressQuality) -> Self {
        self.legacy_compression = Some(quality);
        self
    }

    #[inline]
    fn bitmap(&mut self) -> BitMapBackend<'_> {
        BitMapBackend::with_buffer(&mut self.pixels, self.size)
    }

    fn save_png(&self, legacy: bool) -> io::Result<()> {
        let mut file = BufWriter::new(File::create(self.path)?);
        let mut encoder = png::Encoder::new(&mut file, self.size.0, self.size.1);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_compression(png::Compression::Fast);
        if legacy {
            // Same as the original Plotters image 0.24 PNG encoder.
            encoder.set_filter(png::FilterType::Sub);
            encoder.set_adaptive_filter(png::AdaptiveFilterType::Adaptive);
        } else {
            // Paeth handles both repeated rows in heatmaps and large flat
            // backgrounds without trying five filters on every scanline.
            encoder.set_filter(png::FilterType::Paeth);
        }
        let mut writer = encoder.write_header()?;
        writer.write_image_data(&self.pixels)?;
        writer.finish()?;
        file.flush()
    }
}

type BitmapError = <BitMapBackend<'static> as DrawingBackend>::ErrorType;
type DrawResult = Result<(), DrawingErrorKind<BitmapError>>;

impl DrawingBackend for PlotBitmap<'_> {
    type ErrorType = BitmapError;

    fn get_size(&self) -> (u32, u32) {
        self.size
    }

    fn ensure_prepared(&mut self) -> DrawResult {
        Ok(())
    }

    fn present(&mut self) -> DrawResult {
        if !self
            .path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("png"))
        {
            // Preserve format selection for callers supplying non-PNG paths.
            let mut backend = BitMapBackend::new(self.path, self.size);
            backend.blit_bitmap((0, 0), self.size, &self.pixels)?;
            return backend.present();
        }
        let legacy = legacy_png();
        self.save_png(legacy)
            .map_err(|e| DrawingErrorKind::DrawingError(BitmapError::IOError(e)))?;
        if legacy {
            if let Some(quality) = self.legacy_compression {
                compress_png_with_mode(self.path, quality);
            }
        }
        Ok(())
    }

    #[inline]
    fn draw_pixel(&mut self, point: BackendCoord, color: BackendColor) -> DrawResult {
        self.bitmap().draw_pixel(point, color)
    }

    fn draw_line<S: BackendStyle>(
        &mut self,
        from: BackendCoord,
        to: BackendCoord,
        style: &S,
    ) -> DrawResult {
        self.bitmap().draw_line(from, to, style)
    }

    fn draw_rect<S: BackendStyle>(
        &mut self,
        from: BackendCoord,
        to: BackendCoord,
        style: &S,
        fill: bool,
    ) -> DrawResult {
        self.bitmap().draw_rect(from, to, style, fill)
    }

    // Delegate complete primitives so glyphs and markers do not have to
    // construct a new bitmap view for every individual pixel.
    fn draw_text<S: BackendTextStyle>(
        &mut self,
        text: &str,
        style: &S,
        pos: BackendCoord,
    ) -> DrawResult {
        self.bitmap().draw_text(text, style, pos)
    }

    fn draw_circle<S: BackendStyle>(
        &mut self,
        center: BackendCoord,
        radius: u32,
        style: &S,
        fill: bool,
    ) -> DrawResult {
        self.bitmap().draw_circle(center, radius, style, fill)
    }

    fn draw_path<S: BackendStyle, I: IntoIterator<Item = BackendCoord>>(
        &mut self,
        path: I,
        style: &S,
    ) -> DrawResult {
        self.bitmap().draw_path(path, style)
    }

    fn blit_bitmap(&mut self, pos: BackendCoord, size: (u32, u32), src: &[u8]) -> DrawResult {
        self.bitmap().blit_bitmap(pos, size, src)
    }
}

#[cfg(test)]
mod tests {
    use super::PlotBitmap;
    use plotters::prelude::*;

    fn draw_sample<B: DrawingBackend>(b: &mut B) {
        b.draw_rect((0, 0), (64, 48), &WHITE, true).unwrap();
        b.draw_rect((2, 3), (25, 34), &BLUE.mix(0.25), true)
            .unwrap();
        b.draw_path([(1, 1), (62, 45), (4, 17)], &RED.stroke_width(2))
            .unwrap();
        b.draw_circle((30, 20), 9, &GREEN.mix(0.75), true).unwrap();
        b.blit_bitmap((14, 1), (2, 1), &[0, 1, 2, 253, 254, 255])
            .unwrap();
    }

    #[test]
    fn png_pixels_match_plotters_and_legacy_bytes_match_the_original_encoder() {
        let dir = tempfile::tempdir().unwrap();
        let original = dir.path().join("original.png");
        let actual = dir.path().join("actual.png");
        let size = (64, 48);
        {
            let mut plotters = BitMapBackend::new(&original, size);
            draw_sample(&mut plotters);
            plotters.present().unwrap();
        }
        let mut bitmap = PlotBitmap::new(&actual, size);
        draw_sample(&mut bitmap);
        bitmap.save_png(false).unwrap();
        assert_eq!(
            image::open(&original).unwrap().to_rgb8(),
            image::open(&actual).unwrap().to_rgb8()
        );
        bitmap.save_png(true).unwrap();
        assert_eq!(
            std::fs::read(&original).unwrap(),
            std::fs::read(&actual).unwrap()
        );
    }

    #[test]
    fn present_reports_write_failures_and_drop_does_not_save_partial_plots() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("partial.png");
        draw_sample(&mut PlotBitmap::new(&path, (64, 48)));
        assert!(!path.exists());
        let missing = dir.path().join("missing").join("plot.png");
        let mut bitmap = PlotBitmap::new(&missing, (64, 48));
        assert!(bitmap.present().is_err());
    }
}
