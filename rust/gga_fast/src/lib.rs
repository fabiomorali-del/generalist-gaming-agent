use pyo3::prelude::*;
use image::ImageReader;
use image::GenericImageView;
use std::io::Cursor;

/// Decode a JPEG and return a coarse grid of average RGB values.
/// Output length = grid_w * grid_h * 3 (f32), row-major.
#[pyfunction]
fn scene_grid(jpeg: &[u8], grid_w: usize, grid_h: usize) -> PyResult<Vec<f32>> {
    if grid_w == 0 || grid_h == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err("grid dims must be > 0"));
    }
    let img = ImageReader::new(Cursor::new(jpeg))
        .with_guessed_format()
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?
        .decode()
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    let (w, h) = img.dimensions();
    let rgb = img.to_rgb8();
    let mut out = vec![0.0f32; grid_w * grid_h * 3];
    let mut counts = vec![0u32; grid_w * grid_h];
    for y in 0..h {
        let gy = (y as usize * grid_h) / h as usize;
        for x in 0..w {
            let gx = (x as usize * grid_w) / w as usize;
            let idx = gy * grid_w + gx;
            let p = rgb.get_pixel(x, y);
            out[idx * 3] += p[0] as f32;
            out[idx * 3 + 1] += p[1] as f32;
            out[idx * 3 + 2] += p[2] as f32;
            counts[idx] += 1;
        }
    }
    for i in 0..(grid_w * grid_h) {
        let c = counts[i].max(1) as f32;
        out[i * 3] /= c;
        out[i * 3 + 1] /= c;
        out[i * 3 + 2] /= c;
    }
    Ok(out)
}

/// Fast 64-bit signature of a JPEG's decoded pixels (FNV-1a over RGB).
#[pyfunction]
fn frame_hash(jpeg: &[u8]) -> PyResult<u64> {
    let img = ImageReader::new(Cursor::new(jpeg))
        .with_guessed_format()
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?
        .decode()
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    let rgb = img.to_rgb8();
    let mut hash: u64 = 0xcbf29ce484222325;
    for byte in rgb.as_raw() {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    Ok(hash)
}

/// Percentage of pixels (0..1) that differ between two JPEGs beyond `threshold` per channel.
#[pyfunction]
fn frame_diff(a: &[u8], b: &[u8], threshold: u8) -> PyResult<f64> {
    let ia = ImageReader::new(Cursor::new(a)).with_guessed_format()
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?
        .decode().map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    let ib = ImageReader::new(Cursor::new(b)).with_guessed_format()
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?
        .decode().map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    let (wa, ha) = ia.dimensions();
    let (wb, hb) = ib.dimensions();
    if wa != wb || ha != hb { return Ok(1.0); }
    let ra = ia.to_rgb8();
    let rb = ib.to_rgb8();
    let mut diff = 0u64;
    let total = (wa * ha) as u64;
    for i in 0..(wa * ha) as usize {
        let base = i*3;
        let pa0 = ra.as_raw()[base]; let pa1 = ra.as_raw()[base+1]; let pa2 = ra.as_raw()[base+2];
        let pb0 = rb.as_raw()[base]; let pb1 = rb.as_raw()[base+1]; let pb2 = rb.as_raw()[base+2];
        if (pa0 as i16 - pb0 as i16).abs() as u8 > threshold ||
           (pa1 as i16 - pb1 as i16).abs() as u8 > threshold ||
           (pa2 as i16 - pb2 as i16).abs() as u8 > threshold {
            diff += 1;
        }
    }
    Ok(diff as f64 / total as f64)
}

/// Fast 16-bin RGB histogram (48 values) for a JPEG, normalized.
#[pyfunction]
fn color_histogram(jpeg: &[u8]) -> PyResult<Vec<f32>> {
    let img = ImageReader::new(Cursor::new(jpeg)).with_guessed_format()
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?
        .decode().map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    let rgb = img.to_rgb8();
    let mut hist = vec![0.0f32; 48];
    for p in rgb.as_raw().chunks(3) {
        hist[(p[0] as usize) / 16] += 1.0;
        hist[16 + (p[1] as usize) / 16] += 1.0;
        hist[32 + (p[2] as usize) / 16] += 1.0;
    }
    let n = rgb.as_raw().len() as f32 / 3.0;
    for h in hist.iter_mut() { *h /= n; }
    Ok(hist)
}

/// Centers (as frame fractions) of regions that changed between two JPEGs beyond threshold.
#[pyfunction]
fn motion_centers(a: &[u8], b: &[u8], threshold: u8, grid: usize) -> PyResult<Vec<(f32, f32)>> {
    let ia = ImageReader::new(Cursor::new(a)).with_guessed_format()
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?
        .decode().map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    let ib = ImageReader::new(Cursor::new(b)).with_guessed_format()
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?
        .decode().map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    let (w, h) = ia.dimensions();
    if w != ib.dimensions().0 || h != ib.dimensions().1 { return Ok(vec![]); }
    let ra = ia.to_rgb8(); let rb = ib.to_rgb8();
    // grid of changed cells
    let gw = grid; let gh = grid;
    let mut changed = vec![0u32; gw * gh];
    for y in 0..h {
        let gy = (y as usize * gh) / h as usize;
        for x in 0..w {
            let gx = (x as usize * gw) / w as usize;
            let base = (y * w + x) as usize * 3;
            let d0 = (ra.as_raw()[base] as i16 - rb.as_raw()[base] as i16).abs() as u8;
            let d1 = (ra.as_raw()[base+1] as i16 - rb.as_raw()[base+1] as i16).abs() as u8;
            let d2 = (ra.as_raw()[base+2] as i16 - rb.as_raw()[base+2] as i16).abs() as u8;
            if d0 > threshold || d1 > threshold || d2 > threshold {
                changed[gy * gw + gx] += 1;
            }
        }
    }
    // find blobs of changed cells
    let mut seen = vec![false; gw * gh];
    let mut centers = Vec::new();
    for start in 0..(gw * gh) {
        if seen[start] || changed[start] == 0 { continue; }
        let mut stack = vec![start];
        seen[start] = true;
        let mut cells = Vec::new();
        while let Some(c) = stack.pop() {
            cells.push(c);
            let x = c % gw; let y = c / gw;
            for (nx, ny) in [(x+1,y),(x.wrapping_sub(1),y),(x,y+1),(x,y.wrapping_sub(1))] {
                if nx < gw && ny < gh {
                    let n = ny * gw + nx;
                    if !seen[n] && changed[n] > 0 {
                        seen[n] = true;
                        stack.push(n);
                    }
                }
            }
        }
        if cells.len() >= 2 {
            let cx = cells.iter().map(|&c| (c % gw) as f32 + 0.5).sum::<f32>() / cells.len() as f32 / gw as f32;
            let cy = cells.iter().map(|&c| (c / gw) as f32 + 0.5).sum::<f32>() / cells.len() as f32 / gh as f32;
            centers.push((cx, cy));
        }
    }
    Ok(centers)
}

#[pymodule]
mod gga_fast {
    use super::*;
    #[pymodule_init]
    fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_function(wrap_pyfunction!(scene_grid, m)?)?;
        m.add_function(wrap_pyfunction!(frame_hash, m)?)?;
        m.add_function(wrap_pyfunction!(frame_diff, m)?)?;
        m.add_function(wrap_pyfunction!(color_histogram, m)?)?;
        m.add_function(wrap_pyfunction!(motion_centers, m)?)?;
        Ok(())
    }
}