//! Experimental BiSeNet face parsing (19 semantic classes).
//!
//! This module is diagnostic only. It never feeds the Heal pipeline or changes
//! SCRFD/MediaPipe detection. The ONNX weights are downloaded separately because
//! their training dataset carries non-commercial research restrictions.
use crate::img::Img;
use ort::{session::Session, value::Tensor};
use std::sync::{Mutex, OnceLock};

const SIDE: usize = 512;
const CLASSES: usize = 19;
static SESSION: OnceLock<Result<Mutex<Session>, String>> = OnceLock::new();

fn model_path() -> Result<std::path::PathBuf, String> {
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let path = exe.parent().ok_or("executable has no parent directory")?
        .join("models").join("face_parsing_resnet18_v2.onnx");
    if !path.is_file() {
        return Err(format!("BiSeNet model not found: {}. Run tools\\download_bisenet_model.ps1", path.display()));
    }
    Ok(path)
}

fn init() -> Result<Mutex<Session>, String> {
    crate::ort_runtime::init()?;
    let session = Session::builder().map_err(|e| e.to_string())?
        .with_intra_threads(2).map_err(|e| e.to_string())?
        .commit_from_file(model_path()?).map_err(|e| e.to_string())?;
    Ok(Mutex::new(session))
}

/// Run BiSeNet on a complete portrait and return one class ID per 512x512 pixel.
/// Class IDs follow yakhyo/face-parsing (0 background, 1 skin, ... 18 hat).
pub fn predict(img: &Img) -> Result<Vec<u8>, String> {
    if img.w == 0 || img.h == 0 { return Err("Cannot parse an empty image".into()); }
    let resized = image::imageops::resize(
        &img.to_rgb8(), SIDE as u32, SIDE as u32, image::imageops::FilterType::Triangle
    );
    let mean = [0.485f32, 0.456, 0.406];
    let std = [0.229f32, 0.224, 0.225];
    let mut input = vec![0.0f32; 3 * SIDE * SIDE];
    for (x, y, pixel) in resized.enumerate_pixels() {
        let i = y as usize * SIDE + x as usize;
        for c in 0..3 {
            input[c * SIDE * SIDE + i] = (pixel[c] as f32 / 255.0 - mean[c]) / std[c];
        }
    }
    let mut session = SESSION.get_or_init(init).as_ref().map_err(Clone::clone)?
        .lock().map_err(|e| e.to_string())?;
    let tensor = Tensor::from_array(([1, 3, SIDE, SIDE], input)).map_err(|e| e.to_string())?;
    let outputs = session.run(ort::inputs![tensor]).map_err(|e| e.to_string())?;
    if outputs.is_empty() { return Err("BiSeNet returned no output tensors".into()); }
    let (shape, values) = outputs[0].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
    if shape.len() != 4 || shape[0] != 1 || shape[1] != CLASSES as i64 || shape[2] != SIDE as i64 || shape[3] != SIDE as i64 {
        return Err(format!("Unexpected BiSeNet output shape: {shape:?}"));
    }
    let mut labels = vec![0u8; SIDE * SIDE];
    for i in 0..SIDE * SIDE {
        let mut best_class = 0usize;
        let mut best_score = f32::NEG_INFINITY;
        for class_id in 0..CLASSES {
            let score = values[class_id * SIDE * SIDE + i];
            if score > best_score { best_score = score; best_class = class_id; }
        }
        labels[i] = best_class as u8;
    }
    Ok(labels)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn semantic_class_ids_match_upstream_model_contract() {
        assert_eq!(CLASSES, 19);
        assert_eq!(SIDE * SIDE, 262_144);
    }
    #[test]
    fn empty_input_is_rejected_before_model_initialization() {
        let img = Img { w: 0, h: 0, d: Vec::new() };
        assert!(predict(&img).unwrap_err().contains("empty image"));
    }
}
