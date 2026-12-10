//! Experimental BiSeNet face parsing (19 semantic classes).
//!
//! BiSeNet supplies the facial-skin mask; SCRFD bounding boxes define face crops.
//! The ONNX weights carry non-commercial research restrictions.
use crate::{face::Face, img::Img};
use ort::{session::Session, value::Tensor};
use std::sync::{Mutex, OnceLock};

const SIDE: usize = 512;
const CLASSES: usize = 19;
const SKIN_CLASSES: [usize; 2] = [1, 10];
static SESSION: OnceLock<Result<Mutex<Session>, String>> = OnceLock::new();

fn model_path() -> Result<std::path::PathBuf, String> {
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let path = exe.parent().ok_or("executable has no parent directory")?
        .join("models").join("face_parsing_resnet18_v2.onnx");
    if !path.is_file() {
        return Err(format!("BiSeNet model not found: {}. Run Download-BiSeNet-Model.ps1", path.display()));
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

fn validate_logits(values: &[f32]) -> Result<(), String> {
    let expected = CLASSES * SIDE * SIDE;
    if values.len() != expected {
        return Err(format!("Unexpected BiSeNet logits length: {}, expected {expected}", values.len()));
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err("BiSeNet returned non-finite logits; refusing to build a potentially invalid skin mask".into());
    }
    Ok(())
}

fn infer_labels(resized: &image::RgbImage) -> Result<Vec<u8>, String> {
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
    let (shape, values) = outputs[0].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
    if shape.len() != 4 || shape[0] != 1 || shape[1] != CLASSES as i64 || shape[2] != SIDE as i64 || shape[3] != SIDE as i64 {
        return Err(format!("Unexpected BiSeNet output shape: {shape:?}"));
    }
    // A NaN/Inf logit can otherwise silently win or lose argmax and turn a
    // damaged model output into an apparently valid (often empty) skin mask.
    // Fail closed so the caller can stop protected Heal and report the error.
    validate_logits(values)?;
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

/// Face geometry fields (cx/cy/fw/fh) are normalized by image width.
/// Keep both crop coordinates in that same width-based coordinate system.
fn face_center_px(face: &Face, image_width: usize) -> (f32, f32) {
    (face.cx * image_width as f32, face.cy * image_width as f32)
}

/// Face-cropped BiSeNet skin mask mapped back to the original image.
/// Class 1 is skin in the upstream 19-class CelebAMask-HQ contract.
pub fn skin_mask(img: &Img, face: &Face) -> Result<Vec<f32>, String> {
    if img.w == 0 || img.h == 0 { return Err("Cannot parse an empty image".into()); }
    if face.score <= 0.0 || face.fw <= 0.0 || face.fh <= 0.0 { return Err("BiSeNet requires a valid SCRFD bounding box".into()); }
    // SCRFD bbox is the crop anchor. Expand it on every side so the crop includes
    // hairline/forehead, chin and cheeks even for tilted/profile detections.
    let box_w = face.fw * img.w as f32;
    let box_h = face.fh * img.w as f32;
    let eye_dist = crate::face::Geometry::of(face).eye_dist;
    let side = (box_w * 1.65).max(box_h * 1.50).max(eye_dist * 3.60).ceil().max(64.0) as usize;
    let centre_x = face.cx * img.w as f32;
    let centre_y = face.cy * img.w as f32;
    let left = centre_x - side as f32 * 0.5;
    let top = centre_y - side as f32 * 0.5;
    let rgb = img.to_rgb8();
    let mut crop = image::RgbImage::new(side as u32, side as u32);
    for y in 0..side {
        for x in 0..side {
            let sx = (left + x as f32).round().clamp(0.0, (img.w - 1) as f32) as u32;
            let sy = (top + y as f32).round().clamp(0.0, (img.h - 1) as f32) as u32;
            crop.put_pixel(x as u32, y as u32, *rgb.get_pixel(sx, sy));
        }
    }
    let resized = image::imageops::resize(&crop, SIDE as u32, SIDE as u32, image::imageops::FilterType::Triangle);
    let labels = infer_labels(&resized)?;
    let mut mask = vec![0.0f32; img.w * img.h];
    let x0 = left.floor().max(0.0) as usize;
    let y0 = top.floor().max(0.0) as usize;
    let x1 = (left + side as f32).ceil().min(img.w as f32) as usize;
    let y1 = (top + side as f32).ceil().min(img.h as f32) as usize;
    for y in y0..y1 {
        for x in x0..x1 {
            let mx = (((x as f32 + 0.5 - left) / side as f32) * SIDE as f32).floor().clamp(0.0, (SIDE - 1) as f32) as usize;
            let my = (((y as f32 + 0.5 - top) / side as f32) * SIDE as f32).floor().clamp(0.0, (SIDE - 1) as f32) as usize;
            if SKIN_CLASSES.contains(&(labels[my * SIDE + mx] as usize)) {
                mask[y * img.w + x] = 1.0;
            }
        }
    }
    Ok(mask)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn portrait_face_crop_uses_width_normalized_vertical_coordinate() {
        let face = Face::from_detection(
            [100.0, 400.0, 300.0, 800.0],
            [[240.0, 480.0], [160.0, 480.0], [200.0, 560.0], [220.0, 640.0], [180.0, 640.0]],
            0.9,
            1000,
        );
        let (cx, cy) = face_center_px(&face, 1000);
        assert!((cx - 200.0).abs() < 0.01);
        assert!((cy - 600.0).abs() < 0.01);
        // A 1000×2000 portrait must not scale this y-coordinate by image height.
        assert!((cy - face.cy * 2000.0).abs() > 100.0);
    }

    #[test]
    fn semantic_class_ids_match_upstream_model_contract() {
        assert_eq!(CLASSES, 19);
        assert_eq!(SKIN_CLASSES, [1, 10]);
        assert_eq!(SIDE * SIDE, 262_144);
    }

    #[test]
    fn logits_validation_rejects_wrong_length() {
        assert!(validate_logits(&[0.0; 8]).unwrap_err().contains("length"));
    }

    #[test]
    fn logits_validation_rejects_nan_and_infinity() {
        let mut logits = vec![0.0; CLASSES * SIDE * SIDE];
        logits[17] = f32::NAN;
        assert!(validate_logits(&logits).unwrap_err().contains("non-finite"));
        logits[17] = f32::INFINITY;
        assert!(validate_logits(&logits).unwrap_err().contains("non-finite"));
    }

    #[test]
    fn logits_validation_accepts_finite_model_output() {
        let logits = vec![0.0; CLASSES * SIDE * SIDE];
        assert!(validate_logits(&logits).is_ok());
    }

    #[test]
    fn empty_input_is_rejected_before_model_initialization() {
        let img = Img { w: 0, h: 0, d: Vec::new() };
        assert!(skin_mask(&img, &Face::empty()).unwrap_err().contains("empty image"));
    }
}
