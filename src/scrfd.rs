//! SCRFD-2.5G face detector (InsightFace pretrained weights; non-commercial research use).
//! The model is loaded from the packaged models directory so the binary stays small.
use crate::{face::{Face, Geometry}, img::Img};
use ort::{session::Session, value::Tensor};
use std::sync::{Mutex, OnceLock};

const SIDE: usize = 640;
const TILE: usize = 1024;
const TILE_OVERLAP: usize = 256;
const SCORE_THRESHOLD: f32 = 0.55;
const MAX_FACES: usize = 12;
static SESSION: OnceLock<Result<Mutex<Session>, String>> = OnceLock::new();

fn model_path() -> Result<std::path::PathBuf, String> {
    let path = if let Some(configured) = std::env::var_os("RETOUCH_SCRFD_MODEL") {
        std::path::PathBuf::from(configured)
    } else {
        std::env::current_exe().map_err(|e| e.to_string())?
            .parent().ok_or("executable has no parent directory")?
            .join("models").join("scrfd_2.5g.onnx")
    };
    if !path.is_file() { return Err(format!("SCRFD model not found: {}", path.display())); }
    Ok(path)
}

fn init() -> Result<Mutex<Session>, String> {
    crate::ort_runtime::init()?;
    let path = model_path()?;
    let session = Session::builder().map_err(|e| e.to_string())?
        .with_intra_threads(2).map_err(|e| e.to_string())?
        .commit_from_file(path).map_err(|e| e.to_string())?;
    Ok(Mutex::new(session))
}

#[derive(Clone, Copy)]
struct Candidate { bounds: [f32; 4], face: Face }

fn iou(a: [f32; 4], b: [f32; 4]) -> f32 {
    let common = (a[2].min(b[2])-a[0].max(b[0])).max(0.0) * (a[3].min(b[3])-a[1].max(b[1])).max(0.0);
    if common <= 0.0 { return 0.0; }
    common / (((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - common).max(1.0))
}

fn output_at<'a>(outputs: &'a ort::session::SessionOutputs<'_>, index: usize) -> Result<&'a [f32], String> {
    if index >= outputs.len() {
        return Err(format!("SCRFD output #{index} missing; model returned {} outputs: {}",
                outputs.len(), outputs.keys().collect::<Vec<_>>().join(", ")));
    }
    let value = &outputs[index];
    value.try_extract_tensor::<f32>().map(|(_, data)| data).map_err(|e| e.to_string())
}

fn infer_view(img: &Img, offset_x: usize, offset_y: usize, full_width: usize) -> Result<Vec<Candidate>, String> {
    let scale = SIDE as f32 / img.w.max(img.h) as f32;
    let (rw, rh) = (((img.w as f32*scale).round() as usize).clamp(1,SIDE), ((img.h as f32*scale).round() as usize).clamp(1,SIDE));
    let (sx, sy) = (img.w as f32/rw as f32, img.h as f32/rh as f32);
    let resized = image::imageops::resize(&img.to_rgb8(), rw as u32, rh as u32, image::imageops::FilterType::Triangle);
    let mut input = vec![0.0f32; 3*SIDE*SIDE];
    for (x,y,p) in resized.enumerate_pixels() {
        let i=y as usize*SIDE+x as usize;
        for c in 0..3 { input[c*SIDE*SIDE+i]=(p[c] as f32-127.5)/128.0; }
    }
    let mut session=SESSION.get_or_init(init).as_ref().map_err(Clone::clone)?.lock().map_err(|e|e.to_string())?;
    let tensor=Tensor::from_array(([1,3,SIDE,SIDE],input)).map_err(|e|e.to_string())?;
    let outputs=session.run(ort::inputs![tensor]).map_err(|e|e.to_string())?;
    let mut candidates=Vec::new();
    // InsightFace SCRFD exports the nine tensors in three groups:
    // scores for strides 8/16/32, boxes for 8/16/32, then 5-point landmarks.
    // Output names vary between ONNX exports, so use the canonical output order.
    if outputs.len() != 9 {
        return Err(format!("SCRFD expected 9 outputs, got {}: {}",
            outputs.len(), outputs.keys().collect::<Vec<_>>().join(", ")));
    }
    for (level, stride) in [8usize,16,32].into_iter().enumerate() {
        let scores=output_at(&outputs,level)?;
        let boxes=output_at(&outputs,level+3)?;
        let points=output_at(&outputs,level+6)?;
        let cells=(SIDE/stride)*(SIDE/stride);
        let anchors=cells*2;
        if scores.len()!=anchors || boxes.len()!=anchors*4 || points.len()!=anchors*10 {
            return Err(format!("SCRFD stride {stride} shape mismatch: score {}, bbox {}, kps {}",scores.len(),boxes.len(),points.len()));
        }
        for a in 0..anchors {
            let score=scores[a].clamp(0.0,1.0);
            if !score.is_finite() || score<SCORE_THRESHOLD { continue; }
            let cell=a/2;
            let (gx,gy)=((cell%(SIDE/stride)) as f32,(cell/(SIDE/stride)) as f32);
            let (cx,cy)=(gx*stride as f32,gy*stride as f32);
            let b=&boxes[a*4..a*4+4];
            let bounds=[(cx-b[0]*stride as f32)*sx+offset_x as f32,(cy-b[1]*stride as f32)*sy+offset_y as f32,
                (cx+b[2]*stride as f32)*sx+offset_x as f32,(cy+b[3]*stride as f32)*sy+offset_y as f32];
            if bounds.iter().any(|v|!v.is_finite()) || bounds[2]-bounds[0]<8.0 || bounds[3]-bounds[1]<8.0 {continue;}
            let mut lm=[[0.0f32;2];5];
            for k in 0..5 {
                lm[k]=[(cx+points[a*10+k*2]*stride as f32)*sx+offset_x as f32,(cy+points[a*10+k*2+1]*stride as f32)*sy+offset_y as f32];
            }
            if lm.iter().flatten().any(|v|!v.is_finite()) {continue;}
            let g=Geometry::of_points(&lm);
            if g.eye_dist<7.0 || g.eye_to_mouth<7.0 || g.eye_dist>2.5*g.eye_to_mouth || g.eye_to_mouth>2.8*g.eye_dist {continue;}
            candidates.push(Candidate{bounds,face:Face::from_detection(bounds,lm,score,full_width)});
        }
    }
    Ok(candidates)
}


fn tile_starts(len: usize) -> Vec<usize> {
    if len <= TILE { return vec![0]; }
    let stride = TILE - TILE_OVERLAP;
    let span = len - TILE;
    let count = (span + stride - 1) / stride + 1;
    (0..count).map(|i| i * span / (count - 1)).collect()
}
fn crop_img(img: &Img, x0: usize, y0: usize, w: usize, h: usize) -> Img {
    let mut d = Vec::with_capacity(w*h*3);
    for y in y0..y0+h {
        let start = (y*img.w+x0)*3;
        d.extend_from_slice(&img.d[start..start+w*3]);
    }
    Img { w, h, d }
}
fn zoom_starts(len: usize) -> Vec<usize> {
    if len < 96 { return vec![0]; }
    let crop = ((len as f32 * 0.90).round() as usize).clamp(96, len);
    if crop == len { return vec![0]; }
    vec![0, (len-crop)/2, len-crop]
}

fn infer(img: &Img) -> Result<Vec<Face>, String> {
    let mut candidates = Vec::new();
    if img.w <= TILE && img.h <= TILE {
        candidates.extend(infer_view(img, 0, 0, img.w)?);
        // Close-up portraits can occupy most of a modest-resolution frame.
        // If the full-frame pass finds nothing, retry overlapping 90% crops:
        // the face becomes slightly larger to SCRFD without changing its model,
        // score threshold, or keypoint geometry checks.
        if candidates.is_empty() && img.w >= 160 && img.h >= 160 {
            let cw = ((img.w as f32 * 0.90).round() as usize).clamp(96, img.w);
            let ch = ((img.h as f32 * 0.90).round() as usize).clamp(96, img.h);
            for y in zoom_starts(img.h) {
                for x in zoom_starts(img.w) {
                    candidates.extend(infer_view(&crop_img(img, x, y, cw, ch), x, y, img.w)?);
                }
            }
        }
    } else {
        // First inspect the complete composition. This catches large close-up
        // portraits whose face is cut by every individual tile, and gives SCRFD
        // a coherent view of the full head. The tile pass below preserves detail
        // for smaller faces and group portraits.
        candidates.extend(infer_view(img, 0, 0, img.w)?);

        // Then inspect bounded overlapping crops so small faces do not disappear
        // when the complete high-resolution frame is reduced to 640 px.
        for y in tile_starts(img.h) {
            for x in tile_starts(img.w) {
                let tw = (img.w-x).min(TILE);
                let th = (img.h-y).min(TILE);
                candidates.extend(infer_view(&crop_img(img,x,y,tw,th),x,y,img.w)?);
            }
        }
    }
    candidates.sort_by(|a,b|b.face.score.total_cmp(&a.face.score));
    let mut selected: Vec<Candidate> = Vec::new();
    for c in candidates {
        if selected.iter().all(|s|iou(c.bounds,s.bounds)<0.40) {
            selected.push(c);
            if selected.len() == MAX_FACES { break; }
        }
    }
    Ok(selected.into_iter().map(|c|c.face).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn zoom_crops_cover_center_and_edges() {
        assert_eq!(zoom_starts(600), vec![0, 30, 60]);
        assert_eq!(zoom_starts(100), vec![0, 2, 4]);
        let starts = zoom_starts(671);
        assert_eq!(starts.first(), Some(&0));
        assert_eq!(starts.last(), Some(&(671-604)));
    }

    #[test]
    fn tiles_cover_image_with_overlap_and_even_spacing() {
        assert_eq!(tile_starts(640), vec![0]);
        assert_eq!(tile_starts(1024), vec![0]);
        assert_eq!(tile_starts(1800), vec![0, 388, 776]);
        assert_eq!(tile_starts(2000), vec![0, 488, 976]);
        let starts = tile_starts(6400);
        assert_eq!(starts.first(), Some(&0));
        assert_eq!(starts.last(), Some(&(6400-TILE)));
        assert!(starts.windows(2).all(|p| p[1]-p[0] <= TILE-TILE_OVERLAP));
    }
}

/// Return the initialization error, if SCRFD was attempted and failed.
pub fn runtime_error() -> Option<String> {
    SESSION.get().and_then(|r| r.as_ref().err()).cloned()
}

/// Detect faces with SCRFD; an error or missing model is reported to the caller.
pub fn detect(img:&Img)->Result<Vec<Face>,String>{infer(img)}
