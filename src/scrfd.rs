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
static LAST_DIAGNOSTIC: OnceLock<Mutex<String>> = OnceLock::new();

#[derive(Default, Clone, Copy)]
struct DetectionStats {
    views: usize,
    anchors: usize,
    above_threshold: usize,
    invalid_bounds: usize,
    implausible_box: usize,
    implausible_geometry: usize,
    accepted: usize,
    finite_scores: usize,
    max_scores: [f32; 3],
    score_ge_030: usize,
    score_ge_040: usize,
    score_ge_050: usize,
}
impl DetectionStats {
    fn add(&mut self, other: Self) {
        self.views += other.views;
        self.anchors += other.anchors;
        self.above_threshold += other.above_threshold;
        self.invalid_bounds += other.invalid_bounds;
        self.implausible_box += other.implausible_box;
        self.implausible_geometry += other.implausible_geometry;
        self.accepted += other.accepted;
        self.finite_scores += other.finite_scores;
        for i in 0..3 { self.max_scores[i] = self.max_scores[i].max(other.max_scores[i]); }
        self.score_ge_030 += other.score_ge_030;
        self.score_ge_040 += other.score_ge_040;
        self.score_ge_050 += other.score_ge_050;
    }
    fn report(self, selected: usize) -> String {
        format!("SCRFD: views={}, anchors={}, finite scores={}, max score [8/16/32]={:.4}/{:.4}/{:.4}, counts ≥0.30/0.40/0.50={}/{}/{}, score≥{:.2}: {}, bad bounds={}, box/landmarks rejected={}, geometry rejected={}, accepted={}, after NMS={}",
            self.views, self.anchors, self.finite_scores,
            self.max_scores[0], self.max_scores[1], self.max_scores[2],
            self.score_ge_030, self.score_ge_040, self.score_ge_050,
            SCORE_THRESHOLD, self.above_threshold, self.invalid_bounds,
            self.implausible_box, self.implausible_geometry, self.accepted, selected)
    }
}
fn save_diagnostic(value: String) {
    if let Ok(mut slot) = LAST_DIAGNOSTIC.get_or_init(|| Mutex::new(String::new())).lock() {
        *slot = value;
    }
}
pub fn diagnostic() -> Option<String> {
    LAST_DIAGNOSTIC.get()?.lock().ok().map(|s| s.clone()).filter(|s| !s.is_empty())
}

fn model_path() -> Result<std::path::PathBuf, String> {
    #[cfg(windows)]
    let path = crate::embedded_assets::ensure_runtime_dir()?.join("scrfd_2.5g.onnx");
    #[cfg(not(windows))]
    let path = {
        let exe = std::env::current_exe().map_err(|e| e.to_string())?;
        exe.parent().ok_or("executable has no parent directory")?.join("models").join("scrfd_2.5g.onnx")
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

/// Reject detector proposals whose box and five landmarks disagree.
/// The margin is deliberately generous for profiles and partial crops.
fn plausible_face_box(bounds: [f32; 4], lm: &[[f32; 2]; 5]) -> bool {
    if bounds.iter().any(|v| !v.is_finite()) || bounds[2] <= bounds[0] || bounds[3] <= bounds[1]
        || lm.iter().flatten().any(|v| !v.is_finite()) {
        return false;
    }
    let (bw, bh) = (bounds[2] - bounds[0], bounds[3] - bounds[1]);
    let g = Geometry::of_points(lm);
    // Face boxes should contain the keypoints, allowing a modest detector-box
    // mismatch. Reject boxes implausibly small/large relative to facial scale.
    let mx = (bw * 0.15).max(g.eye_dist * 0.15);
    let my = (bh * 0.15).max(g.eye_dist * 0.15);
    let points_inside = lm.iter().all(|p|
        p[0] >= bounds[0] - mx && p[0] <= bounds[2] + mx
            && p[1] >= bounds[1] - my && p[1] <= bounds[3] + my);
    points_inside
        && bw >= g.eye_dist * 1.05 && bw <= g.eye_dist * 8.0
        && bh >= g.eye_to_mouth * 1.2 && bh <= g.eye_to_mouth * 8.0
}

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

fn infer_view(img: &Img, offset_x: usize, offset_y: usize, full_width: usize) -> Result<(Vec<Candidate>, DetectionStats), String> {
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
    let mut stats = DetectionStats { views: 1, anchors: 0, ..Default::default() };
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
        stats.anchors += anchors;
        for a in 0..anchors {
            let raw_score = scores[a];
            if raw_score.is_finite() {
                stats.finite_scores += 1;
                stats.max_scores[level] = stats.max_scores[level].max(raw_score);
                if raw_score >= 0.30 { stats.score_ge_030 += 1; }
                if raw_score >= 0.40 { stats.score_ge_040 += 1; }
                if raw_score >= 0.50 { stats.score_ge_050 += 1; }
            }
            let score=raw_score.clamp(0.0,1.0);
            if !score.is_finite() || score<SCORE_THRESHOLD { continue; }
            stats.above_threshold += 1;
            let cell=a/2;
            let (gx,gy)=((cell%(SIDE/stride)) as f32,(cell/(SIDE/stride)) as f32);
            let (cx,cy)=(gx*stride as f32,gy*stride as f32);
            let b=&boxes[a*4..a*4+4];
            let bounds=[(cx-b[0]*stride as f32)*sx+offset_x as f32,(cy-b[1]*stride as f32)*sy+offset_y as f32,
                (cx+b[2]*stride as f32)*sx+offset_x as f32,(cy+b[3]*stride as f32)*sy+offset_y as f32];
            if bounds.iter().any(|v|!v.is_finite()) || bounds[2]-bounds[0]<8.0 || bounds[3]-bounds[1]<8.0 { stats.invalid_bounds += 1; continue; }
            let mut lm=[[0.0f32;2];5];
            for k in 0..5 {
                lm[k]=[(cx+points[a*10+k*2]*stride as f32)*sx+offset_x as f32,(cy+points[a*10+k*2+1]*stride as f32)*sy+offset_y as f32];
            }
            if !plausible_face_box(bounds, &lm) { stats.implausible_box += 1; continue; }
            let g=Geometry::of_points(&lm);
            if g.eye_dist<7.0 || g.eye_to_mouth<7.0 || g.eye_dist>2.5*g.eye_to_mouth || g.eye_to_mouth>2.8*g.eye_dist { stats.implausible_geometry += 1; continue; }
            candidates.push(Candidate{bounds,face:Face::from_detection(bounds,lm,score,full_width)});
            stats.accepted += 1;
        }
    }
    Ok((candidates, stats))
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
fn infer(img: &Img) -> Result<Vec<Face>, String> {
    save_diagnostic(String::new());
    let mut candidates = Vec::new();
    let mut stats = DetectionStats::default();
    if img.w <= TILE && img.h <= TILE {
        let (found, view_stats) = infer_view(img, 0, 0, img.w)?;
        candidates.extend(found);
        stats.add(view_stats);
    } else {
        // First inspect the complete composition. This catches large close-up
        // portraits whose face is cut by every individual tile, and gives SCRFD
        // a coherent view of the full head. The tile pass below preserves detail
        // for smaller faces and group portraits.
        let (found, view_stats) = infer_view(img, 0, 0, img.w)?;
        candidates.extend(found);
        stats.add(view_stats);

        // Then inspect bounded overlapping crops so small faces do not disappear
        // when the complete high-resolution frame is reduced to 640 px.
        for y in tile_starts(img.h) {
            for x in tile_starts(img.w) {
                let tw = (img.w-x).min(TILE);
                let th = (img.h-y).min(TILE);
                let (found, view_stats) = infer_view(&crop_img(img,x,y,tw,th),x,y,img.w)?;
                candidates.extend(found);
                stats.add(view_stats);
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
    save_diagnostic(stats.report(selected.len()));
    Ok(selected.into_iter().map(|c|c.face).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn face_box_must_agree_with_landmarks() {
        let lm = [[40.0, 40.0], [80.0, 40.0], [60.0, 60.0], [72.0, 82.0], [48.0, 82.0]];
        assert!(plausible_face_box([20.0, 15.0, 100.0, 110.0], &lm));
        assert!(!plausible_face_box([150.0, 150.0, 230.0, 245.0], &lm));
        assert!(!plausible_face_box([58.0, 58.0, 64.0, 64.0], &lm));
    }

    #[test]
    fn face_box_rejects_non_finite_landmarks() {
        let mut lm = [[40.0, 40.0], [80.0, 40.0], [60.0, 60.0], [72.0, 82.0], [48.0, 82.0]];
        lm[2][0] = f32::NAN;
        assert!(!plausible_face_box([20.0, 15.0, 100.0, 110.0], &lm));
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
