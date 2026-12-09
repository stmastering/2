//! Dense 478-point face landmarks from MediaPipe Face Landmarker.
use crate::{face::Face,img::Img};
use mediapipe::{Confidence,FaceLandmarker,Image,ModelSource,Size};
use std::{num::NonZeroU32, path::Path, sync::{Mutex,OnceLock}};

static TASK:OnceLock<Result<Mutex<FaceLandmarker>,String>>=OnceLock::new();

fn task_path()->Result<std::path::PathBuf,String>{
    let exe=std::env::current_exe().map_err(|e|e.to_string())?;
    let p=exe.parent().ok_or("executable has no parent directory")?.join("models").join("face_landmarker.task");
    if !p.is_file(){return Err(format!("MediaPipe model not found: {}",p.display()));}
    Ok(p)
}

/// Read the task model through Rust's filesystem APIs and pass its bytes to
/// MediaPipe. The native C API's path handling can fail for non-ASCII Windows
/// directories (for example, a Cyrillic folder under Downloads); a memory
/// buffer avoids handing that path to native code at all.
fn load_model_bytes(path: &Path) -> Result<Vec<u8>, String> {
    let bytes = std::fs::read(path)
        .map_err(|e| format!("Cannot read MediaPipe model '{}': {e}", path.display()))?;
    if bytes.is_empty() {
        return Err(format!("MediaPipe model is empty: {}", path.display()));
    }
    Ok(bytes)
}

fn init()->Result<Mutex<FaceLandmarker>,String>{
    let exe=std::env::current_exe().map_err(|e|e.to_string())?;
    let app_dir=exe.parent().ok_or("executable has no parent directory")?;
    let bundled=app_dir.join("libmediapipe.dll");
    let configured=std::env::var_os("MEDIAPIPE_LIB").map(std::path::PathBuf::from);
    let dll=configured.filter(|p|p.is_file()).or_else(||bundled.is_file().then_some(bundled.clone()));
    let dll=match dll {
        Some(path)=>path,
        None=>return Err(format!(
            "MediaPipe runtime DLL not found. Expected next to the application: {}. Extract the complete Windows ZIP (do not copy only the EXE), or set MEDIAPIPE_LIB to the full DLL path.",
            bundled.display()
        )),
    };
    std::env::set_var("MEDIAPIPE_LIB",&dll);
    let path=task_path()?;
    // Use ModelSource::bytes rather than ModelSource::path: the latter sends
    // a filesystem path through the native MediaPipe API, which is not
    // reliable for Unicode paths on Windows.
    let model=load_model_bytes(&path)?;
    let task=FaceLandmarker::builder(ModelSource::bytes(model))
        .min_face_detection_confidence(Confidence::new(0.55).map_err(|e|e.to_string())?)
        .min_face_presence_confidence(Confidence::new(0.55).map_err(|e|e.to_string())?)
        .num_faces(NonZeroU32::new(12).unwrap())
        .build().map_err(|e|e.to_string())?;
    Ok(Mutex::new(task))
}

// MediaPipe Face Mesh's canonical oval, ordered around the face.
const OVAL:[usize;36]=[10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109];

pub fn runtime_error() -> Option<String> {
    TASK.get().and_then(|r| r.as_ref().err()).cloned()
}

pub fn detect(img:&Img)->Result<Vec<Face>,String>{
    // Initialise FaceLandmarker first: Image::from_rgb() itself calls the
    // native MediaPipe loader. MEDIAPIPE_LIB must be set before either API
    // touches the native library, otherwise the crate falls back to its cache.
    let mut task=TASK.get_or_init(init).as_ref().map_err(Clone::clone)?.lock().map_err(|e|e.to_string())?;
    let rgb=img.to_rgb8();
    let image=Image::from_rgb(Size{width:img.w as u32,height:img.h as u32},rgb.as_raw()).map_err(|e|e.to_string())?;
    let result=task.detect(&image).map_err(|e|e.to_string())?;
    let mut faces=Vec::new();
    for mesh in result.landmarks {
        if mesh.len()<468 {continue;}
        let xy=|i:usize|[mesh[i].point.x()*img.w as f32,mesh[i].point.y()*img.h as f32];
        // MediaPipe canonical eye, nose and mouth landmarks, in Face's expected order.
        let lm=[xy(263),xy(33),xy(1),xy(291),xy(61)];
        let mut face=Face::from_landmarks(lm,0.95,img.w);
        for (dst,&idx) in face.contour.iter_mut().zip(OVAL.iter()) {*dst=xy(idx);}
        for (i, dst) in face.mesh.iter_mut().enumerate().take(mesh.len().min(478)) { *dst = xy(i); }
        for (i, dst) in face.mesh_z.iter_mut().enumerate().take(mesh.len().min(478)) { *dst = mesh[i].point.z(); }
        face.mesh_len = mesh.len().min(478) as u16;
        face.contour_len=OVAL.len() as u8;
        faces.push(face);
    }
    Ok(faces)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_bytes_can_be_read_from_a_unicode_windows_style_path() {
        let dir = std::env::temp_dir().join(format!("retouch-модель-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("face_landmarker.task");
        let expected = vec![0x4d, 0x50, 0x54, 0x41, 0x53, 0x4b];
        std::fs::write(&path, &expected).unwrap();
        assert_eq!(load_model_bytes(&path).unwrap(), expected);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn empty_model_file_is_reported() {
        let dir = std::env::temp_dir().join(format!("retouch-empty-model-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("face_landmarker.task");
        std::fs::write(&path, []).unwrap();
        assert!(load_model_bytes(&path).unwrap_err().contains("empty"));
        std::fs::remove_dir_all(dir).unwrap();
    }
}
