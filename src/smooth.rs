//! Gentle edge-preserving skin smoothing, constrained by the semantic skin mask.
use crate::{filters::{smoothstep, Plane}, img::Img, Ctl, Cancelled};
use rayon::prelude::*;

/// Sensitivity controls how much low-contrast texture is softened.
/// Semantic mask and feature exclusions remain hard safety boundaries.
pub fn smooth_skin(src: &Img, skin: &[f32], exclusion: &[f32], sensitivity: f32, ctl: &Ctl) -> Result<Img, Cancelled> {
    let (w, h) = (src.w, src.h);
    let s = sensitivity.clamp(0.0, 1.0);
    if s <= 0.001 { return Ok(src.clone()); }
    let blend = 0.12 + 0.38 * s;
    let range = 0.025 + 0.055 * s;
    let spatial = [0.1353f32, 0.6065, 1.0, 0.6065, 0.1353];
    let mut out = src.clone();
    out.d.par_chunks_mut(w * 3).enumerate().for_each(|(y, row)| {
        if ctl.cancel.load(std::sync::atomic::Ordering::Relaxed) { return; }
        for x in 0..w {
            let i = y * w + x;
            if skin[i] < 0.12 || exclusion.get(i).copied().unwrap_or(0.0) > 0.18 { continue; }
            let base = i * 3;
            let center = [src.d[base], src.d[base+1], src.d[base+2]];
            let lum = center[0]*0.2126 + center[1]*0.7152 + center[2]*0.0722;
            let mut sum = [0.0f32; 3];
            let mut total = 0.0f32;
            for dy in -2isize..=2 {
                let yy = (y as isize + dy).clamp(0, h as isize - 1) as usize;
                for dx in -2isize..=2 {
                    let xx = (x as isize + dx).clamp(0, w as isize - 1) as usize;
                    let j = yy * w + xx;
                    if skin[j] < 0.12 || exclusion.get(j).copied().unwrap_or(0.0) > 0.18 { continue; }
                    let k = j * 3;
                    let rgb = [src.d[k], src.d[k+1], src.d[k+2]];
                    let ll = rgb[0]*0.2126 + rgb[1]*0.7152 + rgb[2]*0.0722;
                    let diff = (ll - lum).abs();
                    let range_weight = (-(diff*diff)/(2.0*range*range)).exp();
                    let sw = spatial[(dx+2) as usize] * spatial[(dy+2) as usize];
                    let weight = range_weight * sw * skin[j].clamp(0.0,1.0);
                    for c in 0..3 { sum[c] += rgb[c] * weight; }
                    total += weight;
                }
            }
            if total > 1e-5 {
                let local = [sum[0]/total, sum[1]/total, sum[2]/total];
                let detail = ((center[0]-local[0]).abs() + (center[1]-local[1]).abs() + (center[2]-local[2]).abs()) / 3.0;
                let gate = 1.0 - smoothstep(0.035 + 0.04*s, 0.12 + 0.10*s, detail);
                let a = blend * gate * skin[i].clamp(0.0,1.0);
                let p = &mut row[x*3..x*3+3];
                for c in 0..3 { p[c] = center[c]*(1.0-a) + local[c]*a; }
            }
        }
    });
    ctl.check()?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn zero_sensitivity_is_identity_and_outside_mask_is_untouched() {
        let src = Img { w: 5, h: 5, d: (0..75).map(|i| (i%17) as f32/17.0).collect() };
        let empty = vec![0.0;25];
        let out = smooth_skin(&src, &vec![1.0;25], &empty, 0.0, &Ctl::new()).unwrap();
        assert_eq!(src.d, out.d);
        let out = smooth_skin(&src, &empty, &empty, 1.0, &Ctl::new()).unwrap();
        assert_eq!(src.d, out.d);
    }

    #[test]
    fn excluded_features_are_pixel_exact() {
        let src = Img { w: 7, h: 7, d: (0..147).map(|i| ((i * 13 % 97) as f32) / 97.0).collect() };
        let skin = vec![1.0;49];
        let mut exclusion = vec![0.0;49];
        exclusion[24] = 1.0;
        let out = smooth_skin(&src, &skin, &exclusion, 1.0, &Ctl::new()).unwrap();
        assert_eq!(&out.d[72..75], &src.d[72..75]);
    }

    #[test]
    fn smooth_result_is_finite_and_bounded() {
        let src = Img { w: 9, h: 9, d: (0..243).map(|i| ((i * 7 % 101) as f32) / 100.0).collect() };
        let out = smooth_skin(&src, &vec![1.0;81], &vec![0.0;81], 0.65, &Ctl::new()).unwrap();
        assert!(out.d.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
    }
}
