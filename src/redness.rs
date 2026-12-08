//! Conservative local redness reduction in CIE Lab.
//! It removes only positive a* deviations from the surrounding facial skin,
//! while leaving luminance, b* and high-frequency texture intact.
use crate::{filters::{blur, smoothstep}, img::Img, skin, Ctl, Cancelled};
use rayon::prelude::*;

fn inv_lab_f(t: f32) -> f32 {
    let t3 = t * t * t;
    if t3 > 0.008856 { t3 } else { (t - 16.0 / 116.0) / 7.787 }
}

fn lab_to_rgb(l: f32, a: f32, b: f32) -> [f32; 3] {
    let fy = (l + 16.0) / 116.0;
    let fx = fy + a / 500.0;
    let fz = fy - b / 200.0;
    let x = 0.95047 * inv_lab_f(fx);
    let y = inv_lab_f(fy);
    let z = 1.08883 * inv_lab_f(fz);
    let lin = [
        3.2404542*x - 1.5371385*y - 0.4985314*z,
        -0.9692660*x + 1.8760108*y + 0.0415560*z,
        0.0556434*x - 0.2040259*y + 1.0572252*z,
    ];
    lin.map(|v| {
        let v = v.max(0.0);
        if v <= 0.0031308 { 12.92 * v } else { 1.055 * v.powf(1.0/2.4) - 0.055 }
    })
}

pub fn reduce(img: &Img, skin_mask: &[f32], exclusion: &[f32], scale: f32,
              strength: f32, ctl: &Ctl) -> Result<(Img, Vec<f32>), Cancelled> {
    let (w,h) = (img.w,img.h);
    let n = w*h;
    if strength <= 0.001 || skin_mask.len()!=n || exclusion.len()!=n {
        return Ok((img.clone(), vec![0.0; n]));
    }
    ctl.check()?;
    let (l,a,b) = skin::to_lab(img);
    // Radius follows face size: enough to estimate local cheek tone without
    // flattening pores or turning broad natural blush into a flat patch.
    let sigma = (0.045 * scale).clamp(4.0, 34.0);
    let local_a = blur(&a,w,h,sigma);
    let mut out = img.clone();
    let mut mask = vec![0.0f32; n];
    out.d.par_chunks_mut(3).zip(mask.par_iter_mut()).enumerate().for_each(|(i,(p,mask_alpha))| {
        let eligible = skin_mask[i].clamp(0.0,1.0) * (1.0-exclusion[i].clamp(0.0,1.0));
        if eligible < 0.05 { return; }
        // a* is the red-green axis. Correct only redness above local skin tone;
        // do not neutralize the person's overall complexion.
        let excess = a[i] - local_a[i] - 1.35;
        if excess <= 0.0 { return; }
        let gate = smoothstep(0.25, 2.5, excess);
        let correction = (excess.min(5.0) * 0.78 * strength * gate * eligible)
            .clamp(0.0, 3.0 * strength);
        if correction < 0.015 { return; }
        *mask_alpha = (gate * eligible * strength.clamp(0.0, 1.0)).clamp(0.0, 1.0);
        let rgb = lab_to_rgb(l[i], a[i]-correction, b[i]);
        p[0] = rgb[0].clamp(0.0,1.0);
        p[1] = rgb[1].clamp(0.0,1.0);
        p[2] = rgb[2].clamp(0.0,1.0);
    });
    ctl.check()?;
    ctl.set(1.0);
    Ok((out, mask))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lab_round_trip_is_close() {
        for rgb in [[0.35,0.22,0.18],[0.72,0.51,0.42],[0.9,0.8,0.7]] {
            let (l,a,b)=skin::srgb_to_lab(rgb[0],rgb[1],rgb[2]);
            let back=lab_to_rgb(l,a,b);
            for c in 0..3 { assert!((back[c]-rgb[c]).abs()<0.002); }
        }
    }
    #[test]
    fn no_mask_means_no_change() {
        let img=Img{w:2,h:2,d:vec![0.5;12]};
        let (out, mask)=reduce(&img,&[0.0;4],&[0.0;4],100.0,0.8,&Ctl::new()).unwrap();
        assert_eq!(img.d,out.d);
        assert!(mask.iter().all(|&v| v == 0.0));
    }
}
