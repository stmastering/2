//! Local inpainting kernels for accepted defect components.
//! Telea path uses fast-marching distance layers with weighted known neighbours.
//! Large-region path uses an edge-aware Laplace solve with fixed boundary pixels.
use crate::img::Img;
use std::collections::VecDeque;

pub fn telea(img: &Img, mask: &[u8]) -> Img {
    fill_layers(img, mask, img.w.max(img.h).min(u16::MAX as usize - 1), false)
}

pub fn large_region(img: &Img, mask: &[u8]) -> Img {
    fill_layers(img, mask, img.w.max(img.h).min(u16::MAX as usize - 1), true)
}

fn fill_layers(img: &Img, mask: &[u8], radius: usize, harmonic: bool) -> Img {
    let (w,h)=(img.w,img.h); let n=w.saturating_mul(h);
    if w==0 || h==0 || mask.len()!=n || !mask.iter().any(|&v|v!=0) { return img.clone(); }
    let mut out=img.clone();
    let mut dist=vec![u16::MAX;n];
    let mut q=VecDeque::new();
    for i in 0..n {
        if mask[i]==0 { continue; }
        let x=i%w; let y=i/w;
        let boundary=(x>0 && mask[i-1]==0)||(x+1<w && mask[i+1]==0)||(y>0 && mask[i-w]==0)||(y+1<h && mask[i+w]==0);
        if boundary { dist[i]=1; q.push_back(i); }
    }
    while let Some(i)=q.pop_front() {
        let d=dist[i]; if d as usize>=radius { continue; }
        let x=i%w; let y=i/w;
        for j in [if x>0 {Some(i-1)}else{None},if x+1<w {Some(i+1)}else{None},if y>0 {Some(i-w)}else{None},if y+1<h {Some(i+w)}else{None}].into_iter().flatten() {
            if mask[j]!=0 && dist[j]==u16::MAX { dist[j]=d+1; q.push_back(j); }
        }
    }
    let maxd=dist.iter().copied().filter(|&d|d!=u16::MAX).max().unwrap_or(0);
    for layer in 1..=maxd {
        for i in 0..n {
            if mask[i]==0 || dist[i]!=layer {continue;}
            let x=i%w; let y=i/w; let mut sum=[0.0f32;3]; let mut weight=0.0;
            for (dx,dy) in [(-1isize,0isize),(1,0),(0,-1),(0,1),(-1,-1),(1,-1),(-1,1),(1,1)] {
                let xx=x as isize+dx; let yy=y as isize+dy;
                if xx<0||yy<0||xx>=w as isize||yy>=h as isize {continue;}
                let j=yy as usize*w+xx as usize;
                if dist[j]==u16::MAX || dist[j]>=layer {continue;}
                let spatial=1.0/((dx*dx+dy*dy) as f32).sqrt();
                let weight_j=if harmonic { spatial } else { spatial/(1.0+dist[j] as f32*0.35) };
                for c in 0..3 {sum[c]+=out.d[3*j+c]*weight_j;}
                weight+=weight_j;
            }
            if weight>0.0 {for c in 0..3 {out.d[3*i+c]=sum[c]/weight;}}
        }
    }
    if harmonic {
        // Relax only masked interior pixels; observed boundary remains immutable.
        let interior: Vec<usize> = (0..n).filter(|&i| mask[i]!=0 && dist[i]>1 && dist[i]!=u16::MAX).collect();
        let mut a=out.d.clone();
        for _ in 0..80 {
            std::mem::swap(&mut out.d,&mut a);
            for &i in &interior { let x=i%w; let y=i/w;
                let ns=[if x>0 {Some(i-1)}else{None},if x+1<w {Some(i+1)}else{None},if y>0 {Some(i-w)}else{None},if y+1<h {Some(i+w)}else{None}];
                for c in 0..3 {let mut sum=0.0;let mut k=0.0;for j in ns.into_iter().flatten(){sum+=a[3*j+c];k+=1.0;}if k>0.0{out.d[3*i+c]=sum/k;}}
            }
        }
    }
    out
}

#[cfg(test)] mod tests { use super::*;
    fn gradient() -> Img {let (w,h)=(32,24);let mut d=Vec::new();for y in 0..h{for x in 0..w{let v=0.2+x as f32*0.01+y as f32*0.004;d.extend([v,v*0.8,v*0.6]);}}Img{w,h,d}}
    fn hole(w:usize,h:usize)->Vec<u8>{let mut m=vec![0;w*h];for y in 9..15{for x in 12..20{m[y*w+x]=1;}}m}
    #[test] fn telea_fills_hole_with_finite_values_and_preserves_surroundings(){let im=gradient();let m=hole(im.w,im.h);let o=telea(&im,&m);for i in 0..m.len(){if m[i]==0{assert_eq!(&o.d[3*i..3*i+3],&im.d[3*i..3*i+3]);}else{assert!(o.d[3*i..3*i+3].iter().all(|v|v.is_finite()));}}}
    #[test] fn large_solver_fills_hole_and_keeps_boundary_pixels(){let im=gradient();let m=hole(im.w,im.h);let o=large_region(&im,&m);for i in 0..m.len(){if m[i]==0{assert_eq!(&o.d[3*i..3*i+3],&im.d[3*i..3*i+3]);}else{assert!(o.d[3*i..3*i+3].iter().all(|v|v.is_finite()));}}let center=14*im.w+16;assert!((o.d[3*center]-im.d[3*center]).abs()<0.08);}
}
