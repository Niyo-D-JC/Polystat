//! Dependency-free Rust implementation of the C ABI. Buffer lengths and indices are
//! checked by the Python boundary. Inputs are immutable and may alias one another.
//! Each mutable output and scratch slice is uniquely owned for the duration of a call.
use std::slice::{from_raw_parts as read, from_raw_parts_mut as write};

#[no_mangle]
pub extern "C" fn ps_abi() -> i32 { 1 }

#[no_mangle]
pub unsafe extern "C" fn ps_rank(n: usize, groups: usize, levels: usize, signed: usize,
    codes: *const i64, flags: *const i64, weights: *const f64, ends: *const i64,
    tree: *mut f64, mass: *mut f64, out: *mut f64) {
    let (codes, flags, w) = (read(codes,n), read(flags,n), read(weights,n));
    let (tree, mass) = (write(tree,levels+1), write(mass,levels));
    let (mut total, mut num, mut den, mut left) = (0.,0.,0.,0usize);
    for &end in read(ends,groups) {
        let end = end as usize;
        for phase in 0..2 {
            if phase == 1 {
                for i in left..end {
                    if flags[i] == 0 { continue; }
                    let mut k = codes[i] as usize;
                    let mut less = 0.;
                    while k != 0 { less += tree[k]; k &= k-1; }
                    let wins = less+0.5*mass[codes[i] as usize];
                    num += w[i] * (if signed != 0 { 2.*wins-total } else { wins });
                    den += w[i]*total;
                }
            }
            for i in left..end {
                if flags[i] != phase { continue; }
                let mut k = codes[i] as usize + 1;
                mass[k-1] += w[i];
                total += w[i];
                while k <= levels { tree[k] += w[i]; k += k & k.wrapping_neg(); }
            }
        }
        left=end;
    }
    *out = if den > 0. { num/den } else { f64::NAN };
}

#[no_mangle]
pub unsafe extern "C" fn ps_matmul(n: usize, k: usize, m: usize, a: *const f64,
    b: *const f64, out: *mut f64) {
    let (a,b,out) = (read(a,n*k),read(b,k*m),write(out,n*m));
    out.fill(0.);
    for i in 0..n {
        for p in 0..k {
            let value = a[i*k+p];
            for j in 0..m { out[i*m+j] += value*b[p*m+j]; }
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn ps_gather(n: usize, width: usize, ix: *const i64,
    values: *const f64, out: *mut f64) {
    let ix = read(ix,n*width);
    for (i, dst) in write(out,n).iter_mut().enumerate() {
        let mut sum = 0.;
        for j in 0..width { sum += *values.add(ix[i*width+j] as usize); }
        *dst = sum;
    }
}

#[no_mangle]
pub unsafe extern "C" fn ps_contrast(n: usize, width: usize, count: usize,
    rows: *const f64, ends: *const i64, sd: *const f64, out: *mut f64) {
    let (rows,ends,sd) = (read(rows,n*width),read(ends,count),read(sd,count));
    for (i, dst) in write(out,n).iter_mut().enumerate() {
        let (mut k,mut sum,mut best) = (0usize,0.0_f64,0.0_f64);
        for j in 0..count {
            while k < ends[j] as usize { sum += rows[i*width+k]; k += 1; }
            best = best.max(sum.abs()/sd[j]);
        }
        *dst=best;
    }
}

#[no_mangle]
pub unsafe extern "C" fn ps_paths(n: usize, width: usize, noise: *const f64, scale: *const f64,
    drift: *const f64, spot: f64, state: *mut f64, out: *mut f64) {
    let (noise,scale,drift) = (read(noise,n*width),read(scale,n),read(drift,n));
    let (state,out) = (write(state,width),write(out,(n+1)*width));
    out[..width].fill(spot);
    for i in 0..n {
        for j in 0..width {
            state[j] += noise[i*width+j]*scale[i]+drift[i];
            out[(i+1)*width+j] = spot*state[j].exp();
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn ps_step(n: usize, carry: *const f64, vol: *const f64,
    dw: *const f64, jumps: *const f64, dt: f64, out: *mut f64) {
    let (carry,vol,dw,jumps) = (read(carry,n),read(vol,n),read(dw,n),read(jumps,n));
    for (i, dst) in write(out,n).iter_mut().enumerate() {
        *dst = carry[i]-0.5*vol[i]*vol[i]*dt+vol[i]*dw[i]+jumps[i];
    }
}

#[no_mangle]
pub unsafe extern "C" fn ps_ewma(n: usize, values: *const f64, decay: f64, out: *mut f64) {
    let (values,out) = (read(values,n),write(out,n));
    if n > 0 { out[0] = values[0]; }
    for i in 1..n { out[i] = decay*out[i-1]+(1.-decay)*values[i]; }
}
