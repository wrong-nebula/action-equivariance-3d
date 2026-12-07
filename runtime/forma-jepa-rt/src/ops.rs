//! Pure-Rust numerical kernels for Vision Transformer inference.

use std::f64::consts::FRAC_1_SQRT_2;

/// Compute row-major `C = A * B^T` where `A` is `(m, k)`, `B` is `(n, k)`, and `C` is `(m, n)`.
///
/// Matches PyTorch `F.linear(A, B)` without transposing weight matrix `B`.
///
/// # Panics
///
/// Panics if slice lengths do not match the declared matrix dimensions.
pub fn gemm_nt(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    assert_eq!(
        a.len(),
        m * k,
        "gemm_nt: lhs len {} != m({m}) * k({k})",
        a.len()
    );
    assert_eq!(
        b.len(),
        n * k,
        "gemm_nt: rhs len {} != n({n}) * k({k})",
        b.len()
    );
    assert_eq!(
        c.len(),
        m * n,
        "gemm_nt: out len {} != m({m}) * n({n})",
        c.len()
    );
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    let rsa = isize::try_from(k).expect("k fits in isize");
    let csb = isize::try_from(k).expect("k fits in isize");
    let rsc = isize::try_from(n).expect("n fits in isize");
    // SAFETY: Dimensions and strides match the verified slice lengths of `a` (m x k, row-major),
    // `b^T` (k x n, column-major view of row-major n x k `b`), and `c` (m x n, row-major).
    // `a`, `b`, and `c` are non-overlapping Rust slices.
    unsafe {
        matrixmultiply::sgemm(
            m,
            k,
            n,
            1.0,
            a.as_ptr(),
            rsa,
            1,
            b.as_ptr(),
            1,
            csb,
            0.0,
            c.as_mut_ptr(),
            rsc,
            1,
        );
    }
}

/// Compute row-major `C = alpha * A * B^T` with strided inputs `A` and `B` for attention heads.
///
/// # Panics
///
/// Panics if any addressed element would fall outside the backing slices.
#[allow(clippy::too_many_arguments)]
pub fn gemm_nt_strided(
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    stride_a: usize,
    b: &[f32],
    stride_b: usize,
    c: &mut [f32],
) {
    assert!(
        m == 0 || (m - 1) * stride_a + k <= a.len(),
        "gemm_nt_strided: lhs out of bounds (m={m}, k={k}, stride_a={stride_a}, len={})",
        a.len()
    );
    assert!(
        n == 0 || (n - 1) * stride_b + k <= b.len(),
        "gemm_nt_strided: rhs out of bounds (n={n}, k={k}, stride_b={stride_b}, len={})",
        b.len()
    );
    assert_eq!(
        c.len(),
        m * n,
        "gemm_nt_strided: out len {} != m({m}) * n({n})",
        c.len()
    );
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    let rsa = isize::try_from(stride_a).expect("stride_a fits in isize");
    let csb = isize::try_from(stride_b).expect("stride_b fits in isize");
    let rsc = isize::try_from(n).expect("n fits in isize");
    // SAFETY: Bounds checks above guarantee all reads from `a` and `b` and writes to `c`
    // remain strictly within their slice allocations.
    unsafe {
        matrixmultiply::sgemm(
            m,
            k,
            n,
            alpha,
            a.as_ptr(),
            rsa,
            1,
            b.as_ptr(),
            1,
            csb,
            0.0,
            c.as_mut_ptr(),
            rsc,
            1,
        );
    }
}

/// Compute strided-output `C = A * B` where `A` is contiguous `(m, k)`, `B` is strided `(k, n)`
/// with row stride `stride_b`, and `C` is strided `(m, n)` with row stride `stride_c`.
///
/// # Panics
///
/// Panics if any addressed element would fall outside the backing slices.
#[allow(clippy::too_many_arguments)]
pub fn gemm_nn_strided(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    b: &[f32],
    stride_b: usize,
    c: &mut [f32],
    stride_c: usize,
) {
    assert_eq!(
        a.len(),
        m * k,
        "gemm_nn_strided: lhs len {} != m({m}) * k({k})",
        a.len()
    );
    assert!(
        k == 0 || (k - 1) * stride_b + n <= b.len(),
        "gemm_nn_strided: rhs out of bounds (k={k}, n={n}, stride_b={stride_b}, len={})",
        b.len()
    );
    assert!(
        m == 0 || (m - 1) * stride_c + n <= c.len(),
        "gemm_nn_strided: out out of bounds (m={m}, n={n}, stride_c={stride_c}, len={})",
        c.len()
    );
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    let rsa = isize::try_from(k).expect("k fits in isize");
    let rsb = isize::try_from(stride_b).expect("stride_b fits in isize");
    let rsc = isize::try_from(stride_c).expect("stride_c fits in isize");
    // SAFETY: Bounds checks above guarantee all reads from `a` and `b` and writes to `c`
    // remain strictly within their slice allocations.
    unsafe {
        matrixmultiply::sgemm(
            m,
            k,
            n,
            1.0,
            a.as_ptr(),
            rsa,
            1,
            b.as_ptr(),
            rsb,
            1,
            0.0,
            c.as_mut_ptr(),
            rsc,
            1,
        );
    }
}

/// Add a 1D bias vector to every row of a row-major `(rows, cols)` matrix in-place.
pub fn add_bias_rows(mat: &mut [f32], bias: &[f32], cols: usize) {
    debug_assert_eq!(bias.len(), cols);
    for row in mat.chunks_exact_mut(cols) {
        for (v, &b) in row.iter_mut().zip(bias.iter()) {
            *v += b;
        }
    }
}

/// Apply PyTorch-exact `nn.LayerNorm` (`var` over `D`, unbiased=False) row-wise into `out`.
pub fn layer_norm(
    input: &[f32],
    out: &mut [f32],
    weight: &[f32],
    bias: &[f32],
    dim: usize,
    eps: f32,
) {
    debug_assert_eq!(input.len(), out.len());
    debug_assert_eq!(weight.len(), dim);
    debug_assert_eq!(bias.len(), dim);
    let inv_dim = 1.0_f64 / (dim as f64);
    let eps64 = f64::from(eps);

    for (src, dst) in input.chunks_exact(dim).zip(out.chunks_exact_mut(dim)) {
        let mut sum = 0.0_f64;
        for &v in src {
            sum += f64::from(v);
        }
        let mean = sum * inv_dim;

        let mut var_sum = 0.0_f64;
        for &v in src {
            let d = f64::from(v) - mean;
            var_sum += d * d;
        }
        let inv_std = 1.0_f64 / (var_sum * inv_dim + eps64).sqrt();

        for i in 0..dim {
            let norm = (f64::from(src[i]) - mean) * inv_std;
            dst[i] = (norm * f64::from(weight[i]) + f64::from(bias[i])) as f32;
        }
    }
}

/// Exact Gaussian Error Linear Unit matching PyTorch `nn.GELU(approximate='none')`.
///
/// Uses Abramowitz & Stegun 7.1.26 in `f64` (max `|err(erf)| < 1.5e-7`, matching `f32` precision).
#[inline]
#[must_use]
pub fn gelu_exact(x: f32) -> f32 {
    let xf = f64::from(x);
    let z = xf * FRAC_1_SQRT_2;
    let sign = if z < 0.0 { -1.0 } else { 1.0 };
    let a = z.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * a);
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    let erf = sign * (1.0 - poly * (-a * a).exp());
    (0.5 * xf * (1.0 + erf)) as f32
}

/// Apply exact GELU element-wise in-place.
pub fn gelu_inplace(buf: &mut [f32]) {
    for v in buf.iter_mut() {
        *v = gelu_exact(*v);
    }
}

/// Apply numerically stable softmax to each row of a `(rows, cols)` matrix in-place.
pub fn softmax_rows_inplace(buf: &mut [f32], cols: usize) {
    for row in buf.chunks_exact_mut(cols) {
        let mut max_v = f32::NEG_INFINITY;
        for &v in row.iter() {
            if v > max_v {
                max_v = v;
            }
        }
        let mut sum = 0.0_f32;
        for v in row.iter_mut() {
            let e = (*v - max_v).exp();
            *v = e;
            sum += e;
        }
        let inv_sum = 1.0 / sum;
        for v in row.iter_mut() {
            *v *= inv_sum;
        }
    }
}

/// Extract ImageNet-normalized patches from an `(H, W, 3)` `u8` image directly into a
/// `(num_patches, 3 * patch_size * patch_size)` row-major matrix in `(c, dy, dx)` patch layout.
///
/// This matches PyTorch `norm_u8_chw` followed by `nn.Conv2d(3, D, kernel_size=P, stride=P)`.
pub fn extract_normalized_patches(
    rgb_hwc_u8: &[u8],
    img_size: usize,
    patch_size: usize,
    mean: [f32; 3],
    std: [f32; 3],
    out: &mut [f32],
) {
    let grid = img_size / patch_size;
    let pp = patch_size * patch_size;
    let patch_dim = 3 * pp;
    debug_assert_eq!(rgb_hwc_u8.len(), img_size * img_size * 3);
    debug_assert_eq!(out.len(), grid * grid * patch_dim);

    let mut lut = [[0.0_f32; 256]; 3];
    for c in 0..3 {
        let m = mean[c];
        let s = std[c];
        for (v, slot) in lut[c].iter_mut().enumerate() {
            *slot = ((v as f32) / 255.0 - m) / s;
        }
    }

    for py in 0..grid {
        let y0 = py * patch_size;
        for px in 0..grid {
            let x0 = px * patch_size;
            let p_idx = py * grid + px;
            let dst = &mut out[p_idx * patch_dim..(p_idx + 1) * patch_dim];
            for dy in 0..patch_size {
                let row_base = (y0 + dy) * img_size + x0;
                for dx in 0..patch_size {
                    let pix_base = (row_base + dx) * 3;
                    let spatial = dy * patch_size + dx;
                    dst[spatial] = lut[0][usize::from(rgb_hwc_u8[pix_base])];
                    dst[pp + spatial] = lut[1][usize::from(rgb_hwc_u8[pix_base + 1])];
                    dst[2 * pp + spatial] = lut[2][usize::from(rgb_hwc_u8[pix_base + 2])];
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gemm_nt_matches_naive() {
        let a = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]; // 2x4
        let b = [
            1.0_f32, -1.0, 2.0, 0.5, // row 0
            0.25, 3.0, -2.0, 1.0, // row 1
            2.0, 0.0, 1.0, -1.0, // row 2
            -0.5, 1.5, 0.5, 2.0, // row 3
            1.0, 1.0, 1.0, 1.0, // row 4
        ]; // 5x4
        let mut c = [0.0_f32; 10];
        gemm_nt(2, 5, 4, &a, &b, &mut c);
        for i in 0..2 {
            for j in 0..5 {
                let want: f32 = (0..4).map(|p| a[i * 4 + p] * b[j * 4 + p]).sum();
                assert!(
                    (c[i * 5 + j] - want).abs() < 1e-5,
                    "c[{i},{j}]={} want={want}",
                    c[i * 5 + j]
                );
            }
        }
    }

    #[test]
    fn gelu_exact_matches_known_points() {
        assert!((gelu_exact(0.0) - 0.0).abs() < 1e-7);
        assert!((gelu_exact(1.0) - 0.841_344_7).abs() < 1e-6);
        assert!((gelu_exact(-1.0) - (-0.158_655_26)).abs() < 1e-6);
        assert!((gelu_exact(3.0) - 2.995_950_2).abs() < 1e-5);
    }

    #[test]
    fn layer_norm_zero_mean_unit_var() {
        let x = [1.0_f32, 2.0, 3.0, 4.0];
        let w = [1.0_f32; 4];
        let b = [0.0_f32; 4];
        let mut out = [0.0_f32; 4];
        layer_norm(&x, &mut out, &w, &b, 4, 1e-5);
        let mean: f32 = out.iter().sum::<f32>() / 4.0;
        assert!(mean.abs() < 1e-6, "mean={mean}");
        assert!((out[0] - (-1.341_635_5)).abs() < 1e-5, "out={out:?}");
    }

    #[test]
    fn softmax_sums_to_one() {
        let mut v = [1.0_f32, 2.0, 3.0, -5.0, 0.0, 5.0];
        softmax_rows_inplace(&mut v, 3);
        let s0: f32 = v[0..3].iter().sum();
        let s1: f32 = v[3..6].iter().sum();
        assert!((s0 - 1.0).abs() < 1e-6, "s0={s0}");
        assert!((s1 - 1.0).abs() < 1e-6, "s1={s1}");
    }
}
