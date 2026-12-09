//! Pure-Rust numerical kernels for Vision Transformer inference (FP32, FP16, and NEON INT8 SIMD).

use std::f64::consts::FRAC_1_SQRT_2;

use rayon::prelude::*;

/// Quantized or full-precision linear weight matrix of logical shape `(out_features, in_features)`.
#[derive(Debug)]
pub enum WeightMatrix {
    /// Standard row-major `f32` weights `(n, k)`.
    F32(Box<[f32]>),
    /// Per-row symmetric `INT8` weights `(n, k)` with per-row dequantization scale `(n,)`.
    I8 { data: Box<[i8]>, scales: Box<[f32]> },
}

impl WeightMatrix {
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::F32(w) => w.len(),
            Self::I8 { data, .. } => data.len(),
        }
    }

    #[must_use]
    pub fn is_quantized(&self) -> bool {
        matches!(self, Self::I8 { .. })
    }
}

/// Quantize a row-major `(rows, cols)` `f32` weight matrix to symmetric per-row `INT8`.
#[must_use]
pub fn quantize_f32_rowwise_i8(weights: &[f32], rows: usize, cols: usize) -> (Vec<i8>, Vec<f32>) {
    assert_eq!(weights.len(), rows * cols);
    let mut qdata = Vec::with_capacity(weights.len());
    let mut scales = Vec::with_capacity(rows);
    for row in weights.chunks_exact(cols) {
        let mut amax = 0.0_f32;
        for &v in row {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let scale = if amax > 1e-12 { amax / 127.0 } else { 1.0 };
        let inv = 1.0 / scale;
        scales.push(scale);
        for &v in row {
            qdata.push((v * inv).round().clamp(-127.0, 127.0) as i8);
        }
    }
    (qdata, scales)
}

/// IEEE 754 binary32 -> binary16 conversion with zero external dependencies (round-to-nearest-even).
#[inline]
#[must_use]
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 255 {
        return if mant != 0 {
            sign | 0x7e00 | ((mant >> 13) as u16).max(1)
        } else {
            sign | 0x7c00
        };
    }
    let exp16 = exp - 127 + 15;
    if exp16 >= 31 {
        return sign | 0x7c00;
    }
    if exp16 <= 0 {
        if exp16 < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - exp16);
        let round = (m + 0x1000) >> 13;
        return sign | (round as u16);
    }
    let m_rounded = mant + 0x0000_0fff + ((mant >> 13) & 1);
    if (m_rounded & 0x0080_0000) != 0 {
        let e_inc = exp16 + 1;
        if e_inc >= 31 {
            return sign | 0x7c00;
        }
        return sign | ((e_inc as u16) << 10);
    }
    sign | ((exp16 as u16) << 10) | ((m_rounded >> 13) as u16)
}

#[cfg(target_os = "macos")]
#[link(name = "Accelerate", kind = "framework")]
extern "C" {
    fn cblas_sgemm(
        order: i32,
        trans_a: i32,
        trans_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
}

#[cfg(target_os = "macos")]
const CBLAS_ROW_MAJOR: i32 = 101;
#[cfg(target_os = "macos")]
const CBLAS_NO_TRANS: i32 = 111;
#[cfg(target_os = "macos")]
const CBLAS_TRANS: i32 = 112;

/// Compute `C = A * W^T` supporting both `F32` (Apple AMX `cblas_sgemm` on macOS, `matrixmultiply` elsewhere)
/// and `I8` (`W8A32` NEON FMA: 8-bit weights with full FP32 activations for zero activation quantization loss).
pub fn gemm_nt_weight(m: usize, n: usize, k: usize, a: &[f32], w: &WeightMatrix, c: &mut [f32]) {
    match w {
        WeightMatrix::F32(b) => {
            #[cfg(target_os = "macos")]
            {
                gemm_nt(m, n, k, a, b, c);
            }
            #[cfg(not(target_os = "macos"))]
            {
                if m >= 64 && m * n * k >= 2_000_000 {
                    let chunk_rows = (m / rayon::current_num_threads().max(1)).max(16);
                    c.par_chunks_mut(chunk_rows * n)
                        .enumerate()
                        .for_each(|(ci, c_chunk)| {
                            let r0 = ci * chunk_rows;
                            let rows = c_chunk.len() / n;
                            gemm_nt(rows, n, k, &a[r0 * k..(r0 + rows) * k], b, c_chunk);
                        });
                } else {
                    gemm_nt(m, n, k, a, b, c);
                }
            }
        }
        WeightMatrix::I8 { data, scales } => {
            gemm_nt_i8_w8a32(m, n, k, a, data, scales, c);
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_w8a32_neon_4rows(
    a_ptr: *const f32,
    b0: *const i8,
    b1: *const i8,
    b2: *const i8,
    b3: *const i8,
    k: usize,
) -> [f32; 4] {
    use std::arch::aarch64::{
        vaddvq_f32, vcvtq_f32_s32, vdupq_n_f32, vfmaq_f32, vget_high_s16, vget_high_s8,
        vget_low_s16, vget_low_s8, vld1q_f32, vld1q_s8, vmovl_s16, vmovl_s8,
    };
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut acc2 = vdupq_n_f32(0.0);
    let mut acc3 = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i + 16 <= k {
        let a0 = vld1q_f32(a_ptr.add(i));
        let a1 = vld1q_f32(a_ptr.add(i + 4));
        let a2 = vld1q_f32(a_ptr.add(i + 8));
        let a3 = vld1q_f32(a_ptr.add(i + 12));

        macro_rules! mac16 {
            ($acc:ident, $bp:expr) => {{
                let v8 = vld1q_s8($bp.add(i));
                let lo16 = vmovl_s8(vget_low_s8(v8));
                let hi16 = vmovl_s8(vget_high_s8(v8));
                $acc = vfmaq_f32($acc, a0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))));
                $acc = vfmaq_f32($acc, a1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))));
                $acc = vfmaq_f32($acc, a2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))));
                $acc = vfmaq_f32($acc, a3, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))));
            }};
        }
        mac16!(acc0, b0);
        mac16!(acc1, b1);
        mac16!(acc2, b2);
        mac16!(acc3, b3);
        i += 16;
    }
    let mut s0 = vaddvq_f32(acc0);
    let mut s1 = vaddvq_f32(acc1);
    let mut s2 = vaddvq_f32(acc2);
    let mut s3 = vaddvq_f32(acc3);
    while i < k {
        let av = *a_ptr.add(i);
        s0 += av * f32::from(*b0.add(i));
        s1 += av * f32::from(*b1.add(i));
        s2 += av * f32::from(*b2.add(i));
        s3 += av * f32::from(*b3.add(i));
        i += 1;
    }
    [s0, s1, s2, s3]
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_w8a32_neon_1row(a_ptr: *const f32, b_ptr: *const i8, k: usize) -> f32 {
    use std::arch::aarch64::{
        vaddvq_f32, vcvtq_f32_s32, vdupq_n_f32, vfmaq_f32, vget_high_s16, vget_high_s8,
        vget_low_s16, vget_low_s8, vld1q_f32, vld1q_s8, vmovl_s16, vmovl_s8,
    };
    let mut acc = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i + 16 <= k {
        let v8 = vld1q_s8(b_ptr.add(i));
        let lo16 = vmovl_s8(vget_low_s8(v8));
        let hi16 = vmovl_s8(vget_high_s8(v8));
        acc = vfmaq_f32(
            acc,
            vld1q_f32(a_ptr.add(i)),
            vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))),
        );
        acc = vfmaq_f32(
            acc,
            vld1q_f32(a_ptr.add(i + 4)),
            vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))),
        );
        acc = vfmaq_f32(
            acc,
            vld1q_f32(a_ptr.add(i + 8)),
            vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))),
        );
        acc = vfmaq_f32(
            acc,
            vld1q_f32(a_ptr.add(i + 12)),
            vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))),
        );
        i += 16;
    }
    let mut sum = vaddvq_f32(acc);
    while i < k {
        sum += (*a_ptr.add(i)) * f32::from(*b_ptr.add(i));
        i += 1;
    }
    sum
}

/// High-accuracy `W8A32` GEMM (`INT8` weights, full `FP32` activations) using NEON FMA on AArch64.
pub fn gemm_nt_i8_w8a32(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    b_i8: &[i8],
    b_scales: &[f32],
    c: &mut [f32],
) {
    assert_eq!(a.len(), m * k);
    assert_eq!(b_i8.len(), n * k);
    assert_eq!(b_scales.len(), n);
    assert_eq!(c.len(), m * n);
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    let compute_row = |r: usize, c_row: &mut [f32]| {
        let a_row = &a[r * k..(r + 1) * k];
        #[cfg(target_arch = "aarch64")]
        {
            let a_ptr = a_row.as_ptr();
            let mut j = 0usize;
            while j + 4 <= n {
                // SAFETY: `neon` is mandatory on aarch64; `j + 3 < n` guarantees 4 valid `k`-element rows.
                let dots = unsafe {
                    dot_w8a32_neon_4rows(
                        a_ptr,
                        b_i8.as_ptr().add(j * k),
                        b_i8.as_ptr().add((j + 1) * k),
                        b_i8.as_ptr().add((j + 2) * k),
                        b_i8.as_ptr().add((j + 3) * k),
                        k,
                    )
                };
                c_row[j] = dots[0] * b_scales[j];
                c_row[j + 1] = dots[1] * b_scales[j + 1];
                c_row[j + 2] = dots[2] * b_scales[j + 2];
                c_row[j + 3] = dots[3] * b_scales[j + 3];
                j += 4;
            }
            while j < n {
                // SAFETY: `j < n` guarantees valid `k`-element row.
                let dot = unsafe { dot_w8a32_neon_1row(a_ptr, b_i8.as_ptr().add(j * k), k) };
                c_row[j] = dot * b_scales[j];
                j += 1;
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            for j in 0..n {
                let b_row = &b_i8[j * k..(j + 1) * k];
                let mut acc = 0.0_f32;
                for (&av, &bv) in a_row.iter().zip(b_row.iter()) {
                    acc += av * f32::from(bv);
                }
                c_row[j] = acc * b_scales[j];
            }
        }
    };
    if m >= 8 && m * n * k >= 131_072 {
        c.par_chunks_exact_mut(n)
            .enumerate()
            .for_each(|(r, c_row)| compute_row(r, c_row));
    } else {
        for (r, c_row) in c.chunks_exact_mut(n).enumerate() {
            compute_row(r, c_row);
        }
    }
}

/// Precomputed 2D Rotary Position Embedding (2D RoPE) cosine/sine lookup table for a `(G, G)` patch grid.
///
/// Splits each attention head dimension `head_dim` (divisible by 4) into:
/// - `[0 .. head_dim/2)`: Y-axis (row) rotary pairs with `freq_k = theta^(-2k / (head_dim/2))`
/// - `[head_dim/2 .. head_dim)`: X-axis (col) rotary pairs with identical frequencies.
#[derive(Debug, Clone)]
pub struct Rope2dTable {
    pub head_dim: usize,
    pub cos: Box<[f32]>, // (G*G, head_dim/2)
    pub sin: Box<[f32]>, // (G*G, head_dim/2)
}

impl Rope2dTable {
    /// Build a 2D RoPE table for a `grid_size × grid_size` patch grid and `head_dim` (must be divisible by 4).
    #[must_use]
    pub fn new(grid_size: usize, head_dim: usize, theta: f32) -> Self {
        assert!(
            head_dim > 0 && head_dim.is_multiple_of(4),
            "2D RoPE requires head_dim ({head_dim}) divisible by 4"
        );
        let half = head_dim / 2;
        let quarter = head_dim / 4;
        let n_patches = grid_size * grid_size;
        let mut freqs = Vec::with_capacity(quarter);
        for k in 0..quarter {
            let exp = -(2.0 * (k as f64)) / (half as f64);
            freqs.push(f64::from(theta).powf(exp));
        }

        let mut cos = Vec::with_capacity(n_patches * half);
        let mut sin = Vec::with_capacity(n_patches * half);
        for py in 0..grid_size {
            for px in 0..grid_size {
                for &w in &freqs {
                    let ang = (py as f64) * w;
                    cos.push(ang.cos() as f32);
                    sin.push(ang.sin() as f32);
                }
                for &w in &freqs {
                    let ang = (px as f64) * w;
                    cos.push(ang.cos() as f32);
                    sin.push(ang.sin() as f32);
                }
            }
        }
        Self {
            head_dim,
            cos: cos.into_boxed_slice(),
            sin: sin.into_boxed_slice(),
        }
    }
}

/// Apply 2D RoPE in-place to both `Q` and `K` inside a packed `(seq, 3 * D)` QKV buffer,
/// skipping prefix tokens `0..n_prefix` (such as CLS).
pub fn apply_rope_2d_qkv(
    qkv_buf: &mut [f32],
    seq: usize,
    n_prefix: usize,
    heads: usize,
    dim_head: usize,
    table: &Rope2dTable,
) {
    let d = heads * dim_head;
    let qkv_stride = 3 * d;
    let half = dim_head / 2;
    debug_assert_eq!(table.head_dim, dim_head);
    debug_assert_eq!(qkv_buf.len(), seq * qkv_stride);

    for tok in n_prefix..seq {
        let p_idx = tok - n_prefix;
        let c_row = &table.cos[p_idx * half..(p_idx + 1) * half];
        let s_row = &table.sin[p_idx * half..(p_idx + 1) * half];
        let row_base = tok * qkv_stride;
        for hd in 0..heads {
            // Rotate Q then K for this head
            for qk_base in [row_base + hd * dim_head, row_base + d + hd * dim_head] {
                let slice = &mut qkv_buf[qk_base..qk_base + dim_head];
                for pair in 0..half {
                    let x0 = slice[2 * pair];
                    let x1 = slice[2 * pair + 1];
                    let c = c_row[pair];
                    let s = s_row[pair];
                    slice[2 * pair] = x0 * c - x1 * s;
                    slice[2 * pair + 1] = x0 * s + x1 * c;
                }
            }
        }
    }
}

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
    #[cfg(target_os = "macos")]
    {
        let mi = i32::try_from(m).expect("m fits in i32");
        let ni = i32::try_from(n).expect("n fits in i32");
        let ki = i32::try_from(k).expect("k fits in i32");
        // SAFETY: Validated slice lengths match row-major `a` (m x k), `b` (n x k, transposed), and `c` (m x n).
        unsafe {
            cblas_sgemm(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_TRANS,
                mi,
                ni,
                ki,
                1.0,
                a.as_ptr(),
                ki,
                b.as_ptr(),
                ki,
                0.0,
                c.as_mut_ptr(),
                ni,
            );
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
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

/// Extract normalized 4-channel RGBD patches from an `(H, W, 4)` `u8` buffer into
/// `(num_patches, 4 * patch_size * patch_size)` in `(c, dy, dx)` patch layout.
pub fn extract_normalized_patches_rgbd(
    rgbd_hwc_u8: &[u8],
    img_size: usize,
    patch_size: usize,
    mean: [f32; 4],
    std: [f32; 4],
    out: &mut [f32],
) {
    let grid = img_size / patch_size;
    let pp = patch_size * patch_size;
    let patch_dim = 4 * pp;
    debug_assert_eq!(rgbd_hwc_u8.len(), img_size * img_size * 4);
    debug_assert_eq!(out.len(), grid * grid * patch_dim);

    let mut lut = [[0.0_f32; 256]; 4];
    for c in 0..4 {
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
                    let pix_base = (row_base + dx) * 4;
                    let spatial = dy * patch_size + dx;
                    dst[spatial] = lut[0][usize::from(rgbd_hwc_u8[pix_base])];
                    dst[pp + spatial] = lut[1][usize::from(rgbd_hwc_u8[pix_base + 1])];
                    dst[2 * pp + spatial] = lut[2][usize::from(rgbd_hwc_u8[pix_base + 2])];
                    dst[3 * pp + spatial] = lut[3][usize::from(rgbd_hwc_u8[pix_base + 3])];
                }
            }
        }
    }
}

/// Interleave separate `(H, W, 3)` RGB and `(H, W)` depth `u8` frames into `(H, W, 4)` RGBD.
#[must_use]
pub fn interleave_rgbd(rgb: &[u8], depth: &[u8]) -> Vec<u8> {
    assert_eq!(rgb.len(), depth.len() * 3);
    let mut out = Vec::with_capacity(depth.len() * 4);
    for (px, &d) in rgb.as_chunks::<3>().0.iter().zip(depth.iter()) {
        out.push(px[0]);
        out.push(px[1]);
        out.push(px[2]);
        out.push(d);
    }
    out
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

    #[test]
    fn gemm_i8_w8a32_matches_f32_closely() {
        let m = 5usize;
        let n = 7usize;
        let k = 37usize; // intentionally not a multiple of 16 to test NEON tail!
        let a: Vec<f32> = (0..m * k)
            .map(|i| (((i * 31 + 7) % 97) as f32 - 48.0) * 0.03)
            .collect();
        let b: Vec<f32> = (0..n * k)
            .map(|i| (((i * 17 + 13) % 89) as f32 - 44.0) * 0.025)
            .collect();
        let (bq, bsc) = quantize_f32_rowwise_i8(&b, n, k);

        let mut c_ref = vec![0.0_f32; m * n];
        let mut c_q = vec![0.0_f32; m * n];
        gemm_nt(m, n, k, &a, &b, &mut c_ref);
        gemm_nt_i8_w8a32(m, n, k, &a, &bq, &bsc, &mut c_q);

        let mut dot = 0.0_f64;
        let mut na = 0.0_f64;
        let mut nb = 0.0_f64;
        for (&x, &y) in c_ref.iter().zip(c_q.iter()) {
            dot += f64::from(x) * f64::from(y);
            na += f64::from(x) * f64::from(x);
            nb += f64::from(y) * f64::from(y);
        }
        let cos = dot / (na * nb).sqrt();
        assert!(cos > 0.9999, "W8A32 GEMM cosine sim too low: {cos}");
    }

    #[test]
    fn rope_2d_preserves_norm_and_relative_shift() {
        let tbl = Rope2dTable::new(4, 16, 10000.0);
        let q = [
            0.5_f32, -0.3, 0.8, 0.2, -0.6, 0.4, 0.1, -0.9, 0.3, 0.7, -0.4, 0.5, -0.2, 0.6, 0.9,
            -0.1,
        ];
        let k = [
            -0.4_f32, 0.6, 0.2, -0.7, 0.5, 0.1, -0.8, 0.3, 0.9, -0.2, 0.4, 0.3, 0.7, -0.5, 0.1, 0.8,
        ];
        // Build a 17-token QKV buffer (1 CLS + 16 patches), 1 head, D=16
        let seq = 17usize;
        let d = 16usize;
        let mut qkv = vec![0.0_f32; seq * 3 * d];
        for tok in 0..seq {
            let base = tok * 3 * d;
            qkv[base..base + d].copy_from_slice(&q);
            qkv[base + d..base + 2 * d].copy_from_slice(&k);
        }
        apply_rope_2d_qkv(&mut qkv, seq, 1, 1, d, &tbl);

        // CLS token (tok 0) must be unchanged
        assert_eq!(&qkv[0..d], &q);

        // Norm preserved on patch (2, 3) -> tok = 1 + 2*4 + 3 = 12
        let base12 = 12 * 3 * d;
        let n_before: f32 = q.iter().map(|v| v * v).sum();
        let n_after: f32 = qkv[base12..base12 + d].iter().map(|v| v * v).sum();
        assert!((n_before - n_after).abs() < 1e-5);

        // Relative shift invariance: <R(0,1)q, R(1,2)k> == <R(2,1)q, R(3,2)k>
        let dot_pair = |tq: usize, tk: usize| -> f32 {
            let bq = tq * 3 * d;
            let bk = tk * 3 * d + d;
            (0..d).map(|i| qkv[bq + i] * qkv[bk + i]).sum()
        };
        let d1 = dot_pair(1 + 1, 1 + 4 + 2);
        let d2 = dot_pair(1 + 2 * 4 + 1, 1 + 3 * 4 + 2);
        assert!((d1 - d2).abs() < 1e-5, "d1={d1} d2={d2}");
    }
}
