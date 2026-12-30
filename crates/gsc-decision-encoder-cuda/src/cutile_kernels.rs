//! cuTile 0.5.x tile 级 Tensor Core 内核（可选 `cutile-kernels` feature，
//! REQ-KERNEL-STACK-5-AC02、REQ-ENC-BACKENDS-4-AC03）。
//!
//! 该 feature 显式启用 cuTile（Tile IR / Tensor Core `mma`）路径，需 CUDA 13.3+
//! 工具链与 `tileiras`、SM80+ GPU；默认 feature 集（`default = []`）不编译本模块，
//! 默认 GEMM 仍走 `CudaEncoderBackend` 的自研 NVRTC tiled 内核，不静默切换。
//!
//! 本模块使用 `cutile` 真实 `#[cutile::module]` / `#[cutile::entry]` 定义
//! Tensor Core GEMM、行 softmax 与 RMSNorm 内核，并提供同步阻塞 host 封装
//! （`cutile::cuda_async` 的 `.sync()`，无需 tokio 运行时）。执行期工具链/驱动/设备
//! 失败统一映射为 [`ErrorCode::BackendUnavailable`]，不回退 CPU。

use std::sync::Arc;

use cutile::cuda_async::device_context::set_default_device;
use cutile::prelude::*;
use gsc_decision_core::error::{ErrorCode, GscDecisionError};

/// cuTile Tensor Core GEMM tile 边长 `(BM, BN, BK)`（`mma` 要求 16 倍数行/列 tile）。
pub const CUTILE_GEMM_TILE: (usize, usize, usize) = (16, 16, 16);

#[cutile::module]
mod cutile_fused_kernels {
    use cutile::core::*;

    /// `C[M, N] = A[M, K] * B[K, N]`，Tensor Core `mma` 分块累加（f32 累加器）。
    #[cutile::entry()]
    fn gemm_mma<const BM: i32, const BN: i32, const BK: i32>(
        z: &mut Tensor<f32, { [BM, BN] }>,
        a: &Tensor<f32, { [-1, -1] }>,
        b: &Tensor<f32, { [-1, -1] }>,
    ) {
        let pa = a.partition(shape![BM, BK]);
        let pb = b.partition(shape![BK, BN]);
        let pid: (i32, i32, i32) = get_tile_block_id();
        let mut acc: Tile<f32, { [BM, BN] }> = constant(0.0f32, shape![BM, BN]);
        for k_tile in 0i32..num_tiles(&pa, 1) {
            let ta: Tile<f32, { [BM, BK] }> = pa.load([pid.0, k_tile]);
            let tb: Tile<f32, { [BK, BN] }> = pb.load([k_tile, pid.1]);
            acc = mma(ta, tb, acc);
        }
        z.store(acc);
    }

    /// 按行数值稳定 softmax（要求 `BN` 等于行宽，分块沿行维展开）。
    #[cutile::entry()]
    fn softmax_rows<const BM: i32, const BN: i32>(
        y: &mut Tensor<f32, { [BM, BN] }>,
        x: &Tensor<f32, { [-1, -1] }>,
    ) {
        let tile_x: Tile<f32, { [BM, BN] }> = x.load_like(y);
        let row_max: Tile<f32, { [BM] }> = reduce_max(tile_x, 1i32);
        let row_max: Tile<f32, { [BM, BN] }> = row_max.reshape(shape![BM, 1]).broadcast(y.shape());
        let num: Tile<f32, { [BM, BN] }> = exp(tile_x - row_max);
        let denom: Tile<f32, { [BM] }> = reduce_sum(num, 1i32);
        let denom: Tile<f32, { [BM, BN] }> = denom.reshape(shape![BM, 1]).broadcast(y.shape());
        y.store(num / denom);
    }

    /// RMSNorm：`y = x / sqrt(mean(x^2) + eps) * weight`（要求 `BN` 等于列宽）。
    #[cutile::entry()]
    fn rms_norm<const BM: i32, const BN: i32>(
        y: &mut Tensor<f32, { [BM, BN] }>,
        x: &Tensor<f32, { [-1, -1] }>,
        weight: &Tensor<f32, { [BN] }>,
        eps: f32,
    ) {
        let tile_x: Tile<f32, { [BM, BN] }> = x.load_like(y);
        let sq: Tile<f32, { [BM, BN] }> = tile_x * tile_x;
        let sum_sq: Tile<f32, { [BM] }> = reduce_sum(sq, 1i32);
        let n: Tile<f32, { [BM] }> = broadcast_scalar(BN as f32, shape![BM]);
        let mean: Tile<f32, { [BM] }> = sum_sq / n;
        let var_eps: Tile<f32, { [BM] }> = mean + broadcast_scalar(eps, shape![BM]);
        let inv: Tile<f32, { [BM, BN] }> = rsqrt(var_eps, ftz::Disabled)
            .reshape(shape![BM, 1])
            .broadcast(y.shape());
        let w: Tile<f32, { [1, BN] }> = weight
            .partition(shape![BN])
            .load([0i32])
            .reshape(shape![1, BN]);
        y.store(tile_x * inv * w.broadcast(y.shape()));
    }
}

fn invalid(message: impl Into<String>) -> GscDecisionError {
    GscDecisionError::new(ErrorCode::RequestInvalid, message)
}

fn backend_error(context: &str, err: impl std::fmt::Display) -> GscDecisionError {
    GscDecisionError::new(
        ErrorCode::BackendUnavailable,
        format!(
            "cuTile {context} failed on CUDA device: {err}; requires SM80+ GPU and CUDA 13.3+ tileiras"
        ),
    )
}

fn upload_2d(data: &[f32], rows: usize, cols: usize) -> Result<Arc<Tensor<f32>>, GscDecisionError> {
    let flat: Arc<Vec<f32>> = Arc::new(data.to_vec());
    let tensor: Tensor<f32> = api::copy_host_vec_to_device(&flat)
        .sync()
        .map_err(|err| backend_error("host-to-device copy", err))?;
    tensor
        .reshape(&[rows, cols])
        .map(Into::into)
        .map_err(|err| backend_error("reshape 2d", err))
}

fn check_2d(name: &str, rows: usize, cols: usize, len: usize) -> Result<(), GscDecisionError> {
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| invalid(format!("{name} dimension overflow ({rows}x{cols})")))?;
    if rows == 0 || cols == 0 || len != expected {
        return Err(invalid(format!(
            "{name}: expected non-empty [{rows}, {cols}] ({expected} elements), got {len} elements"
        )));
    }
    Ok(())
}

/// 使用 cuTile Tensor Core `mma` 执行 `C[m, n] = A[m, k] * B[k, n]`（同步阻塞返回 CPU f32）。
///
/// 显式调用入口：仅在 feature `cutile-kernels` 开启且调用方显式选择 cuTile 路径时使用；
/// 失败返回 `BackendUnavailable`，不回退其它 GEMM 实现。
pub fn cutile_gemm(
    device_index: usize,
    a: &[f32],
    m: usize,
    k: usize,
    b: &[f32],
    n: usize,
) -> Result<Vec<f32>, GscDecisionError> {
    check_2d("cutile_gemm A", m, k, a.len())?;
    check_2d("cutile_gemm B", k, n, b.len())?;
    set_default_device(device_index);

    let a_dev = upload_2d(a, m, k)?;
    let b_dev = upload_2d(b, k, n)?;
    let z: Tensor<f32> = api::zeros::<f32>(&[m, n])
        .sync()
        .map_err(|err| backend_error("allocate gemm output", err))?;
    let (bm, bn, bk) = CUTILE_GEMM_TILE;
    let (z, _, _) = cutile_fused_kernels::gemm_mma(z.partition([bm, bn]), a_dev, b_dev)
        .generics(vec![bm.to_string(), bn.to_string(), bk.to_string()])
        .sync()
        .map_err(|err| backend_error("gemm_mma launch", err))?;
    let out: Vec<f32> = z
        .unpartition()
        .to_host_vec()
        .sync()
        .map_err(|err| backend_error("gemm_mma device-to-host copy", err))?;
    if out.len() != m * n {
        return Err(GscDecisionError::new(
            ErrorCode::Internal,
            format!(
                "cuTile GEMM returned {} elements, expected {}",
                out.len(),
                m * n
            ),
        ));
    }
    Ok(out)
}

/// 使用 cuTile 执行按行 softmax（原地覆盖 `x`，形状 `[rows, cols]`，同步返回）。
pub fn cutile_softmax_rows(
    device_index: usize,
    x: &mut [f32],
    rows: usize,
    cols: usize,
) -> Result<(), GscDecisionError> {
    check_2d("cutile_softmax_rows x", rows, cols, x.len())?;
    set_default_device(device_index);
    let x_dev = upload_2d(x, rows, cols)?;
    let y: Tensor<f32> = api::zeros::<f32>(&[rows, cols])
        .sync()
        .map_err(|err| backend_error("allocate softmax output", err))?;
    let bm = 16usize;
    let bn = cols;
    let (_y, _x) = cutile_fused_kernels::softmax_rows(y.partition([bm, bn]), x_dev)
        .sync()
        .map_err(|err| backend_error("softmax_rows launch", err))?;
    let out: Vec<f32> = _y
        .unpartition()
        .to_host_vec()
        .sync()
        .map_err(|err| backend_error("softmax device-to-host copy", err))?;
    if out.len() != rows * cols {
        return Err(GscDecisionError::new(
            ErrorCode::Internal,
            format!(
                "cuTile softmax returned {} elements, expected {}",
                out.len(),
                rows * cols
            ),
        ));
    }
    x.copy_from_slice(&out);
    Ok(())
}

/// 使用 cuTile 执行 RMSNorm（`x` 形状 `[rows, dim]`，写入 `y` 并重载回 `x`，同步返回）。
pub fn cutile_rms_norm(
    device_index: usize,
    x: &mut [f32],
    rows: usize,
    dim: usize,
    weight: &[f32],
    eps: f32,
) -> Result<(), GscDecisionError> {
    check_2d("cutile_rms_norm x", rows, dim, x.len())?;
    if weight.len() != dim {
        return Err(invalid(format!(
            "cutile_rms_norm weight length {} does not match dim {dim}",
            weight.len()
        )));
    }
    if !(eps.is_finite() && eps > 0.0) {
        return Err(invalid(format!(
            "cutile_rms_norm eps must be positive finite, got {eps}"
        )));
    }
    set_default_device(device_index);
    let x_dev = upload_2d(x, rows, dim)?;
    let w_flat: Arc<Vec<f32>> = Arc::new(weight.to_vec());
    let w_tensor: Tensor<f32> = api::copy_host_vec_to_device(&w_flat)
        .sync()
        .map_err(|err| backend_error("upload rms_norm weight", err))?;
    let w_dev: Arc<Tensor<f32>> = w_tensor
        .reshape(&[dim])
        .map_err(|err| backend_error("reshape rms_norm weight", err))?
        .into();
    let y: Tensor<f32> = api::zeros::<f32>(&[rows, dim])
        .sync()
        .map_err(|err| backend_error("allocate rms_norm output", err))?;
    let bm = 16usize;
    let bn = dim;
    let (y_part, _, _, _) =
        cutile_fused_kernels::rms_norm(y.partition([bm, bn]), x_dev, w_dev, eps)
            .sync()
            .map_err(|err| backend_error("rms_norm launch", err))?;
    let out: Vec<f32> = y_part
        .unpartition()
        .to_host_vec()
        .sync()
        .map_err(|err| backend_error("rms_norm device-to-host copy", err))?;
    if out.len() != rows * dim {
        return Err(GscDecisionError::new(
            ErrorCode::Internal,
            format!(
                "cuTile rms_norm returned {} elements, expected {}",
                out.len(),
                rows * dim
            ),
        ));
    }
    x.copy_from_slice(&out);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::probe::cuda_backend_available;

    #[test]
    fn cutile_input_validation_is_request_invalid() {
        let mut buf = vec![1.0f32; 8];
        assert_eq!(
            cutile_gemm(0, &buf, 0, 2, &buf, 2).unwrap_err().code,
            ErrorCode::RequestInvalid
        );
        assert_eq!(
            cutile_gemm(0, &buf, 2, 3, &buf, 2).unwrap_err().code,
            ErrorCode::RequestInvalid
        );
        assert_eq!(
            cutile_softmax_rows(0, &mut buf, 2, 8).unwrap_err().code,
            ErrorCode::RequestInvalid
        );
        assert_eq!(
            cutile_rms_norm(0, &mut buf, 2, 4, &[1.0; 3], 1e-5)
                .unwrap_err()
                .code,
            ErrorCode::RequestInvalid
        );
        assert_eq!(
            cutile_rms_norm(0, &mut buf, 2, 4, &[1.0; 4], 0.0)
                .unwrap_err()
                .code,
            ErrorCode::RequestInvalid
        );
    }

    #[test]
    fn cutile_gemm_runs_only_when_sm80_gpu_present_or_fails_closed() {
        if !cuda_backend_available() {
            let err = cutile_gemm(0, &[1.0f32; 64], 8, 8, &[1.0f32; 64], 8)
                .expect_err("cuTile without SM80+ must fail closed");
            assert_eq!(err.code, ErrorCode::BackendUnavailable, "{err}");
        }
    }
}
