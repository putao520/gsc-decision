//! MLX 独占 worker 线程：在 worker 线程内创建并永久持有 `MlxContext`。
//!
//! 契约锚：
//! - REQ-ENC-BACKENDS-4-AC04：mlx 数组不 Send，编码器由专用独占 worker 线程驱动；
//! - SPEC/14-RUNTIME `SM-WORKER-01`：job panic 经 `catch_unwind` 隔离并转为
//!   `GscDecisionError::Internal` 返回调用方，worker 存活继续处理后续 job。

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::mpsc;
use std::thread::{self, JoinHandle, ThreadId};
use std::time::Duration;

use gsc_decision_core::error::{ErrorCode, GscDecisionError};
use gsc_decision_core::kernels::DType;
use parking_lot::Mutex;

use crate::context::MlxContext;
use crate::util::{backend_unavailable, panic_message};

/// 初始化握手超时（超时后不阻塞 join，丢弃 sender 让 worker 退出）。
const INIT_TIMEOUT: Duration = Duration::from_secs(10);

type Job = Box<dyn FnOnce(&MlxContext) + Send + 'static>;

/// 专用独占 worker：仅通过消息传递提交闭包，不跨线程共享 `MlxContext`/`Array`。
pub struct MlxWorker {
    sender: Mutex<Option<mpsc::Sender<Job>>>,
    handle: Mutex<Option<JoinHandle<()>>>,
    thread_id: ThreadId,
    device_name: String,
    unavailable_reason: Option<String>,
}

impl std::fmt::Debug for MlxWorker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MlxWorker")
            .field("thread_id", &self.thread_id)
            .field("device_name", &self.device_name)
            .field("available", &self.is_available())
            .finish_non_exhaustive()
    }
}

impl MlxWorker {
    /// 启动独占 worker 并同步确认 MLX/Metal 可用；不可用立即返回
    /// `ErrorCode::BackendUnavailable`（不静默回退）。
    pub fn spawn(dtype: DType) -> Result<std::sync::Arc<Self>, GscDecisionError> {
        Self::spawn_inner(dtype, true).map(std::sync::Arc::new)
    }

    /// 启动 worker，但允许 MLX/Metal 不可用（上下文记录原因）；
    /// 供纯 Rust job 与不可用行为测试使用（生产路径一律用 [`MlxWorker::spawn`]）。
    #[cfg(test)]
    pub(crate) fn spawn_allow_unavailable(
        dtype: DType,
    ) -> Result<std::sync::Arc<Self>, GscDecisionError> {
        Self::spawn_inner(dtype, false).map(std::sync::Arc::new)
    }

    fn spawn_inner(dtype: DType, require_init_ok: bool) -> Result<Self, GscDecisionError> {
        let (job_tx, job_rx) = mpsc::channel::<Job>();
        let (init_tx, init_rx) = mpsc::channel::<(ThreadId, Result<String, String>)>();

        let handle = thread::Builder::new()
            .name("gsc-mlx-worker".to_string())
            .spawn(move || {
                let ctx = MlxContext::create(dtype);
                let worker_tid = thread::current().id();
                let init_result = ctx.require_available().map(|()| ctx.device_name());
                let _ = init_tx.send((worker_tid, init_result.map_err(|err| err.message)));

                // worker 上下文在 Apple 初始化失败或非 Apple 时仍可用于纯 Rust job 隔离测试；
                // 触及 MLX 的原语由 ctx 自身 fail-closed 返回 BackendUnavailable。
                while let Ok(job) = job_rx.recv() {
                    let _ = catch_unwind(AssertUnwindSafe(|| job(&ctx)));
                }
            })
            .map_err(|err| {
                backend_unavailable(format!("failed to spawn MLX worker thread: {err}"))
            })?;

        match init_rx.recv_timeout(INIT_TIMEOUT) {
            Ok((thread_id, init_res)) => {
                let (device_name, unavailable_reason) = match init_res {
                    Ok(name) => (name, None),
                    Err(reason) => ("unavailable".to_string(), Some(reason)),
                };
                if require_init_ok {
                    if let Some(reason) = unavailable_reason {
                        // 关闭 sender 触发 worker recv 返回 Err 退出，再回收线程。
                        drop(job_tx);
                        let _ = handle.join();
                        return Err(backend_unavailable(format!(
                            "MLX backend is not available: {reason}"
                        )));
                    }
                }
                Ok(Self {
                    sender: Mutex::new(Some(job_tx)),
                    handle: Mutex::new(Some(handle)),
                    thread_id,
                    device_name,
                    unavailable_reason,
                })
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                drop(job_tx);
                // 初始化卡死时不 join（避免阻塞调用方）；job_tx 关闭后线程恢复运行即退出。
                drop(handle);
                Err(backend_unavailable(format!(
                    "MLX worker initialization timed out after {}s",
                    INIT_TIMEOUT.as_secs()
                )))
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                drop(job_tx);
                let _ = handle.join();
                Err(backend_unavailable(
                    "MLX worker exited during context initialization",
                ))
            }
        }
    }

    /// 独占 worker 的 OS 线程 ID。
    pub fn thread_id(&self) -> ThreadId {
        self.thread_id
    }

    /// MLX/Metal 是否已通过初始化确认可用。
    pub fn is_available(&self) -> bool {
        self.unavailable_reason.is_none()
    }

    /// 上下文设备描述（可用时为 MLX Device 描述，如 `Device(gpu, 0)`）。
    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    /// 初始化不可用原因（可用时为 `None`）。
    pub fn unavailable_reason(&self) -> Option<&str> {
        self.unavailable_reason.as_deref()
    }

    /// 提交闭包到独占 worker 线程执行并同步等待结果。
    ///
    /// 闭包内 panic 被隔离并转为 `ErrorCode::Internal`（worker 存活，不静默重试）；
    /// worker 队列/线程终止返回 `ErrorCode::BackendUnavailable`。
    pub fn execute<R: Send + 'static>(
        &self,
        f: impl FnOnce(&MlxContext) -> Result<R, GscDecisionError> + Send + 'static,
    ) -> Result<R, GscDecisionError> {
        let (reply_tx, reply_rx) = mpsc::channel::<Result<R, GscDecisionError>>();
        let job: Job = Box::new(move |ctx| {
            let outcome = catch_unwind(AssertUnwindSafe(|| f(ctx))).unwrap_or_else(|payload| {
                Err(GscDecisionError::new(
                    ErrorCode::Internal,
                    format!("MLX worker job panicked: {}", panic_message(payload)),
                ))
            });
            let _ = reply_tx.send(outcome);
        });

        {
            let guard = self.sender.lock();
            let tx = guard.as_ref().ok_or_else(|| {
                backend_unavailable("MLX worker has been shut down; encoder cannot execute jobs")
            })?;
            tx.send(job).map_err(|_| {
                backend_unavailable("MLX worker queue is closed (worker thread terminated)")
            })?;
        }

        reply_rx.recv().map_err(|_| {
            GscDecisionError::new(
                ErrorCode::Internal,
                "MLX worker job result channel closed before delivering a response",
            )
        })?
    }
}

impl Drop for MlxWorker {
    fn drop(&mut self) {
        self.sender.lock().take();
        if let Some(handle) = self.handle.lock().take() {
            if handle.thread().id() != thread::current().id() {
                let _ = handle.join();
            }
        }
    }
}
