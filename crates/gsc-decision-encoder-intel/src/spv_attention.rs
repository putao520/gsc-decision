//! 自研融合 GQA/因果 Attention SPIR-V 内核（通过 `oxicuda_levelzero::spirv::SpvModule` 公开 API 发射）。
//!
//! 不直接使用 `spirv_nn::attention_spirv` 的原因（已读上游源码核实）：
//! 上游把 `OpVariable(Function)` 放在非首块（如 `var_max`、`var_sk`、`var_dot`），违反 SPIR-V
//! 「Function 存储类 OpVariable 必须是函数第一个基本块且先于其它非变量指令」规则；
//! 同时上游要求 `num_kv_heads == num_heads`、因果掩码固定 `sk <= sq`（无 `seq_k - seq_q` 偏移），
//! 并把序列维度烘成 `OpConstant` 导致不同形状重复编译模块。
//!
//! 本模块生成单个动态形状 kernel（所有维度运行时传入）：
//! - 6 个 Function `OpVariable` 全部位于 entry 块 `OpLabel` 之后最前面；
//! - Q/O 为 `[seq_q, num_heads * head_dim]`（行 `gid` 对应 `sq = gid / num_heads`、`h = gid % num_heads`），
//!   K/V 为 `[seq_k, num_kv_heads * head_dim]`，GQA 直接按 `kvh = h / group` 索引（无需展开 K/V）；
//! - 每 work-item 负责一行：Pass1 求 `max`（OpenCL.std `fmax`），Pass2 计算 `w = exp(score - max)`、
//!   累加 `sum` 与加权 V，最后乘 `1/sum` 归一化（数值稳定两遍 softmax）；
//! - 因果掩码 `key_end = causal ? (sq + offset + 1) : seq_k`（host 传 `offset = seq_k - seq_q`，与 CPU 一致）；
//! - 仅使用 f32（不声明 `Float64` capability）。

use oxicuda_levelzero::spirv::SpvModule;

const OP_EXT_INST: u32 = 12;
const OP_EXT_INST_IMPORT: u32 = 11;
const OP_MEMORY_MODEL: u32 = 14;
const OP_ENTRY_POINT: u32 = 15;
const OP_EXECUTION_MODE: u32 = 16;
const OP_CAPABILITY: u32 = 17;
const OP_TYPE_VOID: u32 = 19;
const OP_TYPE_BOOL: u32 = 20;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_FLOAT: u32 = 22;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_POINTER: u32 = 32;
const OP_TYPE_FUNCTION: u32 = 33;
const OP_CONSTANT: u32 = 43;
const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_PARAMETER: u32 = 55;
const OP_FUNCTION_END: u32 = 56;
const OP_VARIABLE: u32 = 59;
const OP_LOAD: u32 = 61;
const OP_STORE: u32 = 62;
const OP_IN_BOUNDS_PTR_ACCESS_CHAIN: u32 = 70;
const OP_DECORATE: u32 = 71;
const OP_COMPOSITE_EXTRACT: u32 = 81;
const OP_I_ADD: u32 = 128;
const OP_F_ADD: u32 = 129;
const OP_F_SUB: u32 = 131;
const OP_I_MUL: u32 = 132;
const OP_F_MUL: u32 = 133;
const OP_U_DIV: u32 = 134;
const OP_F_DIV: u32 = 136;
const OP_U_MOD: u32 = 137;
const OP_U_LESS_THAN: u32 = 176;
const OP_LOOP_MERGE: u32 = 246;
const OP_SELECTION_MERGE: u32 = 247;
const OP_LABEL: u32 = 248;
const OP_BRANCH: u32 = 249;
const OP_BRANCH_CONDITIONAL: u32 = 250;
const OP_RETURN: u32 = 253;

const CAPABILITY_ADDRESSES: u32 = 4;
const CAPABILITY_KERNEL: u32 = 6;
const ADDRESSING_MODEL_PHYSICAL64: u32 = 2;
const MEMORY_MODEL_OPENCL: u32 = 2;
const EXECUTION_MODEL_KERNEL: u32 = 6;
const EXECUTION_MODE_LOCAL_SIZE: u32 = 17;
const DECORATION_BUILTIN: u32 = 11;
const BUILTIN_GLOBAL_INVOCATION_ID: u32 = 28;
const STORAGE_CLASS_INPUT: u32 = 1;
const STORAGE_CLASS_CROSS_WORKGROUP: u32 = 5;
const STORAGE_CLASS_FUNCTION: u32 = 7;
const CONTROL_NONE: u32 = 0;

const OPENCL_EXP: u32 = 19;
const OPENCL_FMAX: u32 = 27;
const LOCAL_SIZE_X: u32 = 256;

struct Types {
    ty_bool: u32,
    ty_uint: u32,
    ty_float: u32,
    ptr_cross_float: u32,
    c_u0: u32,
    c_u1: u32,
    c_f0: u32,
    c_f1: u32,
    c_neg_inf: u32,
    opencl_ext: u32,
}

struct VarSet {
    sk: u32,
    i: u32,
    dot: u32,
    max: u32,
    sum: u32,
    ke: u32,
}

struct LoopLabels {
    hdr: u32,
    body: u32,
    cont: u32,
    merge: u32,
}

impl LoopLabels {
    fn alloc(m: &mut SpvModule) -> Self {
        Self {
            hdr: m.alloc_id(),
            body: m.alloc_id(),
            cont: m.alloc_id(),
            merge: m.alloc_id(),
        }
    }

    /// 打开始结构化计数循环：`var = 0` 后进入 header，`iv` 为 header 中的当前值（支配 body 与 cont）。
    fn open(&self, m: &mut SpvModule, t: &Types, var: u32, bound: u32) -> u32 {
        m.emit(OP_STORE, &[var, t.c_u0]);
        m.emit(OP_BRANCH, &[self.hdr]);
        m.emit(OP_LABEL, &[self.hdr]);
        let iv = m.alloc_id();
        m.emit(OP_LOAD, &[t.ty_uint, iv, var]);
        let cond = m.alloc_id();
        m.emit(OP_U_LESS_THAN, &[t.ty_bool, cond, iv, bound]);
        m.emit(OP_LOOP_MERGE, &[self.merge, self.cont, CONTROL_NONE]);
        m.emit(OP_BRANCH_CONDITIONAL, &[cond, self.body, self.merge]);
        m.emit(OP_LABEL, &[self.body]);
        iv
    }

    fn close(self, m: &mut SpvModule, t: &Types, var: u32, iv: u32) {
        m.emit(OP_BRANCH, &[self.cont]);
        m.emit(OP_LABEL, &[self.cont]);
        let inc = m.alloc_id();
        m.emit(OP_I_ADD, &[t.ty_uint, inc, iv, t.c_u1]);
        m.emit(OP_STORE, &[var, inc]);
        m.emit(OP_BRANCH, &[self.hdr]);
        m.emit(OP_LABEL, &[self.merge]);
    }
}

fn emit_bin(m: &mut SpvModule, op: u32, ty: u32, a: u32, b: u32) -> u32 {
    let id = m.alloc_id();
    m.emit(op, &[ty, id, a, b]);
    id
}

fn emit_const(m: &mut SpvModule, ty: u32, bits: u32) -> u32 {
    let id = m.alloc_id();
    m.emit(OP_CONSTANT, &[ty, id, bits]);
    id
}

fn emit_opencl_ext(m: &mut SpvModule, t: &Types, inst: u32, args: &[u32]) -> u32 {
    let id = m.alloc_id();
    let mut ops = vec![t.ty_float, id, t.opencl_ext, inst];
    ops.extend_from_slice(args);
    m.emit(OP_EXT_INST, &ops);
    id
}

fn load_global_at(m: &mut SpvModule, t: &Types, base: u32, index: u32) -> u32 {
    let ptr = m.alloc_id();
    m.emit(
        OP_IN_BOUNDS_PTR_ACCESS_CHAIN,
        &[t.ptr_cross_float, ptr, base, index],
    );
    let value = m.alloc_id();
    m.emit(OP_LOAD, &[t.ty_float, value, ptr]);
    value
}

fn store_global_at(m: &mut SpvModule, t: &Types, base: u32, index: u32, value: u32) {
    let ptr = m.alloc_id();
    m.emit(
        OP_IN_BOUNDS_PTR_ACCESS_CHAIN,
        &[t.ptr_cross_float, ptr, base, index],
    );
    m.emit(OP_STORE, &[ptr, value]);
}

fn load_local(m: &mut SpvModule, ty: u32, var: u32) -> u32 {
    let id = m.alloc_id();
    m.emit(OP_LOAD, &[ty, id, var]);
    id
}

/// 发射内层 `d` 循环计算 `dot(q[q_base..], k[k_off..])` 并返回 dot 结果 ID。
/// 内部复用 `v_i` 与 `v_dot`（与其它内层循环不嵌套重叠）。
fn emit_dot_inner(
    m: &mut SpvModule,
    t: &Types,
    v_i: u32,
    v_dot: u32,
    p_q: u32,
    p_k: u32,
    q_base: u32,
    k_off: u32,
    head_dim: u32,
) -> u32 {
    m.emit(OP_STORE, &[v_dot, t.c_f0]);
    let l = LoopLabels::alloc(m);
    let d = l.open(m, t, v_i, head_dim);
    let q_idx = emit_bin(m, OP_I_ADD, t.ty_uint, q_base, d);
    let qv = load_global_at(m, t, p_q, q_idx);
    let k_idx = emit_bin(m, OP_I_ADD, t.ty_uint, k_off, d);
    let kv = load_global_at(m, t, p_k, k_idx);
    let prod = emit_bin(m, OP_F_MUL, t.ty_float, qv, kv);
    let prev = load_local(m, t.ty_float, v_dot);
    let next = emit_bin(m, OP_F_ADD, t.ty_float, prev, prod);
    m.emit(OP_STORE, &[v_dot, next]);
    l.close(m, t, v_i, d);
    load_local(m, t.ty_float, v_dot)
}

/// 生成 entry point 名为 `"main"` 的 GQA/因果 attention SPIR-V 模块。
///
/// Kernel 参数（13 个，`zeKernelSetArgumentValue` 按索引传入）：
/// 0 `q` (float*), 1 `k` (float*), 2 `v` (float*), 3 `o` (float*),
/// 4 `seq_q` (u32), 5 `seq_k` (u32), 6 `num_heads` (u32), 7 `num_kv_heads` (u32),
/// 8 `head_dim` (u32), 9 `group` (u32), 10 `offset` (u32), 11 `causal` (u32), 12 `scale` (f32)。
pub fn gqa_attention_spirv() -> Vec<u32> {
    let mut m = SpvModule::new();

    let ty_void = m.alloc_id();
    let ty_bool = m.alloc_id();
    let ty_uint = m.alloc_id();
    let ty_float = m.alloc_id();
    let ty_v3uint = m.alloc_id();
    let ptr_in_v3uint = m.alloc_id();
    let ptr_cross_float = m.alloc_id();
    let ptr_func_uint = m.alloc_id();
    let ptr_func_float = m.alloc_id();
    let c_u0 = emit_const(&mut m, ty_uint, 0);
    let c_u1 = emit_const(&mut m, ty_uint, 1);
    let c_f0 = emit_const(&mut m, ty_float, 0.0f32.to_bits());
    let c_f1 = emit_const(&mut m, ty_float, 1.0f32.to_bits());
    let c_neg_inf = emit_const(&mut m, ty_float, f32::NEG_INFINITY.to_bits());
    let var_gid = m.alloc_id();
    let opencl_ext = m.alloc_id();
    let main_fn = m.alloc_id();

    // 1) Capabilities；2) Extension import；3) Memory model。
    m.emit(OP_CAPABILITY, &[CAPABILITY_KERNEL]);
    m.emit(OP_CAPABILITY, &[CAPABILITY_ADDRESSES]);
    let mut ext_ops = vec![opencl_ext];
    ext_ops.extend(SpvModule::string_words("OpenCL.std"));
    m.emit(OP_EXT_INST_IMPORT, &ext_ops);
    m.emit(
        OP_MEMORY_MODEL,
        &[ADDRESSING_MODEL_PHYSICAL64, MEMORY_MODEL_OPENCL],
    );

    // 5) Entry point（Kernel 执行模型）；6) ExecutionMode LocalSize。
    let mut ep_ops = vec![EXECUTION_MODEL_KERNEL, main_fn];
    ep_ops.extend(SpvModule::string_words("main"));
    ep_ops.push(var_gid);
    m.emit(OP_ENTRY_POINT, &ep_ops);
    m.emit(
        OP_EXECUTION_MODE,
        &[main_fn, EXECUTION_MODE_LOCAL_SIZE, LOCAL_SIZE_X, 1, 1],
    );

    // 7) Decorations；8) Types；9) Constants & 全局变量。
    m.emit(
        OP_DECORATE,
        &[var_gid, DECORATION_BUILTIN, BUILTIN_GLOBAL_INVOCATION_ID],
    );
    m.emit(OP_TYPE_VOID, &[ty_void]);
    m.emit(OP_TYPE_BOOL, &[ty_bool]);
    m.emit(OP_TYPE_INT, &[ty_uint, 32, 0]);
    m.emit(OP_TYPE_FLOAT, &[ty_float, 32]);
    m.emit(OP_TYPE_VECTOR, &[ty_v3uint, ty_uint, 3]);
    m.emit(
        OP_TYPE_POINTER,
        &[ptr_in_v3uint, STORAGE_CLASS_INPUT, ty_v3uint],
    );
    m.emit(
        OP_TYPE_POINTER,
        &[ptr_cross_float, STORAGE_CLASS_CROSS_WORKGROUP, ty_float],
    );
    m.emit(
        OP_TYPE_POINTER,
        &[ptr_func_uint, STORAGE_CLASS_FUNCTION, ty_uint],
    );
    m.emit(
        OP_TYPE_POINTER,
        &[ptr_func_float, STORAGE_CLASS_FUNCTION, ty_float],
    );

    // 函数类型：13 个参数。
    let fn_ty = m.alloc_id();
    m.emit(
        OP_TYPE_FUNCTION,
        &[
            fn_ty,
            ty_void,
            ptr_cross_float,
            ptr_cross_float,
            ptr_cross_float,
            ptr_cross_float,
            ty_uint,
            ty_uint,
            ty_uint,
            ty_uint,
            ty_uint,
            ty_uint,
            ty_uint,
            ty_uint,
            ty_float,
        ],
    );

    // 常量（必须在 OpFunction 之前定义）。
    let t = Types {
        ty_bool,
        ty_uint,
        ty_float,
        ptr_cross_float,
        c_u0,
        c_u1,
        c_f0,
        c_f1,
        c_neg_inf,
        opencl_ext,
    };

    // Global Input variable。
    m.emit(OP_VARIABLE, &[ptr_in_v3uint, var_gid, STORAGE_CLASS_INPUT]);

    let p_q = m.alloc_id();
    let p_k = m.alloc_id();
    let p_v = m.alloc_id();
    let p_o = m.alloc_id();
    let p_seq_q = m.alloc_id();
    let p_seq_k = m.alloc_id();
    let p_heads = m.alloc_id();
    let p_kv_heads = m.alloc_id();
    let p_head_dim = m.alloc_id();
    let p_group = m.alloc_id();
    let p_offset = m.alloc_id();
    let p_causal = m.alloc_id();
    let p_scale = m.alloc_id();

    let v_sk = m.alloc_id();
    let v_i = m.alloc_id();
    let v_dot = m.alloc_id();
    let v_max = m.alloc_id();
    let v_sum = m.alloc_id();
    let v_ke = m.alloc_id();
    let vars = VarSet {
        sk: v_sk,
        i: v_i,
        dot: v_dot,
        max: v_max,
        sum: v_sum,
        ke: v_ke,
    };

    let label_entry = m.alloc_id();
    let label_body = m.alloc_id();
    let label_merge = m.alloc_id();

    m.emit(OP_FUNCTION, &[ty_void, main_fn, CONTROL_NONE, fn_ty]);
    for (ty, id) in [
        (ptr_cross_float, p_q),
        (ptr_cross_float, p_k),
        (ptr_cross_float, p_v),
        (ptr_cross_float, p_o),
        (ty_uint, p_seq_q),
        (ty_uint, p_seq_k),
        (ty_uint, p_heads),
        (ty_uint, p_kv_heads),
        (ty_uint, p_head_dim),
        (ty_uint, p_group),
        (ty_uint, p_offset),
        (ty_uint, p_causal),
        (ty_float, p_scale),
    ] {
        m.emit(OP_FUNCTION_PARAMETER, &[ty, id]);
    }
    m.emit(OP_LABEL, &[label_entry]);

    // entry 块首条非 label 指令起全部为 Function OpVariable。
    for (ptr_ty, id) in [
        (ptr_func_uint, vars.sk),
        (ptr_func_uint, vars.i),
        (ptr_func_float, vars.dot),
        (ptr_func_float, vars.max),
        (ptr_func_float, vars.sum),
        (ptr_func_uint, vars.ke),
    ] {
        m.emit(OP_VARIABLE, &[ptr_ty, id, STORAGE_CLASS_FUNCTION]);
    }

    // gid = GlobalInvocationId.x
    let gid_vec = m.alloc_id();
    m.emit(OP_LOAD, &[ty_v3uint, gid_vec, var_gid]);
    let gid = m.alloc_id();
    m.emit(OP_COMPOSITE_EXTRACT, &[ty_uint, gid, gid_vec, 0]);

    // 边界：gid < seq_q * num_heads。
    let total = emit_bin(&mut m, OP_I_MUL, ty_uint, p_seq_q, p_heads);
    let cond = emit_bin(&mut m, OP_U_LESS_THAN, ty_bool, gid, total);
    m.emit(OP_SELECTION_MERGE, &[label_merge, CONTROL_NONE]);
    m.emit(OP_BRANCH_CONDITIONAL, &[cond, label_body, label_merge]);

    m.emit(OP_LABEL, &[label_body]);

    let sq = emit_bin(&mut m, OP_U_DIV, ty_uint, gid, p_heads);
    let h = emit_bin(&mut m, OP_U_MOD, ty_uint, gid, p_heads);
    let row_base = emit_bin(&mut m, OP_I_MUL, ty_uint, gid, p_head_dim);
    let kvh = emit_bin(&mut m, OP_U_DIV, ty_uint, h, p_group);
    let kv_head_off = emit_bin(&mut m, OP_I_MUL, ty_uint, kvh, p_head_dim);
    let kv_stride = emit_bin(&mut m, OP_I_MUL, ty_uint, p_kv_heads, p_head_dim);

    // key_end = causal ? (sq + offset + 1) : seq_k。
    m.emit(OP_STORE, &[vars.ke, p_seq_k]);
    let causal_on = emit_bin(&mut m, OP_U_LESS_THAN, ty_bool, t.c_u0, p_causal);
    let lbl_causal = m.alloc_id();
    let lbl_ke_merge = m.alloc_id();
    m.emit(OP_SELECTION_MERGE, &[lbl_ke_merge, CONTROL_NONE]);
    m.emit(
        OP_BRANCH_CONDITIONAL,
        &[causal_on, lbl_causal, lbl_ke_merge],
    );
    m.emit(OP_LABEL, &[lbl_causal]);
    let sq_off = emit_bin(&mut m, OP_I_ADD, ty_uint, sq, p_offset);
    let causal_end = emit_bin(&mut m, OP_I_ADD, ty_uint, sq_off, t.c_u1);
    m.emit(OP_STORE, &[vars.ke, causal_end]);
    m.emit(OP_BRANCH, &[lbl_ke_merge]);
    m.emit(OP_LABEL, &[lbl_ke_merge]);
    let key_end = load_local(&mut m, ty_uint, vars.ke);

    // Pass 1: max score。
    m.emit(OP_STORE, &[vars.max, t.c_neg_inf]);
    let l1 = LoopLabels::alloc(&mut m);
    let sk1 = l1.open(&mut m, &t, vars.sk, key_end);
    let k_row1 = emit_bin(&mut m, OP_I_MUL, ty_uint, sk1, kv_stride);
    let k_off1 = emit_bin(&mut m, OP_I_ADD, ty_uint, k_row1, kv_head_off);
    let dot1 = emit_dot_inner(
        &mut m, &t, vars.i, vars.dot, p_q, p_k, row_base, k_off1, p_head_dim,
    );
    let score1 = emit_bin(&mut m, OP_F_MUL, ty_float, dot1, p_scale);
    let prev_max = load_local(&mut m, ty_float, vars.max);
    let new_max = emit_opencl_ext(&mut m, &t, OPENCL_FMAX, &[prev_max, score1]);
    m.emit(OP_STORE, &[vars.max, new_max]);
    l1.close(&mut m, &t, vars.sk, sk1);
    let max_val = load_local(&mut m, ty_float, vars.max);

    // 清零 O 行。
    let lz = LoopLabels::alloc(&mut m);
    let zi = lz.open(&mut m, &t, vars.i, p_head_dim);
    let z_off = emit_bin(&mut m, OP_I_ADD, ty_uint, row_base, zi);
    store_global_at(&mut m, &t, p_o, z_off, t.c_f0);
    lz.close(&mut m, &t, vars.i, zi);

    // Pass 2: exp(score - max)、sum、加权 V 累加。
    m.emit(OP_STORE, &[vars.sum, t.c_f0]);
    let l2 = LoopLabels::alloc(&mut m);
    let sk2 = l2.open(&mut m, &t, vars.sk, key_end);
    let k_row2 = emit_bin(&mut m, OP_I_MUL, ty_uint, sk2, kv_stride);
    let k_off2 = emit_bin(&mut m, OP_I_ADD, ty_uint, k_row2, kv_head_off);
    let dot2 = emit_dot_inner(
        &mut m, &t, vars.i, vars.dot, p_q, p_k, row_base, k_off2, p_head_dim,
    );
    let score2 = emit_bin(&mut m, OP_F_MUL, ty_float, dot2, p_scale);
    let shifted = emit_bin(&mut m, OP_F_SUB, ty_float, score2, max_val);
    let w = emit_opencl_ext(&mut m, &t, OPENCL_EXP, &[shifted]);
    let prev_sum = load_local(&mut m, ty_float, vars.sum);
    let next_sum = emit_bin(&mut m, OP_F_ADD, ty_float, prev_sum, w);
    m.emit(OP_STORE, &[vars.sum, next_sum]);

    // O[row_base + d] += w * V[k_off2 + d]（行由当前 work-item 独占）。
    let lv = LoopLabels::alloc(&mut m);
    let vd = lv.open(&mut m, &t, vars.i, p_head_dim);
    let o_idx = emit_bin(&mut m, OP_I_ADD, ty_uint, row_base, vd);
    let o_cur = load_global_at(&mut m, &t, p_o, o_idx);
    let v_idx = emit_bin(&mut m, OP_I_ADD, ty_uint, k_off2, vd);
    let vv = load_global_at(&mut m, &t, p_v, v_idx);
    let wv = emit_bin(&mut m, OP_F_MUL, ty_float, w, vv);
    let o_next = emit_bin(&mut m, OP_F_ADD, ty_float, o_cur, wv);
    store_global_at(&mut m, &t, p_o, o_idx, o_next);
    lv.close(&mut m, &t, vars.i, vd);

    l2.close(&mut m, &t, vars.sk, sk2);

    // 归一化：O[row_base + d] /= sum。
    let sum_val = load_local(&mut m, ty_float, vars.sum);
    let inv_sum = emit_bin(&mut m, OP_F_DIV, ty_float, t.c_f1, sum_val);
    let ln = LoopLabels::alloc(&mut m);
    let nd = ln.open(&mut m, &t, vars.i, p_head_dim);
    let n_idx = emit_bin(&mut m, OP_I_ADD, ty_uint, row_base, nd);
    let n_cur = load_global_at(&mut m, &t, p_o, n_idx);
    let n_out = emit_bin(&mut m, OP_F_MUL, ty_float, n_cur, inv_sum);
    store_global_at(&mut m, &t, p_o, n_idx, n_out);
    ln.close(&mut m, &t, vars.i, nd);

    m.emit(OP_BRANCH, &[label_merge]);
    m.emit(OP_LABEL, &[label_merge]);
    m.emit(OP_RETURN, &[]);
    m.emit(OP_FUNCTION_END, &[]);

    m.finalize()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gqa_attention_spirv_stream_and_entry_variables_valid() {
        let words = gqa_attention_spirv();
        assert_eq!(words[0], 0x0723_0203);
        assert!(words[3] > 0);

        let mut cursor = 5usize;
        let mut in_function = false;
        let mut seen_entry_label = false;
        let mut entry_open = false;
        let mut entry_var_count = 0usize;
        let mut function_param_count = 0usize;
        while cursor < words.len() {
            let word_count = (words[cursor] >> 16) as usize;
            let opcode = words[cursor] & 0xffff;
            assert!(word_count >= 1 && cursor + word_count <= words.len());
            if opcode == OP_FUNCTION {
                assert!(!in_function, "nested function");
                in_function = true;
                seen_entry_label = false;
                entry_open = false;
                entry_var_count = 0;
                function_param_count = 0;
            } else if opcode == OP_FUNCTION_PARAMETER {
                assert!(in_function && !seen_entry_label);
                function_param_count += 1;
            } else if opcode == OP_LABEL {
                assert!(in_function);
                entry_open = !seen_entry_label;
                seen_entry_label = true;
            } else if opcode == OP_VARIABLE {
                let storage_class = words[cursor + 3];
                if in_function {
                    assert!(entry_open, "Function OpVariable outside entry block start");
                    assert_eq!(storage_class, STORAGE_CLASS_FUNCTION);
                    entry_var_count += 1;
                } else {
                    assert_eq!(storage_class, STORAGE_CLASS_INPUT);
                }
            } else if opcode == OP_FUNCTION_END {
                assert!(in_function);
                in_function = false;
                entry_open = false;
            } else {
                // 非 OpVariable/label/parameter 指令出现后，entry 变量声明区结束。
                entry_open = false;
            }
            cursor += word_count;
        }
        assert!(!in_function);
        assert_eq!(
            entry_var_count, 6,
            "expected 6 Function OpVariables in entry block"
        );
        assert_eq!(function_param_count, 13);
        assert_eq!(cursor, words.len());
    }
}
