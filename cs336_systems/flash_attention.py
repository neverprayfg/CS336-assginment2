import torch
import triton
import triton.language as tl
import math

@triton.jit
def flash_attention_kernel(
    Q, K, V, O, L,
    seq_len_q: tl.constexpr,
    seq_len_k: tl.constexpr,
    seq_len_v: tl.constexpr,
    seq_len_o: tl.constexpr,
    d_q: tl.constexpr,
    d_k: tl.constexpr,
    d_v: tl.constexpr,
    d_o: tl.constexpr,
    BLOCK_QO: tl.constexpr,
    BLOCK_KV: tl.constexpr,
    scale: tl.constexpr,
    is_causal: tl.constexpr
):
    batchid = tl.program_id(0)
    pid = tl.program_id(1)

    block_id = pid

    Q_batch = Q + seq_len_q * d_q * batchid + block_id * BLOCK_QO * d_q
    K_batch = K + seq_len_k * d_k * batchid
    V_batch = V + seq_len_v * d_v * batchid
    O_batch = O + seq_len_o * d_o * batchid + block_id * BLOCK_QO * d_o
    L_batch = L + seq_len_q * batchid + block_id * BLOCK_QO
    offset_qrow = tl.arange(0, BLOCK_QO)
    offset_qcol = tl.arange(0, d_q)

    q_ptrs = Q_batch + offset_qrow[:, None] * d_q + offset_qcol[None, :]

    q = tl.load(
        q_ptrs,
        mask=block_id * BLOCK_QO + offset_qrow[:, None] < seq_len_q,
        other=0.0
    )

    acc = tl.zeros((BLOCK_QO, d_v), dtype=tl.float32)

    offset_krow = tl.arange(0, BLOCK_KV)
    offset_kcol = offset_qcol

    offset_vrow = offset_krow
    offset_vcol = tl.arange(0, d_v)

    row_sum = tl.zeros((BLOCK_QO,), dtype=tl.float32)
    row_max = tl.full((BLOCK_QO,), value=-float("inf"), dtype=tl.float32)

    for k0 in range(0, seq_len_k, BLOCK_KV):


        v_ptrs = V_batch + (k0 + offset_vrow[:, None]) * d_v + offset_vcol[None, :]

        k_ptrs = K_batch + (k0 + offset_krow[:, None]) * d_k + offset_kcol[None, :]

        k = tl.load(
            k_ptrs,
            mask=k0 + offset_krow[:, None] < seq_len_k,
            other=0.0
        )

        v = tl.load(
            v_ptrs,
            mask=k0 + offset_vrow[:, None] < seq_len_v,
            other=0.0
        )

        tile = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale

        q_idx = block_id * BLOCK_QO + offset_qrow
        k_idx = k0 + offset_krow

        valid_mask = k_idx[None, :] < seq_len_k

        if is_causal:
            causal_mask = q_idx[:, None] >= k_idx[None, :]
            valid_mask = valid_mask & causal_mask

        tile = tl.where(
            valid_mask,
            tile,
            -float("inf")
        )

        tile_max = tl.maximum(row_max, tl.max(tile, axis=1))

        tile = tile - tile_max[:, None]
        tile = tl.exp2(tile)

        tile_sum = tl.sum(tile, axis=1)

        p = tl.dot(tile.to(v.dtype), v, out_dtype=tl.float32)

        factor = tl.exp2(row_max - tile_max)

        row_max = tile_max
        row_sum = row_sum * factor + tile_sum
        acc = acc * factor[:, None] + p

    acc = acc / row_sum[:, None]
    l = tl.log2(row_sum) + row_max

    offset_l = offset_qrow
    l_ptrs = L_batch + offset_l
    tl.store(
        l_ptrs,
        l,
        mask=block_id * BLOCK_QO + offset_l < seq_len_q
    )

    offset_orow = offset_qrow
    offset_ocol = offset_vcol
    o_ptrs = O_batch + offset_orow[:, None] * d_o + offset_ocol[None, :]
    tl.store(
        o_ptrs,
        acc,
        mask=block_id * BLOCK_QO + offset_orow[:, None] < seq_len_o
    )
    

@triton.jit
def backward_preprocess(
    O, DO, Delta,
    seq_len_o: tl.constexpr,
    d_o: tl.constexpr,
    BLOCK_O: tl.constexpr
):
    batchid = tl.program_id(0)
    pid = tl.program_id(1)
    block_id = pid    

    O_batch = O + seq_len_o * d_o * batchid + block_id * BLOCK_O * d_o
    DO_batch = DO + seq_len_o * d_o * batchid + block_id * BLOCK_O * d_o
    Delta_batch = Delta + seq_len_o * batchid + block_id * BLOCK_O

    offset_orow = tl.arange(0, BLOCK_O)
    offset_ocol = tl.arange(0, d_o)

    o_ptrs = O_batch + offset_orow[:, None] * d_o + offset_ocol[None, :]
    Do_ptrs = DO_batch + offset_orow[:, None] * d_o + offset_ocol[None, :]

    curmask = block_id * BLOCK_O + offset_orow[:, None] < seq_len_o
    o = tl.load(
        o_ptrs,
        mask=curmask,
        other=0.0
    ).to(tl.float32)

    Do = tl.load(
        Do_ptrs,
        mask=curmask,
        other=0.0
    ).to(tl.float32)

    delta = tl.sum(o * Do, axis=1)

    delta_ptrs = Delta_batch + offset_orow
    tl.store(
        delta_ptrs,
        delta,
        mask = block_id * BLOCK_O + offset_orow < seq_len_o
    )


@triton.jit
def flash_attention_backward_kernel_dQ(
    Q, K, V, L, Delta, DQ, DO,
    seq_len_q: tl.constexpr,
    seq_len_k: tl.constexpr,
    seq_len_v: tl.constexpr,
    seq_len_o: tl.constexpr,
    d_q: tl.constexpr,
    d_k: tl.constexpr,
    d_v: tl.constexpr,
    d_o: tl.constexpr,
    BLOCK_QO: tl.constexpr,
    BLOCK_KV: tl.constexpr,
    scale: tl.constexpr,
    backward_scale: tl.constexpr,
    is_causal: tl.constexpr
):
    batchid = tl.program_id(0)
    pid = tl.program_id(1)

    block_id = pid

    Q_batch = Q + seq_len_q * d_q * batchid + block_id * BLOCK_QO * d_q
    K_batch = K + seq_len_k * d_k * batchid
    V_batch = V + seq_len_v * d_v * batchid
    L_batch = L + seq_len_q * batchid + block_id * BLOCK_QO
    Delta_batch = Delta + seq_len_q * batchid + block_id * BLOCK_QO

    DQ_batch = DQ + seq_len_q * d_q * batchid + block_id * BLOCK_QO * d_q   
    DO_batch = DO + seq_len_o * d_o * batchid + block_id * BLOCK_QO * d_o

    offset_qrow = tl.arange(0, BLOCK_QO)
    offset_qcol = tl.arange(0, d_q)
    q_ptrs = Q_batch + offset_qrow[:, None] * d_q + offset_qcol[None, :]
    q = tl.load(
        q_ptrs,
        mask=block_id * BLOCK_QO + offset_qrow[:, None] < seq_len_q,
        other=0.0
    )

    offset_orow = offset_qrow
    offset_ocol = tl.arange(0, d_o)
    Do_ptrs = DO_batch + offset_orow[:, None] * d_o + offset_ocol[None, :]
    Do = tl.load(
        Do_ptrs,
        mask=block_id * BLOCK_QO + offset_orow[:, None] < seq_len_o,
        other=0.0
    )

    offset_delta = offset_orow
    delta_ptrs = Delta_batch + offset_delta
    delta = tl.load(
        delta_ptrs,
        mask=block_id * BLOCK_QO + offset_delta < seq_len_q,
        other=0.0
    )

    offset_l = offset_delta
    l_ptrs = L_batch + offset_l
    l = tl.load(
        l_ptrs,
        mask=block_id * BLOCK_QO + offset_l < seq_len_q,
        other=0.0
    )

    Dq = tl.zeros((BLOCK_QO, d_q), dtype=tl.float32)

    offset_krow = tl.arange(0, BLOCK_KV)
    offset_kcol = offset_qcol
    offset_vrow = offset_krow
    offset_vcol = offset_ocol 


    for k0 in range(0, seq_len_k, BLOCK_KV):

        v_ptrs = V_batch + (k0 + offset_vrow[:, None]) * d_v + offset_vcol[None, :]
        v = tl.load(
            v_ptrs,
            mask=k0 + offset_vrow[:, None] < seq_len_v,
            other=0.0
        )

        Dtile = tl.dot(Do, tl.trans(v), out_dtype=tl.float32)

        k_ptrs = K_batch + (k0 + offset_krow[:, None]) * d_k + offset_kcol[None, :]
    
        k = tl.load(
            k_ptrs,
            mask=k0 + offset_krow[:, None] < seq_len_k,
            other=0.0
        )
    
        tile = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale

        q_idx = block_id * BLOCK_QO + offset_qrow
        k_idx = k0 + offset_krow

        valid_mask = k_idx[None, :] < seq_len_k

        if is_causal:
            causal_mask = q_idx[:, None] >= k_idx[None, :]
            valid_mask = valid_mask & causal_mask

        p = tl.exp2(tile - l[:, None])
        p = tl.where(valid_mask, p, 0.0)

        Dscore = p * (Dtile - delta[:, None])
        Dq += tl.dot(Dscore.to(k.dtype), k, out_dtype=tl.float32) * backward_scale

    Dq_ptrs = DQ_batch + offset_qrow[:, None] * d_q + offset_qcol[None, :]
    tl.store(
        Dq_ptrs,
        Dq,
        mask=block_id * BLOCK_QO + offset_qrow[:, None] < seq_len_q
    )
        

@triton.jit
def flash_attention_backward_kernel_dKV(
    Q, K, V, L, DO, DK, DV, Delta,
    seq_len_q: tl.constexpr,
    seq_len_k: tl.constexpr,
    seq_len_v: tl.constexpr,
    seq_len_o: tl.constexpr,
    d_q: tl.constexpr,
    d_k: tl.constexpr,
    d_v: tl.constexpr,
    d_o: tl.constexpr,
    BLOCK_QO: tl.constexpr,
    BLOCK_KV: tl.constexpr,
    scale: tl.constexpr,
    backward_scale: tl.constexpr,
    is_causal: tl.constexpr
):
    batchid = tl.program_id(0)
    pid = tl.program_id(1)

    block_id = pid

    Q_batch = Q + seq_len_q * d_q * batchid
    K_batch = K + seq_len_k * d_k * batchid + block_id * BLOCK_KV * d_k
    V_batch = V + seq_len_v * d_v * batchid + block_id * BLOCK_KV * d_v
    L_batch = L + seq_len_q * batchid
    Delta_batch = Delta + seq_len_q * batchid

    DO_batch = DO + seq_len_o * d_o * batchid
    DK_batch = DK + seq_len_k * d_k * batchid + block_id * BLOCK_KV * d_k
    DV_batch = DV + seq_len_v * d_v * batchid + block_id * BLOCK_KV * d_v


    offset_krow = tl.arange(0, BLOCK_KV)
    offset_kcol = tl.arange(0, d_k)
    k_ptrs = K_batch + offset_krow[:, None] * d_k + offset_kcol[None, :]
    k = tl.load(
        k_ptrs,
        mask=block_id * BLOCK_KV + offset_krow[:, None] < seq_len_k,
        other=0.0
    )

    offset_vrow = offset_krow
    offset_vcol = tl.arange(0, d_v) 
    v_ptrs = V_batch + offset_vrow[:, None] * d_v + offset_vcol[None, :]
    v = tl.load(
        v_ptrs,
        mask=block_id * BLOCK_KV + offset_vrow[:, None] < seq_len_v,
        other=0.0
    )

    Dk = tl.zeros((BLOCK_KV, d_k), dtype=tl.float32)
    Dv = tl.zeros((BLOCK_KV, d_v), dtype=tl.float32)

    offset_qrow = tl.arange(0, BLOCK_QO)
    offset_qcol = tl.arange(0, d_q)
    offset_orow = offset_qrow
    offset_ocol = tl.arange(0, d_o) 


    for k0 in range(0, seq_len_q, BLOCK_QO):

        q_ptrs = Q_batch + (k0 + offset_qrow[:, None]) * d_q + offset_qcol[None, :]
        q = tl.load(
            q_ptrs,
            mask=k0 + offset_qrow[:, None] < seq_len_q,
            other=0.0
        )

        l_ptrs = L_batch + k0 + offset_qrow
        l = tl.load(
            l_ptrs,
            mask=k0 + offset_qrow < seq_len_q,
            other=0.0
        )
    
        tile = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale

        q_idx = k0 + offset_qrow
        k_idx = block_id * BLOCK_KV + offset_krow

        valid_mask = (q_idx[:, None] < seq_len_q) & (k_idx[None, :] < seq_len_k)

        if is_causal:
            causal_mask = q_idx[:, None] >= k_idx[None, :]
            valid_mask = valid_mask & causal_mask

        p = tl.exp2(tile - l[:, None])
        p = tl.where(valid_mask, p, 0.0)

        delta_ptrs = Delta_batch + k0 + offset_orow
        delta = tl.load(
            delta_ptrs,
            mask=k0 + offset_orow < seq_len_o,
            other=0.0
        )

        Do_ptrs = DO_batch + (k0 + offset_orow[:, None]) * d_o + offset_ocol[None, :]
        Do = tl.load(
            Do_ptrs,
            mask=k0 + offset_orow[:, None] < seq_len_o,
            other=0.0
        )

        Dtile = tl.dot(Do, tl.trans(v), out_dtype=tl.float32)
        Dscore = p * (Dtile - delta[:, None])

        Dk += tl.dot(tl.trans(Dscore).to(q.dtype), q, out_dtype=tl.float32) * backward_scale
        Dv += tl.dot(tl.trans(p).to(Do.dtype), Do, out_dtype=tl.float32)

    Dk_ptrs = DK_batch + offset_krow[:, None] * d_k + offset_kcol[None, :]
    Dv_ptrs = DV_batch + offset_vrow[:, None] * d_v + offset_vcol[None, :]

    tl.store(
        Dk_ptrs,
        Dk,
        mask=block_id * BLOCK_KV + offset_krow[:, None] < seq_len_k
    )

    tl.store(
        Dv_ptrs,
        Dv,
        mask=block_id * BLOCK_KV + offset_vrow[:, None] < seq_len_v
    )


class FlashAttentionPytorch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, Q, K, V, is_causal=False):
        d = Q.shape[-1]
        S = Q @ K.transpose(-1, -2) / math.sqrt(d)
        if is_causal:
            q_idx = torch.arange(Q.shape[-2], device=Q.device)
            k_idx = torch.arange(K.shape[-2], device=K.device)
            S = S.masked_fill(q_idx[..., None] < k_idx, float("-inf"))
        P = torch.softmax(S, dim=-1)
        O = P @ V
        L = torch.logsumexp(S, dim=-1)
        ctx.save_for_backward(Q, K, V, O, L)
        ctx.is_causal = is_causal
        return O

    @staticmethod
    def backward(ctx, DO):
        Q, K, V, O, L = ctx.saved_tensors
        d = Q.shape[-1]
        S = Q @ K.transpose(-1, -2) / math.sqrt(d)
        if ctx.is_causal:
            q_idx = torch.arange(Q.shape[-2], device=Q.device)
            k_idx = torch.arange(K.shape[-2], device=K.device)
            S = S.masked_fill(q_idx[..., None] < k_idx, float("-inf"))
        P = torch.exp(S - L[..., None])
        DV = P.transpose(-1, -2) @ DO
        DS = P * (DO @ V.transpose(-1, -2) - (O * DO).sum(dim=-1, keepdim=True))
        DQ = DS @ K / math.sqrt(d)
        DK = DS.transpose(-1, -2) @ Q / math.sqrt(d)
        return DQ, DK, DV, None


class FlashAttentionTriton(torch.autograd.Function):
    @staticmethod
    def forward(ctx, Q, K, V, is_causal=False):
        Q, K, V = Q.contiguous(), K.contiguous(), V.contiguous()
        shape = Q.shape
        batch = math.prod(shape[:-2])
        Qf = Q.reshape(batch, shape[-2], shape[-1])
        Kf = K.reshape(batch, K.shape[-2], K.shape[-1])
        Vf = V.reshape(batch, V.shape[-2], V.shape[-1])
        O = torch.empty((*shape[:-2], shape[-2], V.shape[-1]), device=Q.device, dtype=Q.dtype)
        L = torch.empty((*shape[:-2], shape[-2]), device=Q.device, dtype=torch.float32)
        Of = O.reshape(batch, shape[-2], V.shape[-1])
        Lf = L.reshape(batch, shape[-2])
        block_qo, block_kv = 16, 32
        scale = math.log2(math.e) / math.sqrt(shape[-1])
        grid = (batch, triton.cdiv(shape[-2], block_qo))
        flash_attention_kernel[grid](
            Qf, Kf, Vf, Of, Lf,
            shape[-2], K.shape[-2], V.shape[-2], O.shape[-2],
            shape[-1], K.shape[-1], V.shape[-1], O.shape[-1],
            block_qo, block_kv, scale, is_causal,
        )
        ctx.save_for_backward(Q, K, V, O, L)
        ctx.is_causal = is_causal
        return O

    @staticmethod
    def backward(ctx, DO):
        Q, K, V, O, L = ctx.saved_tensors
        DO = DO.contiguous()
        shape = Q.shape
        batch = math.prod(shape[:-2])
        Qf = Q.reshape(batch, shape[-2], shape[-1])
        Kf = K.reshape(batch, K.shape[-2], K.shape[-1])
        Vf = V.reshape(batch, V.shape[-2], V.shape[-1])
        Of = O.reshape(batch, O.shape[-2], O.shape[-1])
        DOf = DO.reshape(batch, DO.shape[-2], DO.shape[-1])
        Lf = L.reshape(batch, shape[-2]).contiguous()
        DQ = torch.empty_like(Q)
        DK = torch.empty_like(K)
        DV = torch.empty_like(V)
        Delta = torch.empty((*shape[:-2], shape[-2]), device=Q.device, dtype=torch.float32)
        DQf = DQ.reshape(batch, shape[-2], shape[-1])
        DKf = DK.reshape(batch, K.shape[-2], K.shape[-1])
        DVf = DV.reshape(batch, V.shape[-2], V.shape[-1])
        Deltaf = Delta.reshape(batch, shape[-2])
        block_qo, block_kv = 16, 32
        scale = math.log2(math.e) / math.sqrt(shape[-1])
        backward_scale = 1 / math.sqrt(shape[-1])
        grid_q = (batch, triton.cdiv(shape[-2], block_qo))
        grid_k = (batch, triton.cdiv(K.shape[-2], block_kv))
        backward_preprocess[grid_q](Of, DOf, Deltaf, O.shape[-2], O.shape[-1], block_qo)
        flash_attention_backward_kernel_dQ[grid_q](
            Qf, Kf, Vf, Lf, Deltaf, DQf, DOf,
            shape[-2], K.shape[-2], V.shape[-2], O.shape[-2],
            shape[-1], K.shape[-1], V.shape[-1], O.shape[-1],
            block_qo, block_kv, scale, backward_scale, ctx.is_causal,
        )
        flash_attention_backward_kernel_dKV[grid_k](
            Qf, Kf, Vf, Lf, DOf, DKf, DVf, Deltaf,
            shape[-2], K.shape[-2], V.shape[-2], O.shape[-2],
            shape[-1], K.shape[-1], V.shape[-1], O.shape[-1],
            block_qo, block_kv, scale, backward_scale, ctx.is_causal,
        )
        return DQ, DK, DV, None




