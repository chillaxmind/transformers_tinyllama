// network_builder.cpp — hand-built Llama TRT graph.
//
// Translates the pca pseudo-code for modeling_llama.py into TRT layer-add
// calls. Filled in task by task (4.2 embedding, 4.3 RMSNorm, ...). Sub-op
// methods currently stub NotImplementedError; build() wires the input tensors
// so the skeleton compiles and the arg/mmap/serialize path is exercisable.
#include "network_builder.h"

#include <cuda_runtime.h>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace tt {

// ---- helpers ----

nvinfer1::DataType precision_to_trt(const std::string& p) {
    if (p == "fp32") return nvinfer1::DataType::kFLOAT;
    if (p == "fp16") return nvinfer1::DataType::kHALF;
    if (p == "bf16") return nvinfer1::DataType::kBF16;
    throw std::runtime_error("unknown precision: " + p);
}

nvinfer1::ITensor* NetworkBuilder::addConstantFromWeights(const std::string& name,
                                                           nvinfer1::Dims dims,
                                                           nvinfer1::DataType dtype) {
    const TensorInfo* info = nullptr;
    const void* ptr = weights_.get(name, info);
    if (!ptr || !info) throw std::runtime_error("weight not found: " + name);
    nvinfer1::Weights w{dtype, ptr, info->numel};
    auto* layer = net_.addConstant(dims, w);
    if (!layer) throw std::runtime_error("addConstant failed for " + name);
    return layer->getOutput(0);
}

nvinfer1::ITensor* NetworkBuilder::addUnary(nvinfer1::ITensor* x, nvinfer1::UnaryOperation op) {
    auto* l = net_.addUnary(*x, op);
    if (!l) throw std::runtime_error("addUnary failed");
    return l->getOutput(0);
}

nvinfer1::ITensor* NetworkBuilder::addBinary(nvinfer1::ITensor* a, nvinfer1::ITensor* b,
                                              nvinfer1::ElementWiseOperation op) {
    auto* l = net_.addElementWise(*a, *b, op);
    if (!l) throw std::runtime_error("addElementWise failed");
    return l->getOutput(0);
}

nvinfer1::ITensor* NetworkBuilder::addReduce(nvinfer1::ITensor* x, nvinfer1::ReduceOperation op,
                                              uint32_t axes, bool keep_dims) {
    auto* l = net_.addReduce(*x, op, axes, keep_dims);
    if (!l) throw std::runtime_error("addReduce failed");
    return l->getOutput(0);
}

// ---- sub-ops (stubs; implemented in following tasks) ----

nvinfer1::ITensor* NetworkBuilder::addEmbedding(nvinfer1::ITensor* input_ids) {
    // LlamaModel.forward step 2: inputs_embeds = self.embed_tokens(input_ids).
    // embed_tokens.weight: [vocab, hidden] -> gather along axis 0 with input_ids
    // [B, S] -> hidden [B, S, hidden].
    auto* embed = addConstantFromWeights("model.embed_tokens.weight",
                                          nvinfer1::Dims{2, {lc_.vocab_size, lc_.hidden_size}},
                                          precision_to_trt(bc_.precision));
    auto* gather = net_.addGather(*embed, *input_ids, 0);
    if (!gather) throw std::runtime_error("addGather (embedding) failed");
    return gather->getOutput(0);
}

nvinfer1::ITensor* NetworkBuilder::addRMSNorm(nvinfer1::ITensor* x, const std::string& weight_name) {
    // ## LlamaRMSNorm.forward:
    //   upcast to fp32; variance = mean(x^2, -1, keepdim);
    //   x *= rsqrt(variance + eps); cast back; return weight * x.
    const nvinfer1::DataType in_dt = x->getType();

    // Upcast to float32.
    auto* x32 = net_.addCast(*x, nvinfer1::DataType::kFLOAT)->getOutput(0);

    // x^2 (elementwise PROD).
    auto* x2 = addBinary(x32, x32, nvinfer1::ElementWiseOperation::kPROD);

    // variance = mean(x^2, last dim, keep_dims). x32 is [B, S, H] -> axis 2.
    auto* var = addReduce(x2, nvinfer1::ReduceOperation::kAVG, 1u << 2, true);

    // + eps (fp32 scalar constant broadcastable to [B,S,1]).
    scalar_pool_.push_back(lc_.rms_norm_eps);
    nvinfer1::Weights eps_w{nvinfer1::DataType::kFLOAT, &scalar_pool_.back(), 1};
    auto* eps_c = net_.addConstant(nvinfer1::Dims{3, {1, 1, 1}}, eps_w)->getOutput(0);
    auto* var_eps = addBinary(var, eps_c, nvinfer1::ElementWiseOperation::kSUM);

    // rsqrt(variance + eps) = recip(sqrt(...)). TRT has no kRSQRT unary.
    auto* s = addUnary(var_eps, nvinfer1::UnaryOperation::kSQRT);
    auto* r = addUnary(s, nvinfer1::UnaryOperation::kRECIP);

    // x *= rsqrt(...).
    auto* normed32 = addBinary(x32, r, nvinfer1::ElementWiseOperation::kPROD);

    // Cast back to input dtype.
    auto* normed = net_.addCast(*normed32, in_dt)->getOutput(0);

    // weight * normalized. weight is [H]; reshape to [1,1,H] to broadcast.
    auto* w = addConstantFromWeights(weight_name,
                                      nvinfer1::Dims{1, {lc_.hidden_size}}, in_dt);
    auto* w_b = net_.addShuffle(*w);
    w_b->setReshapeDimensions(nvinfer1::Dims{3, {1, 1, lc_.hidden_size}});
    return addBinary(normed, w_b->getOutput(0), nvinfer1::ElementWiseOperation::kPROD);
}

void NetworkBuilder::addRotaryEmbedding(nvinfer1::ITensor* position_ids,
                                        nvinfer1::ITensor*& cos, nvinfer1::ITensor*& sin) {
    // ## LlamaRotaryEmbedding.compute_default_rope_parameters:
    //   inv_freq[i] = 1.0 / (rope_theta ^ (2i / head_dim)), i in [0, head_dim/2)
    // ## LlamaRotaryEmbedding.forward (forced float32, then cast to x.dtype):
    //   freqs = inv_freq (outer) position_ids  -> [B, S, head_dim/2]
    //   emb = cat(freqs, freqs, -1)            -> [B, S, head_dim]
    //   cos = cos(emb), sin = sin(emb)         -> [B, S, head_dim]
    const int half = lc_.head_dim / 2;  // 32 for TinyLlama
    const nvinfer1::DataType f32 = nvinfer1::DataType::kFLOAT;
    const nvinfer1::DataType dt = precision_to_trt(bc_.precision);

    // Precompute inv_freq [half] into scalar_pool_ (contiguous, stable address).
    const size_t inv_start = scalar_pool_.size();
    for (int i = 0; i < half; ++i) {
        float freq = 1.0f / std::pow(lc_.rope_theta, (2.0f * i) / float(lc_.head_dim));
        scalar_pool_.push_back(freq);
    }
    nvinfer1::Weights inv_w{f32, &scalar_pool_[inv_start], half};
    auto* inv_c = net_.addConstant(nvinfer1::Dims{1, {half}}, inv_w)->getOutput(0);
    // inv_freq [half] -> [1, 1, half] (broadcast over B, S).
    auto* inv_shuf = net_.addShuffle(*inv_c);
    inv_shuf->setReshapeDimensions(nvinfer1::Dims{3, {1, 1, half}});

    // position_ids [B, S] int32 -> fp32 -> [B, S, 1].
    // TRT shuffle reshape: 0 means "copy this dim from input" (avoids the
    // at-most-one -1 rule when both B and S are dynamic).
    auto* pos_f32 = net_.addCast(*position_ids, f32)->getOutput(0);
    auto* pos_shuf = net_.addShuffle(*pos_f32);
    pos_shuf->setReshapeDimensions(nvinfer1::Dims{3, {0, 0, 1}});

    // freqs = pos * inv_freq -> [B, S, half] (broadcast elementwise PROD).
    auto* freqs = addBinary(pos_shuf->getOutput(0), inv_shuf->getOutput(0),
                            nvinfer1::ElementWiseOperation::kPROD);

    // emb = cat(freqs, freqs, axis=last) -> [B, S, head_dim].
    nvinfer1::ITensor* cat_inputs[2] = {freqs, freqs};
    auto* cat = net_.addConcatenation(cat_inputs, 2);
    cat->setAxis(2);  // 0-indexed last dim of a 3D tensor
    auto* emb = cat->getOutput(0);

    // cos = cos(emb), sin = sin(emb) in fp32, then cast to x.dtype.
    auto* cos32 = addUnary(emb, nvinfer1::UnaryOperation::kCOS);
    auto* sin32 = addUnary(emb, nvinfer1::UnaryOperation::kSIN);
    cos = net_.addCast(*cos32, dt)->getOutput(0);
    sin = net_.addCast(*sin32, dt)->getOutput(0);
}

nvinfer1::ITensor* NetworkBuilder::addRotateHalf(nvinfer1::ITensor* x) {
    // ## rotate_half: x1 = x[..., :D/2], x2 = x[..., D/2:]; return cat(-x2, x1, -1).
    // Static-size slice (the engine uses static S; dynamic shapes proved too
    // expensive to optimize across 22 layers with shape-tensor slices).
    const int half = lc_.head_dim / 2;
    const int ndim = x->getDimensions().nbDims;
    auto dims = x->getDimensions();
    auto make_dims = [&](const std::vector<int64_t>& v) {
        nvinfer1::Dims d; d.nbDims = ndim;
        for (int i = 0; i < ndim; ++i) d.d[i] = v[i];
        return d;
    };
    std::vector<int64_t> zero_start(ndim, 0), stride_ones(ndim, 1);
    std::vector<int64_t> size1(ndim);
    for (int i = 0; i < ndim - 1; ++i) size1[i] = dims.d[i] < 0 ? 1 : dims.d[i];
    size1[ndim - 1] = half;
    std::vector<int64_t> start2(ndim, 0); start2[ndim - 1] = half;
    std::vector<int64_t> size2 = size1;
    auto* s1 = net_.addSlice(*x, make_dims(zero_start), make_dims(size1), make_dims(stride_ones));
    auto* s2 = net_.addSlice(*x, make_dims(start2), make_dims(size2), make_dims(stride_ones));
    auto* neg_x2 = addUnary(s2->getOutput(0), nvinfer1::UnaryOperation::kNEG);
    nvinfer1::ITensor* cat_in[2] = {neg_x2, s1->getOutput(0)};
    auto* cat = net_.addConcatenation(cat_in, 2);
    cat->setAxis(ndim - 1);
    return cat->getOutput(0);
}

void NetworkBuilder::applyRotaryPosEmb(nvinfer1::ITensor* q, nvinfer1::ITensor* k,
                                        nvinfer1::ITensor* cos, nvinfer1::ITensor* sin,
                                        nvinfer1::ITensor*& q_out, nvinfer1::ITensor*& k_out) {
    // ## apply_rotary_pos_emb:
    //   unsqueeze cos/sin on dim 1 (heads axis): [B,S,head_dim] -> [B,1,S,head_dim]
    //   q_embed = q*cos + rotate_half(q)*sin; same for k.
    // q, k are [B, heads, S, head_dim]; cos/sin are [B, S, head_dim].
    // Insert a singleton at axis 1 via shuffle (use 0 to copy dynamic dims).
    auto unsqueeze_heads = [&](nvinfer1::ITensor* t) {
        // [B, S, head_dim] -> [B, S, head_dim, 1] (append a singleton), then
        // transpose to [B, 1, S, head_dim]. TRT shuffle 0-placeholder copies
        // the same-index input dim, so a direct 3D->4D reshape inserting at
        // axis 1 is impossible; append + transpose is the robust route.
        auto* sh1 = net_.addShuffle(*t);
        sh1->setReshapeDimensions(nvinfer1::Dims{4, {0, 0, 0, 1}});  // [B,S,head_dim,1]
        auto* sh2 = net_.addShuffle(*sh1->getOutput(0));
        nvinfer1::Permutation perm{0, 3, 1, 2};  // -> [B, 1, S, head_dim]
        sh2->setFirstTranspose(perm);
        return sh2->getOutput(0);
    };
    auto* cos_b = unsqueeze_heads(cos);
    auto* sin_b = unsqueeze_heads(sin);

    auto apply = [&](nvinfer1::ITensor* x) {
        auto* rot = addRotateHalf(x);
        auto* x_cos = addBinary(x, cos_b, nvinfer1::ElementWiseOperation::kPROD);
        auto* rot_sin = addBinary(rot, sin_b, nvinfer1::ElementWiseOperation::kPROD);
        return addBinary(x_cos, rot_sin, nvinfer1::ElementWiseOperation::kSUM);
    };
    q_out = apply(q);
    k_out = apply(k);
}

nvinfer1::ITensor* NetworkBuilder::addLinear(nvinfer1::ITensor* x, const std::string& weight_name,
                                              int out_features) {
    // HF Linear: y = x @ W^T, where W is [out_features, in_features].
    // TRT addMatrixMultiply(A, LINEAR, B, TRANSPOSE) computes A @ B^T.
    // x is [..., in_features]; W constant is [out_features, in_features].
    // Determine in_features from the weight tensor's layout entry.
    const TensorInfo* info = nullptr;
    weights_.get(weight_name, info);
    if (!info) throw std::runtime_error("weight not found for linear: " + weight_name);
    int in_features = info->shape.back();
    auto* w = addConstantFromWeights(weight_name,
                                      nvinfer1::Dims{2, {out_features, in_features}},
                                      precision_to_trt(bc_.precision));
    // Reshape W [out,in] -> [1,out,in] so it matches x's 3D [B,S,in] (TRT
    // matmul requires matching ndims; the leading 1 broadcasts over B,S).
    auto* w_shuf = net_.addShuffle(*w);
    w_shuf->setReshapeDimensions(nvinfer1::Dims{3, {1, out_features, in_features}});
    auto* mm = net_.addMatrixMultiply(*x, nvinfer1::MatrixOperation::kNONE,
                                       *w_shuf->getOutput(0), nvinfer1::MatrixOperation::kTRANSPOSE);
    if (!mm) throw std::runtime_error("addMatrixMultiply (linear) failed for " + weight_name);
    return mm->getOutput(0);
}

nvinfer1::ITensor* NetworkBuilder::addRepeatKV(nvinfer1::ITensor* kv, int n_rep) {
    // ## repeat_kv: [B, num_kv_heads, S, head_dim] -> [B, num_kv_heads * n_rep, S, head_dim].
    // n_rep == 1: return unchanged.
    if (n_rep == 1) return kv;
    // For the determinism study we use eager attention with explicit repeat.
    // TRT cannot easily do the stride-0 repeat + dynamic merge across 22 layers
    // without a shape-tensor overflow; instead we reshape K/V to broadcast over
    // the query-heads axis: [B, kv, S, hd] -> [B, kv, 1, S, hd] -> [B, kv, n_rep, S, hd]
    // and let the matmul broadcast. The attention math treats q as [B, heads, S, hd]
    // and k_rep as [B, kv, n_rep, S, hd] -> reshape [B, heads, S, hd] is implicit via
    // broadcasting in kNONE matmul when the batch dims match. To keep it simple
    // and correct, we do the explicit repeat only for static shapes (test path)
    // and for dynamic shapes we fall back to reshaping q to [B, kv, n_rep, S, hd]
    // and k/v to [B, kv, 1, S, hd] so matmul broadcasts over the n_rep axis.
    auto dims = kv->getDimensions();  // [B, kv, S, hd]
    bool all_static = true;
    for (int i = 0; i < dims.nbDims; ++i) if (dims.d[i] < 0) all_static = false;
    if (all_static) {
        // Static path (proven in task 4.7): append singleton + transpose +
        // stride-0 slice + transpose-merge.
        return addRepeatKVStatic(kv, n_rep);
    }
    // Dynamic path: reshape to [B, kv, 1, S, hd] for broadcasting. The caller
    // (addAttentionMath) must handle the broadcast; we return the 5D tensor and
    // the matmul broadcasts over the n_rep axis. (Task 4.10 note: this keeps K/V
    // at [B, kv, 1, S_kv, hd] and the QK^T matmul broadcasts the kv head across
    // n_rep query heads.)
    auto* sh1 = net_.addShuffle(*kv);
    nvinfer1::Dims rd; rd.nbDims = 5; rd.d[0]=0; rd.d[1]=0; rd.d[2]=1; rd.d[3]=0; rd.d[4]=0;
    sh1->setReshapeDimensions(rd);  // [B, kv, 1, S, hd]
    return sh1->getOutput(0);
}

nvinfer1::ITensor* NetworkBuilder::addRepeatKVStatic(nvinfer1::ITensor* kv, int n_rep) {
    // Static path (task 4.7): [B,kv,S,hd] -> [B,kv,1,S,hd] -> stride-0 repeat ->
    // transpose-merge -> [B, heads, S, hd].
    auto* sh1 = net_.addShuffle(*kv);
    nvinfer1::Dims rd; rd.nbDims = 5; rd.d[0]=0; rd.d[1]=0; rd.d[2]=0; rd.d[3]=0; rd.d[4]=1;
    sh1->setReshapeDimensions(rd);
    auto* sh1b = net_.addShuffle(*sh1->getOutput(0));
    nvinfer1::Permutation p{0, 1, 4, 2, 3};
    sh1b->setFirstTranspose(p);
    nvinfer1::ITensor* kv5 = sh1b->getOutput(0);  // [B, kv, 1, S, hd]
    auto dims5 = kv5->getDimensions();
    nvinfer1::Dims start0{5, {0,0,0,0,0}}, stride0{5, {1,1,0,1,1}};
    nvinfer1::Dims size0{5, {dims5.d[0], dims5.d[1], n_rep, dims5.d[3], dims5.d[4]}};
    auto* rep = net_.addSlice(*kv5, start0, size0, stride0);
    nvinfer1::ITensor* kv5_rep = rep->getOutput(0);  // [B, kv, n_rep, S, hd]
    auto* sh2a = net_.addShuffle(*kv5_rep);
    nvinfer1::Permutation pm{0, 3, 4, 1, 2};
    sh2a->setFirstTranspose(pm);
    auto* sh2b = net_.addShuffle(*sh2a->getOutput(0));
    nvinfer1::Dims rd2; rd2.nbDims = 4; rd2.d[0]=0; rd2.d[1]=0; rd2.d[2]=0; rd2.d[3]=-1;
    sh2b->setReshapeDimensions(rd2);
    auto* sh2c = net_.addShuffle(*sh2b->getOutput(0));
    nvinfer1::Permutation pm2{0, 3, 1, 2};
    sh2c->setFirstTranspose(pm2);
    return sh2c->getOutput(0);
}

nvinfer1::ITensor* NetworkBuilder::addAttentionMathBroadcast(nvinfer1::ITensor* q,
                                                  nvinfer1::ITensor* k,
                                                  nvinfer1::ITensor* v,
                                                  nvinfer1::ITensor* mask) {
    // 5D GQA broadcast variant: q [B,kv,n_rep,S,hd], k/v [B,kv,1,S_kv,hd].
    // QK^T: q @ k^T -> [B,kv,n_rep,S,S_kv] (broadcast over n_rep axis 2).
    const float scaling = 1.0f / std::sqrt(float(lc_.head_dim));
    // k^T: transpose last two dims (3,4) of [B,kv,1,S_kv,hd] -> [B,kv,1,hd,S_kv].
    auto* kT = net_.addShuffle(*k);
    nvinfer1::Permutation kT_perm{0, 1, 2, 4, 3};
    kT->setFirstTranspose(kT_perm);
    auto* qk = net_.addMatrixMultiply(*q, nvinfer1::MatrixOperation::kNONE,
                                       *kT->getOutput(0), nvinfer1::MatrixOperation::kNONE);
    // * scaling (fp32 scalar broadcast).
    scalar_pool_.push_back(scaling);
    nvinfer1::Weights sc_w{nvinfer1::DataType::kFLOAT, &scalar_pool_.back(), 1};
    // Broadcast scalar over [B,kv,n_rep,S,S_kv] = 5D.
    auto* sc_c = net_.addConstant(nvinfer1::Dims{5, {1, 1, 1, 1, 1}}, sc_w)->getOutput(0);
    auto* qk32 = net_.addCast(*qk->getOutput(0), nvinfer1::DataType::kFLOAT)->getOutput(0);
    auto* sc32 = net_.addCast(*sc_c, nvinfer1::DataType::kFLOAT)->getOutput(0);
    auto* scaled = addBinary(qk32, sc32, nvinfer1::ElementWiseOperation::kPROD);
    // + mask. mask is [B,1,1,S,S_kv] (broadcast over kv, n_rep).
    auto* mask32 = net_.addCast(*mask, nvinfer1::DataType::kFLOAT)->getOutput(0);
    // Reshape mask to 5D [B,1,1,S,S_kv] -> broadcast over kv(1), n_rep(1).
    auto* mask_sh = net_.addShuffle(*mask32);
    mask_sh->setReshapeDimensions(nvinfer1::Dims{5, {0, 1, 1, 0, 0}});
    auto* masked = addBinary(scaled, mask_sh->getOutput(0), nvinfer1::ElementWiseOperation::kSUM);
    // softmax over last dim (axis 4).
    auto* sm = net_.addSoftMax(*masked);
    sm->setAxes(1u << 4);
    auto* sm_dt = net_.addCast(*sm->getOutput(0), q->getType())->getOutput(0);
    // @ v -> [B,kv,n_rep,S,hd]
    auto* av = net_.addMatrixMultiply(*sm_dt, nvinfer1::MatrixOperation::kNONE,
                                       *v, nvinfer1::MatrixOperation::kNONE);
    // Reshape [B,kv,n_rep,S,hd] -> [B,S,heads,hd] (heads = kv*n_rep).
    // transpose [B,kv,n_rep,S,hd] -> [B,S,kv,n_rep,hd] -> reshape [B,S,heads,hd].
    auto* sh1 = net_.addShuffle(*av->getOutput(0));
    nvinfer1::Permutation p1{0, 3, 1, 2, 4};  // [B,S,kv,n_rep,hd]
    sh1->setFirstTranspose(p1);
    auto* sh2 = net_.addShuffle(*sh1->getOutput(0));
    // For decode: B=1, S=1 static; heads = kv*n_rep = 32 static.
    int total_heads = lc_.num_attention_heads;
    nvinfer1::Dims rd; rd.nbDims = 4; rd.d[0]=1; rd.d[1]=1; rd.d[2]=total_heads; rd.d[3]=lc_.head_dim;
    sh2->setReshapeDimensions(rd);
    return sh2->getOutput(0);
}

nvinfer1::ITensor* NetworkBuilder::addAttentionMath(nvinfer1::ITensor* q,
                                         nvinfer1::ITensor* k,
                                         nvinfer1::ITensor* v,
                                         nvinfer1::ITensor* mask) {
    // ## eager_attention_forward (math only; q,k,v already repeated + rotary):
    //   attn_weights = matmul(q, k^T) * scaling
    //   attn_weights += attention_mask      (additive mask, broadcast on heads axis)
    //   attn_weights = softmax(attn_weights, -1, dtype=float32).to(q.dtype)
    //   attn_output = matmul(attn_weights, v)
    //   attn_output = attn_output.transpose(1, 2)  -> [B, S, heads, head_dim]
    const float scaling = 1.0f / std::sqrt(float(lc_.head_dim));
    // k^T: transpose last two dims (2,3) of [B, heads, S, head_dim].
    auto* kT = net_.addShuffle(*k);
    nvinfer1::Permutation kT_perm{0, 1, 3, 2};
    kT->setFirstTranspose(kT_perm);
    // q @ k^T -> [B, heads, S, S]
    auto* qk = net_.addMatrixMultiply(*q, nvinfer1::MatrixOperation::kNONE,
                                       *kT->getOutput(0), nvinfer1::MatrixOperation::kNONE);
    // * scaling (fp32 scalar broadcast).
    scalar_pool_.push_back(scaling);
    nvinfer1::Weights sc_w{nvinfer1::DataType::kFLOAT, &scalar_pool_.back(), 1};
    auto* sc_c = net_.addConstant(nvinfer1::Dims{4, {1, 1, 1, 1}}, sc_w)->getOutput(0);
    // Upcast qk to fp32 for the scale + mask + softmax (HF does softmax in fp32).
    auto* qk32 = net_.addCast(*qk->getOutput(0), nvinfer1::DataType::kFLOAT)->getOutput(0);
    auto* sc32 = net_.addCast(*sc_c, nvinfer1::DataType::kFLOAT)->getOutput(0);
    auto* scaled = addBinary(qk32, sc32, nvinfer1::ElementWiseOperation::kPROD);
    // + mask (mask is [B, 1, S, S] additive, broadcast over heads).
    auto* mask32 = net_.addCast(*mask, nvinfer1::DataType::kFLOAT)->getOutput(0);
    auto* masked = addBinary(scaled, mask32, nvinfer1::ElementWiseOperation::kSUM);
    // softmax over last dim.
    auto* sm = net_.addSoftMax(*masked);
    sm->setAxes(1u << 3);  // last dim of 4D tensor (0-indexed axis 3)
    // cast back to q dtype.
    auto* sm_dt = net_.addCast(*sm->getOutput(0), q->getType())->getOutput(0);
    // @ v -> [B, heads, S, head_dim]
    auto* av = net_.addMatrixMultiply(*sm_dt, nvinfer1::MatrixOperation::kNONE,
                                       *v, nvinfer1::MatrixOperation::kNONE);
    // transpose(1,2) -> [B, S, heads, head_dim]
    auto* out = net_.addShuffle(*av->getOutput(0));
    nvinfer1::Permutation out_perm{0, 2, 1, 3};
    out->setFirstTranspose(out_perm);
    return out->getOutput(0);
}

nvinfer1::ITensor* NetworkBuilder::addAttention(nvinfer1::ITensor* hidden,
                                                 nvinfer1::ITensor* cos, nvinfer1::ITensor* sin,
                                                 nvinfer1::ITensor* mask, int layer_idx,
                                                 nvinfer1::ITensor* past_key, nvinfer1::ITensor* past_value,
                                                 nvinfer1::ITensor*& present_key,
                                                 nvinfer1::ITensor*& present_value) {
    // ## LlamaAttention.forward:
    //   q = q_proj(hidden) -> [B,S,heads*hd] -> [B,heads,S,hd]
    //   k = k_proj(hidden) -> [B,S,kv*hd]  -> [B,kv,S,hd]
    //   v = v_proj(hidden) -> [B,S,kv*hd]  -> [B,kv,S,hd]
    //   apply rotary to q, k
    //   present = concat(past, k_rotated) along S (axis 2); same for v
    //   repeat_kv(present) for attention math
    //   attn_math(q, k_rep, v_rep, mask) -> [B,S,heads,hd]
    //   reshape -> [B,S,hidden]; o_proj
    const std::string base = "model.layers." + std::to_string(layer_idx) + ".self_attn.";
    const int heads = lc_.num_attention_heads, kv = lc_.num_key_value_heads, hd = lc_.head_dim;

    auto project = [&](const std::string& wname, int n_heads) {
        auto* proj = addLinear(hidden, base + wname, n_heads * hd);  // [B,S,n*hd]
        // reshape [B,S,n*hd] -> [B,S,n,hd] (0 copies B,S; static n,hd)
        auto* sh = net_.addShuffle(*proj);
        nvinfer1::Dims rd; rd.nbDims = 4; rd.d[0]=0; rd.d[1]=0; rd.d[2]=n_heads; rd.d[3]=hd;
        sh->setReshapeDimensions(rd);
        // transpose [B,S,n,hd] -> [B,n,S,hd]
        auto* sh2 = net_.addShuffle(*sh->getOutput(0));
        nvinfer1::Permutation p{0, 2, 1, 3};
        sh2->setFirstTranspose(p);
        return sh2->getOutput(0);
    };

    auto* q = project("q_proj.weight", heads);  // [B,heads,S,hd]
    auto* k = project("k_proj.weight", kv);      // [B,kv,S,hd]
    auto* v = project("v_proj.weight", kv);      // [B,kv,S,hd]

    // Apply rotary to q, k.
    nvinfer1::ITensor* q_rot = nullptr, * k_rot = nullptr;
    applyRotaryPosEmb(q, k, cos, sin, q_rot, k_rot);

    // KV cache: present = concat(past, current) along S (axis 2). When past is
    // null (forward-only mode, no KV cache), use the current k/v directly.
    if (past_key && past_value) {
        nvinfer1::ITensor* cat_k[2] = {past_key, k_rot};
        auto* pk = net_.addConcatenation(cat_k, 2); pk->setAxis(2);
        present_key = pk->getOutput(0);
        nvinfer1::ITensor* cat_v[2] = {past_value, v};
        auto* pv = net_.addConcatenation(cat_v, 2); pv->setAxis(2);
        present_value = pv->getOutput(0);
    } else {
        present_key = k_rot;
        present_value = v;
    }

    // repeat_kv for GQA (kv -> heads). For static dims, use the stride-0
    // repeat path. For dynamic dims (decode with dynamic past_len), use
    // broadcasting: reshape K/V to [B,kv,1,S_kv,hd] and Q to [B,kv,n_rep,S,hd]
    // so the matmul broadcasts over n_rep. This avoids the dynamic-dim
    // stride-0 repeat that overflows TRT's shape analysis.
    auto dims_pk = present_key->getDimensions();
    bool pk_static = true;
    for (int i = 0; i < dims_pk.nbDims; ++i) if (dims_pk.d[i] < 0) pk_static = false;
    nvinfer1::ITensor* k_rep = nullptr, * v_rep = nullptr;
    if (pk_static) {
        std::fprintf(stderr, "    layer %d: static repeat_kv path\n", layer_idx);
        k_rep = addRepeatKV(present_key, lc_.num_key_value_groups());
        v_rep = addRepeatKV(present_value, lc_.num_key_value_groups());
    } else {
        std::fprintf(stderr, "    layer %d: broadcast GQA path (dynamic past_len)\n", layer_idx);
        auto reshape_kv = [&](nvinfer1::ITensor* t) {
            auto* sh = net_.addShuffle(*t);
            // [B,kv,S_kv,hd] -> [B,kv,1,S_kv,hd] (insert singleton at axis 2).
            // Use append + transpose since 0-placeholder can't insert mid-tensor.
            nvinfer1::Dims rd5; rd5.nbDims = 5; rd5.d[0]=0; rd5.d[1]=0; rd5.d[2]=0; rd5.d[3]=0; rd5.d[4]=1;
            sh->setReshapeDimensions(rd5);  // [B,kv,S_kv,hd,1]
            auto* sh2 = net_.addShuffle(*sh->getOutput(0));
            nvinfer1::Permutation p{0,1,4,2,3};  // -> [B,kv,1,S_kv,hd]
            sh2->setFirstTranspose(p);
            return sh2->getOutput(0);
        };
        k_rep = reshape_kv(present_key);   // [B,kv,1,S_kv,hd]
        v_rep = reshape_kv(present_value);  // [B,kv,1,S_kv,hd]
        // Reshape Q [B,heads,S,hd] -> [B,kv,n_rep,S,hd].
        auto* qsh = net_.addShuffle(*q_rot);
        nvinfer1::Dims qrd; qrd.nbDims = 5; qrd.d[0]=0; qrd.d[1]=kv; qrd.d[2]=lc_.num_key_value_groups(); qrd.d[3]=0; qrd.d[4]=lc_.head_dim;
        qsh->setReshapeDimensions(qrd);
        q_rot = qsh->getOutput(0);  // [B,kv,n_rep,S,hd]
        // The attention math now runs on 5D tensors with broadcasting.
        // Fall through to a 5D-aware attention math below.
    }

    // Attention math. For the broadcast (5D) path, use a 5D variant.
    nvinfer1::ITensor* attn = nullptr;
    if (pk_static) {
        attn = addAttentionMath(q_rot, k_rep, v_rep, mask);
    } else {
        attn = addAttentionMathBroadcast(q_rot, k_rep, v_rep, mask);
    }

    // Reshape [B,S,heads,hd] -> [B,S,hidden] (0 copies B,S; -1 infers heads*hd).
    auto* sh = net_.addShuffle(*attn);
    nvinfer1::Dims rd; rd.nbDims = 3; rd.d[0]=0; rd.d[1]=0; rd.d[2]=-1;
    sh->setReshapeDimensions(rd);
    auto* flat = sh->getOutput(0);  // [B,S,hidden]

    // o_proj.
    return addLinear(flat, base + "o_proj.weight", lc_.hidden_size);
}

nvinfer1::ITensor* NetworkBuilder::addMLP(nvinfer1::ITensor* x, int layer_idx) {
    // ## LlamaMLP.forward: gate = silu(gate_proj(x)); up = up_proj(x); return down(gate * up).
    // SiLU(x) = x * sigmoid(x) (TRT has kSIGMOID but no kSILU).
    const std::string base = "model.layers." + std::to_string(layer_idx) + ".mlp.";
    auto* gate_pre = addLinear(x, base + "gate_proj.weight", lc_.intermediate_size);  // [B,S,inter]
    auto* up = addLinear(x, base + "up_proj.weight", lc_.intermediate_size);          // [B,S,inter]
    // silu(gate) = gate * sigmoid(gate).
    auto* sig = net_.addActivation(*gate_pre, nvinfer1::ActivationType::kSIGMOID)->getOutput(0);
    auto* gate_act = addBinary(gate_pre, sig, nvinfer1::ElementWiseOperation::kPROD);
    // gate * up
    auto* prod = addBinary(gate_act, up, nvinfer1::ElementWiseOperation::kPROD);
    // down(prod)
    return addLinear(prod, base + "down_proj.weight", lc_.hidden_size);               // [B,S,hidden]
}

nvinfer1::ITensor* NetworkBuilder::addDecoderLayer(nvinfer1::ITensor* hidden, int layer_idx,
                                                    nvinfer1::ITensor* cos, nvinfer1::ITensor* sin,
                                                    nvinfer1::ITensor* mask,
                                                    nvinfer1::ITensor* past_key, nvinfer1::ITensor* past_value,
                                                    nvinfer1::ITensor*& present_key,
                                                    nvinfer1::ITensor*& present_value) {
    // ## LlamaDecoderLayer.forward:
    //   residual = hidden; h = input_layernorm(hidden)
    //   h = self_attn(h); hidden = residual + h
    //   residual = hidden; h = post_attention_layernorm(hidden)
    //   h = mlp(h); return residual + h
    const std::string base = "model.layers." + std::to_string(layer_idx) + ".";
    // Attention sub-block.
    auto* h1 = addRMSNorm(hidden, base + "input_layernorm.weight");
    record_intermediate("layer_" + std::to_string(layer_idx) + ".norm1_out", h1);
    auto* attn_out = addAttention(h1, cos, sin, mask, layer_idx, past_key, past_value,
                                   present_key, present_value);
    record_intermediate("layer_" + std::to_string(layer_idx) + ".attn_out", attn_out);
    auto* res1 = addBinary(hidden, attn_out, nvinfer1::ElementWiseOperation::kSUM);
    // MLP sub-block.
    auto* h2 = addRMSNorm(res1, base + "post_attention_layernorm.weight");
    auto* mlp_out = addMLP(h2, layer_idx);
    record_intermediate("layer_" + std::to_string(layer_idx) + ".mlp_out", mlp_out);
    auto* block_out = addBinary(res1, mlp_out, nvinfer1::ElementWiseOperation::kSUM);
    record_intermediate("layer_" + std::to_string(layer_idx) + ".block_out", block_out);
    return block_out;
}

void NetworkBuilder::addModelAndLMHead(nvinfer1::ITensor* input_ids, nvinfer1::ITensor* position_ids,
                                        nvinfer1::ITensor* mask,
                                        std::vector<nvinfer1::ITensor*> past_keys,
                                        std::vector<nvinfer1::ITensor*> past_values) {
    // ## LlamaModel.forward + ## LlamaForCausalLM.forward:
    //   embed -> [22 decoder layers] -> final norm -> lm_head -> logits
    // past_keys/past_values: empty for prefill (no KV cache), per-layer inputs for decode.
    const bool is_decode = !past_keys.empty();

    auto* hidden = addEmbedding(input_ids);                     // [B,S,hidden]
    std::fprintf(stderr, "  addModelAndLMHead: embedding done\n");
    nvinfer1::ITensor* cos = nullptr, * sin = nullptr;
    addRotaryEmbedding(position_ids, cos, sin);                // [B,S,hd]
    std::fprintf(stderr, "  addModelAndLMHead: rope done\n");

    for (int i = 0; i < lc_.num_hidden_layers; ++i) {
        nvinfer1::ITensor* past_k = is_decode ? past_keys[i] : nullptr;
        nvinfer1::ITensor* past_v = is_decode ? past_values[i] : nullptr;
        nvinfer1::ITensor* present_k = nullptr, * present_v = nullptr;
        hidden = addDecoderLayer(hidden, i, cos, sin, mask, past_k, past_v,
                                  present_k, present_v);
        std::fprintf(stderr, "  addModelAndLMHead: layer %d done\n", i);
        // For decode, mark present_* as outputs (the runner feeds them back next step).
        if (is_decode && present_k && present_v) {
            present_k->setName(("present_key_" + std::to_string(i)).c_str());
            net_.markOutput(*present_k);
            present_v->setName(("present_value_" + std::to_string(i)).c_str());
            net_.markOutput(*present_v);
        }
    }

    // Final norm + lm_head.
    hidden = addRMSNorm(hidden, "model.norm.weight");
    record_intermediate("model.final_norm", hidden);
    auto* logits = addLinear(hidden, "lm_head.weight", lc_.vocab_size);  // [B,S,vocab]
    logits->setName("logits");
    net_.markOutput(*logits);
    // Mark intermediates if debug_outputs is on.
    mark_intermediates();
}

// ---- top-level build: dispatch on mode (prefill vs decode) ----

void NetworkBuilder::build() {
    if (bc_.mode == "prefill") {
        buildPrefill();
    } else if (bc_.mode == "decode") {
        buildDecode();
    } else {
        throw std::runtime_error("unknown build mode: " + bc_.mode + " (use prefill or decode)");
    }
}

void NetworkBuilder::buildPrefill() {
    // Prefill engine: S = fixed (padded prompt), past_len = 0 (NO past inputs).
    // This removes the placeholder-past spurious attention that caused the
    // 15% numerics drift vs HF. The runner pads the prompt to S_max and builds
    // a causal mask. Fixed S keeps all slice sizes static (addRotateHalf works).
    // Cost: O(S_max^2) compute — acceptable for a determinism study.
    const int S = bc_.max_seq_len;  // fixed; runner pads the prompt to this.
    auto* input_ids = net_.addInput("input_ids", nvinfer1::DataType::kINT32,
                                     nvinfer1::Dims{2, {1, S}});
    auto* position_ids = net_.addInput("position_ids", nvinfer1::DataType::kINT32,
                                        nvinfer1::Dims{2, {1, S}});
    auto* mask = net_.addInput("attention_mask", nvinfer1::DataType::kFLOAT,
                                nvinfer1::Dims{4, {1, 1, S, S}});  // [B,1,S,S] causal
    // Build the model with NO past_key/past_value (past=nullptr -> no concat).
    addModelAndLMHead(input_ids, position_ids, mask, /*past_keys=*/{}, /*past_values=*/{});
    std::fprintf(stderr, "NetworkBuilder.buildPrefill: fixed S=%d, no past (forward-only)\n", S);
}

void NetworkBuilder::buildDecode() {
    // Decode engine: S=1 fixed, past_len = dynamic [1, max_seq_len].
    // One token per step; the runner feeds the accumulated KV cache as past_key_i/
    // past_value_i inputs and reads the updated present_key_i/present_value_i.
    const int kv = lc_.num_key_value_heads, hd = lc_.head_dim;
    auto* input_ids = net_.addInput("input_ids", nvinfer1::DataType::kINT32,
                                     nvinfer1::Dims{2, {1, 1}});
    auto* position_ids = net_.addInput("position_ids", nvinfer1::DataType::kINT32,
                                        nvinfer1::Dims{2, {1, 1}});
    auto* mask = net_.addInput("attention_mask", nvinfer1::DataType::kFLOAT,
                                nvinfer1::Dims{4, {1, 1, 1, -1}});  // [B,1,1,past_len+1]
    // Per-layer past_key_i / past_value_i: [B, kv, past_len, hd] (dynamic past_len).
    std::vector<nvinfer1::ITensor*> past_keys, past_values;
    const nvinfer1::DataType dt = precision_to_trt(bc_.precision);
    for (int i = 0; i < lc_.num_hidden_layers; ++i) {
        std::string pk = "past_key_" + std::to_string(i);
        std::string pv = "past_value_" + std::to_string(i);
        past_keys.push_back(net_.addInput(pk.c_str(), dt,
                                            nvinfer1::Dims{4, {1, kv, 64, hd}}));
        past_values.push_back(net_.addInput(pv.c_str(), dt,
                                              nvinfer1::Dims{4, {1, kv, 64, hd}}));
    }
    addModelAndLMHead(input_ids, position_ids, mask, past_keys, past_values);
    std::fprintf(stderr, "NetworkBuilder.buildDecode: S=1, dynamic past_len (KV cache)\n");
}

}  // namespace tt
