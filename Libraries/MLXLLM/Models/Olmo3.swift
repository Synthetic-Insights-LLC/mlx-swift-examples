//  Olmo3.swift
//  LLM
//
//  Ported 2026-09-20 for Synthetic-Insights-LLC/mlx-swift-examples (branch
//  aria-swift-transformers-bridge), T16 of campaign olmo-si-model-family.
//
//  Source: https://github.com/ml-explore/mlx-swift-lm/blob/main/Libraries/MLXLLM/Models/Olmo3.swift
//  (upstream commit Nov 2025, Anthony DePasquale), itself a port of
//  https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/olmo3.py
//
//  Upstream Olmo3.swift targets the modernized upstream MLXLMCommon. This file is
//  ADAPTED to this fork's older APIs rather than backporting ~975 lines of upstream
//  MLXLMCommon (RoPEApplication / RoPEUtils / CacheConfiguration). The adaptations,
//  each resolving to an existing fork symbol:
//
//  * `applyRotaryPosition(rope,to:offset:)` + `RoPELayer`/`RoPEOffset`/`KVCache.ropeOffset`
//    (absent here) -> this fork's own Olmo2/Qwen3 pattern: an `AnyRoPE` box calling
//    `rope(x, offset: Int)` with `cache?.offset ?? 0`.
//  * `initializeRope(...)` (absent) -> MLXNN `RoPE(dimensions:traditional:base:scale:)`
//    for sliding-attention layers and the fork's existing `YarnRoPE` for full-attention
//    layers (OLMo3 uses yarn rope_scaling on its full-attention layers; default/linear
//    fall back to a scaled `RoPE`, matching this fork's Olmo2).
//  * `makeHybridAttentionKVCache(...)` (absent) -> this fork's `RotatingKVCache`
//    (sliding layers) and `KVCacheSimple` (full layers), honoring
//    `GenerateParameters.maxKVSize` exactly as the fork's
//    `KVCacheDimensionProvider.newCache` does.
//  * single-cache `createAttentionMask(h:cache:KVCache?,windowSize:)` (absent) ->
//    this fork's `createCausalMask(n:offset:windowSize:)` for the sliding mask and the
//    existing array overload `createAttentionMask(h:cache:)` for the full mask.
//  * `filterLMHeadWeights(...)` (absent) -> inlined in `sanitize`.
//
//  OLMo 3 is a HYBRID architecture: most layers use sliding-window attention and every
//  4th uses full attention (`layer_types`). Each layer class is given the mask and the
//  cache built for its own type.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

// MARK: - RoPE boxing

/// Type-erases either a plain MLXNN `RoPE` (default/linear) or the fork's `YarnRoPE`
/// so a layer can hold whichever one its `rope_scaling` requires, behind one offset call.
private enum AnyRoPE {
    case plain(RoPE)
    case yarn(YarnRoPE)

    func callAsFunction(_ x: MLXArray, offset: Int) -> MLXArray {
        switch self {
        case .plain(let rope): return rope(x, offset: offset)
        case .yarn(let rope): return rope(x, offset: offset)
        }
    }
}

// MARK: - Attention

private class Olmo3Attention: Module {
    let nHeads: Int
    let nKVHeads: Int
    let headDim: Int
    let scale: Float

    @ModuleInfo(key: "q_proj") var wq: Linear
    @ModuleInfo(key: "k_proj") var wk: Linear
    @ModuleInfo(key: "v_proj") var wv: Linear
    @ModuleInfo(key: "o_proj") var wo: Linear

    @ModuleInfo(key: "q_norm") var qNorm: RMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: RMSNorm

    let rope: AnyRoPE

    init(_ args: Olmo3Configuration, layerIdx: Int) {
        self.nHeads = args.attentionHeads
        self.nKVHeads = args.kvHeads
        self.headDim = args.resolvedHeadDimensions
        self.scale = pow(Float(headDim), -0.5)

        let dim = args.hiddenSize
        self._wq.wrappedValue = Linear(dim, nHeads * headDim, bias: args.attentionBias)
        self._wk.wrappedValue = Linear(dim, nKVHeads * headDim, bias: args.attentionBias)
        self._wv.wrappedValue = Linear(dim, nKVHeads * headDim, bias: args.attentionBias)
        self._wo.wrappedValue = Linear(nHeads * headDim, dim, bias: args.attentionBias)

        self._qNorm.wrappedValue = RMSNorm(dimensions: nHeads * headDim, eps: args.rmsNormEps)
        self._kNorm.wrappedValue = RMSNorm(dimensions: nKVHeads * headDim, eps: args.rmsNormEps)

        // Sliding-attention layers use a plain RoPE; full-attention layers honor the
        // model's `rope_scaling` (yarn for the published OLMo 3 checkpoints).
        if args.layerTypes[layerIdx] != "full_attention" {
            self.rope = .plain(RoPE(dimensions: headDim, traditional: false, base: args.ropeTheta))
        } else {
            self.rope = Olmo3Attention.makeFullAttentionRoPE(args, headDim: headDim)
        }

        super.init()
    }

    private static func makeFullAttentionRoPE(_ args: Olmo3Configuration, headDim: Int) -> AnyRoPE
    {
        let ropeType: String = {
            if let v = args.ropeScaling?["rope_type"] ?? args.ropeScaling?["type"],
                case .string(let s) = v
            {
                return s
            }
            return "default"
        }()

        switch ropeType {
        case "yarn":
            let factor = args.ropeScaling?["factor"]?.asFloat() ?? 8.0
            let origMax =
                args.ropeScaling?["original_max_position_embeddings"]?.asInt() ?? 8192
            let betaFast = args.ropeScaling?["beta_fast"]?.asFloat() ?? 32.0
            let betaSlow = args.ropeScaling?["beta_slow"]?.asFloat() ?? 1.0
            let mscale = args.ropeScaling?["mscale"]?.asFloat() ?? 1.0
            let mscaleAllDim = args.ropeScaling?["mscale_all_dim"]?.asFloat() ?? 0.0
            return .yarn(
                YarnRoPE(
                    dimensions: headDim,
                    traditional: false,
                    maxPositionEmbeddings: args.maxPositionEmbeddings,
                    base: args.ropeTheta,
                    scalingFactor: factor,
                    originalMaxPositionEmbeddings: origMax,
                    betaFast: betaFast,
                    betaSlow: betaSlow,
                    mscale: mscale,
                    mscaleAllDim: mscaleAllDim
                ))
        case "linear":
            let scale = args.ropeScaling?["factor"]?.asFloat() ?? 1.0
            return .plain(
                RoPE(dimensions: headDim, traditional: false, base: args.ropeTheta, scale: scale))
        default:
            return .plain(RoPE(dimensions: headDim, traditional: false, base: args.ropeTheta))
        }
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
    ) -> MLXArray {
        let (B, L) = (x.dim(0), x.dim(1))

        var queries = qNorm(wq(x))
        var keys = kNorm(wk(x))
        var values = wv(x)

        queries = queries.reshaped(B, L, nHeads, -1).transposed(0, 2, 1, 3)
        keys = keys.reshaped(B, L, nKVHeads, -1).transposed(0, 2, 1, 3)
        values = values.reshaped(B, L, nKVHeads, -1).transposed(0, 2, 1, 3)

        let offset = cache?.offset ?? 0
        queries = rope(queries, offset: offset)
        keys = rope(keys, offset: offset)

        let output = attentionWithCacheUpdate(
            queries: queries,
            keys: keys,
            values: values,
            cache: cache,
            scale: scale,
            mask: mask
        )
        .transposed(0, 2, 1, 3)
        .reshaped(B, L, -1)

        return wo(output)
    }
}

// MARK: - MLP

private class Olmo3MLP: Module, UnaryLayer {
    @ModuleInfo(key: "gate_proj") var gate: Linear
    @ModuleInfo(key: "down_proj") var down: Linear
    @ModuleInfo(key: "up_proj") var up: Linear

    init(_ args: Olmo3Configuration) {
        self._gate.wrappedValue = Linear(args.hiddenSize, args.intermediateSize, bias: false)
        self._down.wrappedValue = Linear(args.intermediateSize, args.hiddenSize, bias: false)
        self._up.wrappedValue = Linear(args.hiddenSize, args.intermediateSize, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        return down(silu(gate(x)) * up(x))
    }
}

// MARK: - Transformer Block

private class Olmo3TransformerBlock: Module {
    @ModuleInfo(key: "self_attn") var attention: Olmo3Attention
    @ModuleInfo(key: "mlp") var mlp: Olmo3MLP

    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm
    @ModuleInfo(key: "post_feedforward_layernorm") var postFeedforwardLayerNorm: RMSNorm

    init(_ args: Olmo3Configuration, layerIdx: Int) {
        self._attention.wrappedValue = Olmo3Attention(args, layerIdx: layerIdx)
        self._mlp.wrappedValue = Olmo3MLP(args)
        self._postAttentionLayerNorm.wrappedValue = RMSNorm(
            dimensions: args.hiddenSize, eps: args.rmsNormEps)
        self._postFeedforwardLayerNorm.wrappedValue = RMSNorm(
            dimensions: args.hiddenSize, eps: args.rmsNormEps)
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
    ) -> MLXArray {
        var r = postAttentionLayerNorm(attention(x, mask: mask, cache: cache))
        let h = x + r
        r = postFeedforwardLayerNorm(mlp(h))
        let out = h + r
        return out
    }
}

// MARK: - Model

public class Olmo3ModelInner: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding

    fileprivate let layers: [Olmo3TransformerBlock]
    fileprivate let norm: RMSNorm
    fileprivate let slidingWindow: Int
    fileprivate let layerTypes: [String]
    fileprivate let swaIdx: Int
    fileprivate let gaIdx: Int

    public init(_ args: Olmo3Configuration) {
        precondition(args.vocabularySize > 0)

        self._embedTokens.wrappedValue = Embedding(
            embeddingCount: args.vocabularySize, dimensions: args.hiddenSize)

        self.layers = (0 ..< args.hiddenLayers).map { i in
            Olmo3TransformerBlock(args, layerIdx: i)
        }
        self.norm = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
        self.slidingWindow = args.slidingWindow
        self.layerTypes = args.layerTypes

        self.swaIdx = args.layerTypes.firstIndex(of: "sliding_attention") ?? 0
        self.gaIdx = args.layerTypes.firstIndex(of: "full_attention") ?? 0
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]? = nil) -> MLXArray {
        var h = embedTokens(inputs)
        let T = h.dim(1)

        // Mask mode, one per attention class. Prefill (T > 1) needs an explicit mask;
        // single-token decode is already causal and needs none.
        let fullMask: MLXFast.ScaledDotProductAttentionMaskMode =
            T > 1
            ? .array(createCausalMask(n: T, offset: cache?[gaIdx].offset ?? 0))
            : .none
        let slidingMask: MLXFast.ScaledDotProductAttentionMaskMode =
            T > 1
            ? .array(
                createCausalMask(
                    n: T, offset: cache?[swaIdx].offset ?? 0, windowSize: slidingWindow))
            : .none

        for (i, layer) in layers.enumerated() {
            let mask = layerTypes[i] == "full_attention" ? fullMask : slidingMask
            h = layer(h, mask: mask, cache: cache?[i])
        }

        return norm(h)
    }
}

public class Olmo3Model: Module, LLMModel {
    public let vocabularySize: Int
    public let kvHeads: [Int]

    public let model: Olmo3ModelInner
    let args: Olmo3Configuration

    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    public init(_ args: Olmo3Configuration) {
        self.vocabularySize = args.vocabularySize
        self.kvHeads = (0 ..< args.hiddenLayers).map { _ in args.kvHeads }
        self.args = args
        self.model = Olmo3ModelInner(args)
        if !args.tieWordEmbeddings {
            self._lmHead.wrappedValue = Linear(args.hiddenSize, args.vocabularySize, bias: false)
        }
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        let out = model(inputs, cache: cache)
        if let lmHead {
            return lmHead(out)
        } else {
            return model.embedTokens.asLinear(out)
        }
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var filtered = weights.filter { !$0.key.contains("self_attn.rotary_emb.inv_freq") }
        // `filterLMHeadWeights`: when embeddings are tied, the checkpoint's separate
        // lm_head is redundant with embed_tokens and must be dropped.
        if args.tieWordEmbeddings {
            filtered = filtered.filter { !$0.key.split(separator: ".").contains("lm_head") }
        }
        return filtered
    }

    /// Hybrid cache: a `RotatingKVCache` for each sliding-attention layer and a
    /// `KVCacheSimple` for each full-attention layer. Honors `GenerateParameters.maxKVSize`
    /// the same way this fork's `KVCacheDimensionProvider.newCache` does.
    public func newCache(parameters: GenerateParameters?) -> [KVCache] {
        let maxKVSize = parameters?.maxKVSize
        return args.layerTypes.map { layerType in
            if layerType == "full_attention" {
                return maxKVSize.map { RotatingKVCache(maxSize: $0, keep: 4) as KVCache }
                    ?? KVCacheSimple()
            } else {
                let window = min(args.slidingWindow, maxKVSize ?? args.slidingWindow)
                return RotatingKVCache(maxSize: window, keep: 4)
            }
        }
    }
}

// MARK: - Configuration

public struct Olmo3Configuration: Codable, Sendable {
    public var hiddenSize: Int
    public var hiddenLayers: Int
    public var intermediateSize: Int
    public var attentionHeads: Int
    public var headDimensions: Int?
    public var rmsNormEps: Float
    public var vocabularySize: Int
    public var kvHeads: Int
    public var maxPositionEmbeddings: Int
    public var slidingWindow: Int
    public var ropeTheta: Float = 10_000
    public var attentionBias: Bool = false
    public var layerTypes: [String]
    public var ropeScaling: [String: StringOrNumber]?
    public var tieWordEmbeddings: Bool = false

    public var resolvedHeadDimensions: Int { headDimensions ?? (hiddenSize / attentionHeads) }

    public init(
        hiddenSize: Int, hiddenLayers: Int, intermediateSize: Int, attentionHeads: Int,
        rmsNormEps: Float, vocabularySize: Int, kvHeads: Int,
        maxPositionEmbeddings: Int = 4096, slidingWindow: Int = 1024,
        ropeTheta: Float = 10_000, attentionBias: Bool = false,
        headDimensions: Int? = nil, layerTypes: [String]? = nil,
        ropeScaling: [String: StringOrNumber]? = nil, tieWordEmbeddings: Bool = false
    ) {
        self.hiddenSize = hiddenSize
        self.hiddenLayers = hiddenLayers
        self.intermediateSize = intermediateSize
        self.attentionHeads = attentionHeads
        self.rmsNormEps = rmsNormEps
        self.vocabularySize = vocabularySize
        self.kvHeads = kvHeads
        self.maxPositionEmbeddings = maxPositionEmbeddings
        self.slidingWindow = slidingWindow
        self.ropeTheta = ropeTheta
        self.attentionBias = attentionBias
        self.headDimensions = headDimensions
        self.layerTypes =
            layerTypes
            ?? (0 ..< hiddenLayers).map { i in
                (i + 1) % 4 == 0 ? "full_attention" : "sliding_attention"
            }
        self.ropeScaling = ropeScaling
        self.tieWordEmbeddings = tieWordEmbeddings
    }

    enum CodingKeys: String, CodingKey {
        case hiddenSize = "hidden_size"
        case hiddenLayers = "num_hidden_layers"
        case intermediateSize = "intermediate_size"
        case attentionHeads = "num_attention_heads"
        case headDimensions = "head_dim"
        case rmsNormEps = "rms_norm_eps"
        case vocabularySize = "vocab_size"
        case kvHeads = "num_key_value_heads"
        case maxPositionEmbeddings = "max_position_embeddings"
        case slidingWindow = "sliding_window"
        case ropeTheta = "rope_theta"
        case attentionBias = "attention_bias"
        case layerTypes = "layer_types"
        case ropeScaling = "rope_scaling"
        case tieWordEmbeddings = "tie_word_embeddings"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)

        hiddenSize = try container.decode(Int.self, forKey: .hiddenSize)
        hiddenLayers = try container.decode(Int.self, forKey: .hiddenLayers)
        intermediateSize = try container.decode(Int.self, forKey: .intermediateSize)
        attentionHeads = try container.decode(Int.self, forKey: .attentionHeads)
        headDimensions = try container.decodeIfPresent(Int.self, forKey: .headDimensions)
        rmsNormEps = try container.decode(Float.self, forKey: .rmsNormEps)
        vocabularySize = try container.decode(Int.self, forKey: .vocabularySize)
        maxPositionEmbeddings = try container.decode(Int.self, forKey: .maxPositionEmbeddings)
        slidingWindow = try container.decode(Int.self, forKey: .slidingWindow)

        let maybeKV = try container.decodeIfPresent(Int.self, forKey: .kvHeads)
        kvHeads = maybeKV ?? attentionHeads

        if let ropeTheta = try container.decodeIfPresent(Float.self, forKey: .ropeTheta) {
            self.ropeTheta = ropeTheta
        }
        if let attentionBias = try container.decodeIfPresent(Bool.self, forKey: .attentionBias) {
            self.attentionBias = attentionBias
        }

        // Decode layer_types, or synthesize the OLMo 3 default (every 4th layer full).
        if let layerTypes = try container.decodeIfPresent([String].self, forKey: .layerTypes) {
            self.layerTypes = layerTypes
        } else {
            self.layerTypes = (0 ..< hiddenLayers).map { i in
                (i + 1) % 4 == 0 ? "full_attention" : "sliding_attention"
            }
        }

        ropeScaling = try container.decodeIfPresent(
            [String: StringOrNumber].self, forKey: .ropeScaling)

        if let tieWordEmbeddings = try container.decodeIfPresent(
            Bool.self, forKey: .tieWordEmbeddings)
        {
            self.tieWordEmbeddings = tieWordEmbeddings
        }
    }
}

// MARK: - LoRA

extension Olmo3Model: LoRAModel {
    public func loraLinearLayers() -> LoRALinearLayers {
        model.layers.map { ($0.attention, ["q_proj", "v_proj"]) }
    }
}
