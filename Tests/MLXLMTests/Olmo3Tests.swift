//  Olmo3Tests.swift
//  Regression tests for the OLMo 3 port (T16, campaign olmo-si-model-family).
//  These fail against the pre-port tree because `Olmo3Configuration`/`Olmo3Model`
//  and the `olmo3` factory registration do not exist there (R298: the gate can fail).

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import XCTest

public class Olmo3Tests: XCTestCase {

    private func tinyConfig(hiddenLayers: Int = 4, tie: Bool = false) -> Olmo3Configuration {
        Olmo3Configuration(
            hiddenSize: 64, hiddenLayers: hiddenLayers, intermediateSize: 128,
            attentionHeads: 4, rmsNormEps: 1e-5, vocabularySize: 128, kvHeads: 2,
            maxPositionEmbeddings: 2048, slidingWindow: 8, ropeTheta: 500_000,
            tieWordEmbeddings: tie)
    }

    /// The published OLMo 3 config decodes: yarn rope_scaling, layer_types, sliding_window.
    func testConfigurationDecodesPublishedShape() throws {
        let json = """
            {
              "model_type": "olmo3",
              "hidden_size": 4096, "num_hidden_layers": 32, "intermediate_size": 11008,
              "num_attention_heads": 32, "num_key_value_heads": 32,
              "rms_norm_eps": 1e-06, "vocab_size": 100278,
              "max_position_embeddings": 65536, "sliding_window": 4096,
              "rope_theta": 500000, "attention_bias": false, "tie_word_embeddings": false,
              "rope_scaling": {"rope_type": "yarn", "factor": 8.0, "beta_fast": 32,
                               "beta_slow": 1, "original_max_position_embeddings": 8192},
              "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention",
                              "full_attention"]
            }
            """
        let cfg = try JSONDecoder().decode(Olmo3Configuration.self, from: Data(json.utf8))
        XCTAssertEqual(cfg.slidingWindow, 4096)
        XCTAssertEqual(cfg.layerTypes.count, 4)
        XCTAssertEqual(cfg.layerTypes[3], "full_attention")
        XCTAssertEqual(cfg.ropeTheta, 500_000)
        XCTAssertFalse(cfg.tieWordEmbeddings)
    }

    /// A tiny hybrid model produces logits of the right shape with NO cache (prefill path).
    func testForwardShapeNoCache() {
        let model = Olmo3Model(tinyConfig())
        let input = MLXArray([1, 2, 3, 4, 5])[.newAxis, .ellipsis]
        let out = model.callAsFunction(input, cache: nil)
        XCTAssertEqual(out.shape, [1, 5, 128])
    }

    /// newCache builds a hybrid stack: RotatingKVCache on sliding layers, plain on full layers.
    func testNewCacheHybrid() {
        let model = Olmo3Model(tinyConfig())
        let cache = model.newCache(parameters: nil)
        XCTAssertEqual(cache.count, 4)
        // default layerTypes: layers 0,1,2 sliding, 3 full
        XCTAssertTrue(cache[0] is RotatingKVCache)
        XCTAssertTrue(cache[1] is RotatingKVCache)
        XCTAssertTrue(cache[2] is RotatingKVCache)
        XCTAssertFalse(cache[3] is RotatingKVCache)
        XCTAssertEqual(cache[0].maxSize, 8)  // slidingWindow
    }

    /// A forward pass WITH the hybrid cache must not crash and must keep logit shape.
    /// This exercises the sliding-window mask + rotating cache offset path end to end.
    func testForwardWithHybridCache() {
        let model = Olmo3Model(tinyConfig())
        let cache = model.newCache(parameters: nil)
        let input = MLXArray([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])[.newAxis, .ellipsis]
        let out = model.callAsFunction(input, cache: cache)
        XCTAssertEqual(out.shape, [1, 10, 128])
        // a second (decode-style) step advances the rotating cache offset
        let step = model.callAsFunction(MLXArray([11])[.newAxis, .ellipsis], cache: cache)
        XCTAssertEqual(step.shape, [1, 1, 128])
    }

    /// Tied embeddings drop a redundant lm_head from the weights (sanitize).
    func testSanitizeDropsLMHeadWhenTied() {
        let model = Olmo3Model(tinyConfig(tie: true))
        let weights: [String: MLXArray] = [
            "model.embed_tokens.weight": MLXArray.zeros([128, 64]),
            "lm_head.weight": MLXArray.zeros([128, 64]),
            "model.layers.0.self_attn.rotary_emb.inv_freq": MLXArray.zeros([4]),
        ]
        let out = model.sanitize(weights: weights)
        XCTAssertNil(out["lm_head.weight"])
        XCTAssertNil(out["model.layers.0.self_attn.rotary_emb.inv_freq"])
        XCTAssertNotNil(out["model.embed_tokens.weight"])
    }

    /// The factory resolves `olmo3` to an Olmo3Model (registration).
    func testFactoryRegistersOlmo3() throws {
        let json = """
            {
              "model_type": "olmo3",
              "hidden_size": 64, "num_hidden_layers": 4, "intermediate_size": 128,
              "num_attention_heads": 4, "num_key_value_heads": 2,
              "rms_norm_eps": 1e-5, "vocab_size": 128,
              "max_position_embeddings": 2048, "sliding_window": 8
            }
            """
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("olmo3-config-\(UUID().uuidString).json")
        try Data(json.utf8).write(to: url)
        defer { try? FileManager.default.removeItem(at: url) }
        let model = try LLMTypeRegistry.shared.createModel(configuration: url, modelType: "olmo3")
        XCTAssertTrue(type(of: model) == Olmo3Model.self, "factory must yield Olmo3Model")
        // and an unknown type still throws (the factory did not silently succeed)
        XCTAssertThrowsError(
            try LLMTypeRegistry.shared.createModel(configuration: url, modelType: "no_such_type")
        )
    }
}
