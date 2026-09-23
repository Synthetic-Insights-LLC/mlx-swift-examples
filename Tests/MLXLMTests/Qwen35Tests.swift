//
//  Qwen35Tests.swift
//  Factory + config decode for the Qwen3.5 Gated DeltaNet port.
//  Fails against aria-2 because qwen3_5 is not registered there.
//

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import XCTest

public class Qwen35Tests: XCTestCase {

    private let published4B = """
        {
          "model_type": "qwen3_5",
          "text_config": {
            "attention_bias": false,
            "full_attention_interval": 4,
            "head_dim": 256,
            "hidden_size": 2560,
            "intermediate_size": 9216,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_value_head_dim": 128,
            "max_position_embeddings": 262144,
            "model_type": "qwen3_5_text",
            "num_attention_heads": 16,
            "num_hidden_layers": 32,
            "num_key_value_heads": 4,
            "rms_norm_eps": 1e-06,
            "tie_word_embeddings": true,
            "vocab_size": 248320,
            "rope_parameters": {
              "rope_type": "default",
              "rope_theta": 10000000,
              "partial_rotary_factor": 0.25
            }
          }
        }
        """

    func testConfigurationDecodesPublished4BShape() throws {
        let cfg = try JSONDecoder().decode(
            Qwen35Configuration.self, from: Data(published4B.utf8))
        XCTAssertEqual(cfg.modelType, "qwen3_5")
        XCTAssertEqual(cfg.textConfig.hiddenSize, 2560)
        XCTAssertEqual(cfg.textConfig.hiddenLayers, 32)
        XCTAssertEqual(cfg.textConfig.headDim, 256)
        XCTAssertEqual(cfg.textConfig.fullAttentionInterval, 4)
        XCTAssertEqual(cfg.textConfig.linearNumValueHeads, 32)
        XCTAssertEqual(cfg.textConfig.vocabularySize, 248320)
        XCTAssertTrue(cfg.textConfig.tieWordEmbeddings)
        XCTAssertEqual(cfg.textConfig.ropeTheta, 10_000_000)
        XCTAssertEqual(cfg.textConfig.partialRotaryFactor, 0.25)
    }

    func testFactoryRegistersQwen35() throws {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwen35-config-\(UUID().uuidString).json")
        try Data(tiny.utf8).write(to: url)
        defer { try? FileManager.default.removeItem(at: url) }
        let model = try LLMTypeRegistry.shared.createModel(
            configuration: url, modelType: "qwen3_5")
        XCTAssertTrue(type(of: model) == Qwen35Model.self, "factory must yield Qwen35Model")
        XCTAssertThrowsError(
            try LLMTypeRegistry.shared.createModel(
                configuration: url, modelType: "no_such_type")
        )
    }

    func testSanitizeDropsVisionAndRemapsLanguageKeys() {
        let cfg = try! JSONDecoder().decode(
            Qwen35Configuration.self, from: Data(tiny.utf8))
        let model = Qwen35Model(cfg)
        let weights: [String: MLXArray] = [
            "language_model.model.embed_tokens.weight": MLXArray.zeros([8, 4]),
            "vision_tower.blocks.0.attn.proj.weight": MLXArray.zeros([4, 4]),
            "lm_head.weight": MLXArray.zeros([8, 4]),
        ]
        let out = model.sanitize(weights: weights)
        XCTAssertNil(out["vision_tower.blocks.0.attn.proj.weight"])
        XCTAssertNil(out["lm_head.weight"])
        XCTAssertNotNil(out["language_model.model.embed_tokens.weight"])
    }

    private let tiny = """
        {
          "model_type": "qwen3_5",
          "text_config": {
            "hidden_size": 64,
            "num_hidden_layers": 4,
            "intermediate_size": 128,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "linear_num_value_heads": 4,
            "linear_num_key_heads": 2,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "linear_conv_kernel_dim": 4,
            "full_attention_interval": 4,
            "vocab_size": 128,
            "rms_norm_eps": 1e-5,
            "tie_word_embeddings": true,
            "rope_parameters": {
              "rope_type": "default",
              "rope_theta": 10000,
              "partial_rotary_factor": 0.25
            }
          }
        }
        """

    func testNewCacheHybridMambaThenAttention() throws {
        let cfg = try JSONDecoder().decode(Qwen35Configuration.self, from: Data(tiny.utf8))
        let model = Qwen35Model(cfg)
        let cache = model.newCache(parameters: nil)
        XCTAssertEqual(cache.count, 4)
        XCTAssertTrue(cache[0] is MambaCache)
        XCTAssertTrue(cache[1] is MambaCache)
        XCTAssertTrue(cache[2] is MambaCache)
        XCTAssertFalse(cache[3] is MambaCache)

        let input = MLXArray([1, 2, 3, 4])[.newAxis, .ellipsis]
        let out = model.callAsFunction(input, cache: cache)
        XCTAssertEqual(out.shape, [1, 4, 128])
        let step = model.callAsFunction(MLXArray([5])[.newAxis, .ellipsis], cache: cache)
        XCTAssertEqual(step.shape, [1, 1, 128])
    }
}
