package handler

import (
	"github.com/Wei-Shaw/sub2api/internal/service"
	"go.uber.org/zap"
)

const openAIResponsesCacheObservationEvent = "openai.cache_observation"

// logOpenAIResponsesCacheObservation emits one safe, request-scoped cache
// observation after a successful Responses forward. The caller-provided logger
// already carries request_id, client_request_id, user_id, api_key_id, group_id,
// model, stream, path, and method. Never add request/response bodies or
// credentials here.
func logOpenAIResponsesCacheObservation(
	log *zap.Logger,
	result *service.OpenAIForwardResult,
	platform string,
	accountID int64,
	switchCount int,
	latencyMs int64,
) {
	if log == nil || result == nil {
		return
	}

	usage := result.Usage
	inputTokens := usage.InputTokens
	cachedTokens := usage.CacheReadInputTokens
	cacheCreationTokens := usage.CacheCreationInputTokens

	usageInconsistent := inputTokens < 0 || cachedTokens < 0 || cacheCreationTokens < 0 ||
		cachedTokens > inputTokens || cacheCreationTokens > inputTokens
	if !usageInconsistent {
		usageInconsistent = cacheCreationTokens > inputTokens-cachedTokens
	}
	normalizedInput := max(inputTokens, 0)
	normalizedCached := min(max(cachedTokens, 0), normalizedInput)
	uncachedTokens := normalizedInput - normalizedCached
	cacheHitRatio := 0.0
	if normalizedInput > 0 {
		cacheHitRatio = float64(normalizedCached) / float64(normalizedInput)
	}
	usageAvailable := inputTokens != 0 || usage.OutputTokens != 0 || cachedTokens != 0 || cacheCreationTokens != 0

	log.Info(openAIResponsesCacheObservationEvent,
		zap.String("platform", platform),
		zap.Int64("account_id", accountID),
		zap.String("upstream_model", result.UpstreamModel),
		zap.String("upstream_request_id", result.RequestID),
		zap.Int("input_tokens", inputTokens),
		zap.Int("output_tokens", usage.OutputTokens),
		zap.Int("cached_tokens", cachedTokens),
		zap.Int("cache_creation_tokens", cacheCreationTokens),
		zap.Int("uncached_tokens", uncachedTokens),
		zap.Float64("cache_hit_ratio", cacheHitRatio),
		zap.Int64("latency_ms", max(latencyMs, int64(0))),
		zap.Int64("upstream_duration_ms", max(result.Duration.Milliseconds(), int64(0))),
		zap.Int("switch_count", max(switchCount, 0)),
		zap.Bool("usage_available", usageAvailable),
		zap.Bool("usage_inconsistent", usageInconsistent),
	)
}
