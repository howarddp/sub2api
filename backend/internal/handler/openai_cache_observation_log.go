package handler

import (
	"github.com/Wei-Shaw/sub2api/internal/service"
	"go.uber.org/zap"
)

const openAIResponsesCacheObservationEvent = "openai.cache_observation"

type openAIResponsesCacheObservationContext struct {
	Platform           string
	AccountID          int64
	AccountName        string
	AccountType        string
	SwitchCount        int
	SameAccountRetries int
	LatencyMs          int64
	InboundEndpoint    string
	UpstreamEndpoint   string
	UpstreamTransport  string
	Passthrough        bool
	SessionSource      string
	SessionHash        string
}

// logOpenAIResponsesCacheObservation emits one safe, request-scoped cache
// observation after a successful Responses forward. The caller-provided logger
// already carries request_id, client_request_id, user_id, api_key_id, group_id,
// model, stream, path, and method. Never add request/response bodies or
// credentials here.
func logOpenAIResponsesCacheObservation(
	log *zap.Logger,
	result *service.OpenAIForwardResult,
	ctx openAIResponsesCacheObservationContext,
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
	cacheReadState := usage.CacheReadInputTokensState
	if cacheReadState == "" {
		cacheReadState = service.OpenAICacheTokenStateUnknown
	}
	cacheCreationState := usage.CacheCreationInputTokensState
	if cacheCreationState == "" {
		cacheCreationState = service.OpenAICacheTokenStateUnknown
	}
	forward := result.CacheObservation
	inputRelation := forward.InputRelation
	if inputRelation == "" {
		inputRelation = service.OpenAICacheInputRelationUnknown
	}

	log.Info(openAIResponsesCacheObservationEvent,
		zap.String("platform", ctx.Platform),
		zap.Int64("account_id", ctx.AccountID),
		zap.String("account_name", ctx.AccountName),
		zap.String("account_type", ctx.AccountType),
		zap.String("inbound_endpoint", ctx.InboundEndpoint),
		zap.String("upstream_endpoint", ctx.UpstreamEndpoint),
		zap.String("upstream_transport", ctx.UpstreamTransport),
		zap.Bool("passthrough", ctx.Passthrough),
		zap.String("session_source", ctx.SessionSource),
		zap.String("session_hash_sha256", ctx.SessionHash),
		zap.String("upstream_model", result.UpstreamModel),
		zap.String("upstream_response_model", result.UpstreamResponseModel),
		zap.Bool("upstream_response_model_conflict", result.UpstreamResponseModelConflict),
		zap.String("upstream_request_id", result.RequestID),
		zap.String("upstream_response_id_sha256", service.HashOpenAICacheObservationValue(result.ResponseID)),
		zap.Int("input_tokens", inputTokens),
		zap.Int("output_tokens", usage.OutputTokens),
		zap.Int("cached_tokens", cachedTokens),
		zap.Int("cache_creation_tokens", cacheCreationTokens),
		zap.String("cached_tokens_state", string(cacheReadState)),
		zap.String("cache_creation_tokens_state", string(cacheCreationState)),
		zap.Int("uncached_tokens", uncachedTokens),
		zap.Float64("cache_hit_ratio", cacheHitRatio),
		zap.Int64("latency_ms", max(ctx.LatencyMs, int64(0))),
		zap.Int64("upstream_duration_ms", max(result.Duration.Milliseconds(), int64(0))),
		zap.Int("switch_count", max(ctx.SwitchCount, 0)),
		zap.Int("same_account_retry_count", max(ctx.SameAccountRetries, 0)),
		zap.Bool("usage_available", usageAvailable),
		zap.Bool("usage_inconsistent", usageInconsistent),
		zap.Bool("forward_observation_available", forward.Available),
		zap.Bool("prompt_cache_key_present", forward.PromptCacheKeyPresent),
		zap.String("prompt_cache_key_sha256", forward.PromptCacheKeyHash),
		zap.String("forwarded_session_id_sha256", forward.ForwardedSessionIDHash),
		zap.String("forwarded_conversation_id_sha256", forward.ForwardedConversationIDHash),
		zap.String("stable_prefix_sha256", forward.StablePrefixHash),
		zap.String("forward_body_sha256", forward.ForwardBodyHash),
		zap.Bool("prompt_cache_retention_present", forward.PromptCacheRetentionPresent),
		zap.Bool("prompt_cache_options_present", forward.PromptCacheOptionsPresent),
		zap.Bool("previous_response_id_present", forward.PreviousResponseIDPresent),
		zap.String("prompt_cache_retention_action", forward.PromptCacheRetentionAction),
		zap.String("prompt_cache_options_action", forward.PromptCacheOptionsAction),
		zap.Bool("input_comparison_available", forward.InputComparisonAvailable),
		zap.String("input_relation", inputRelation),
		zap.Int("input_item_count", max(forward.InputItemCount, 0)),
		zap.Int("previous_input_item_count", max(forward.PreviousInputItemCount, 0)),
		zap.Int("common_prefix_item_count", max(forward.CommonPrefixItemCount, 0)),
		zap.Int("appended_input_item_count", max(forward.AppendedInputItemCount, 0)),
		zap.Int("previous_input_tokens", max(forward.PreviousInputTokens, 0)),
		zap.Int("previous_cached_tokens", max(forward.PreviousCachedTokens, 0)),
		zap.Int("upstream_attempt_count", max(forward.UpstreamAttemptCount, 0)),
		zap.Strings("upstream_retry_reasons", forward.UpstreamRetryReasons),
		zap.Strings("request_mutation_reasons", forward.RequestMutationReasons),
	)
}
