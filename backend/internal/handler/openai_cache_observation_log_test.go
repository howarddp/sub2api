//go:build unit

package handler

import (
	"fmt"
	"testing"
	"time"

	"github.com/Wei-Shaw/sub2api/internal/service"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
	"go.uber.org/zap/zaptest/observer"
)

func TestLogOpenAIResponsesCacheObservation(t *testing.T) {
	maxInt := int(^uint(0) >> 1)
	tests := []struct {
		name              string
		result            *service.OpenAIForwardResult
		latencyMs         int64
		switchCount       int
		wantUncached      int64
		wantRatio         float64
		wantAvailable     bool
		wantInconsistent  bool
		wantStream        bool
		wantUpstreamModel string
	}{
		{
			name: "non-stream cache hit",
			result: &service.OpenAIForwardResult{
				RequestID:     "upstream-request-1",
				ResponseID:    "private-response-id",
				UpstreamModel: "gpt-5.6-luna",
				Stream:        false,
				CacheObservation: service.OpenAICacheForwardObservation{
					InputComparisonAvailable: true,
					InputRelation:            service.OpenAICacheInputRelationAppendOnly,
					InputItemCount:           4,
					PreviousInputItemCount:   2,
					CommonPrefixItemCount:    2,
					AppendedInputItemCount:   2,
					PreviousInputTokens:      100,
					PreviousCachedTokens:     64,
					UpstreamAttemptCount:     2,
					UpstreamRetryReasons:     []string{"agent_task_recovery"},
				},
				Duration: 1200 * time.Millisecond,
				Usage: service.OpenAIUsage{
					InputTokens:          4394,
					OutputTokens:         8,
					CacheReadInputTokens: 3840,
				},
			},
			latencyMs:         1290,
			switchCount:       1,
			wantUncached:      554,
			wantRatio:         3840.0 / 4394.0,
			wantAvailable:     true,
			wantStream:        false,
			wantUpstreamModel: "gpt-5.6-luna",
		},
		{
			name: "stream cache creation",
			result: &service.OpenAIForwardResult{
				UpstreamModel: "gpt-5.6-sol",
				Stream:        true,
				Usage: service.OpenAIUsage{
					InputTokens:              100,
					OutputTokens:             10,
					CacheCreationInputTokens: 20,
					CacheReadInputTokens:     40,
				},
			},
			wantUncached:      60,
			wantRatio:         0.4,
			wantAvailable:     true,
			wantStream:        true,
			wantUpstreamModel: "gpt-5.6-sol",
		},
		{
			name:              "zero usage",
			result:            &service.OpenAIForwardResult{},
			wantUncached:      0,
			wantRatio:         0,
			wantAvailable:     false,
			wantStream:        false,
			wantUpstreamModel: "",
		},
		{
			name: "cached exceeds input",
			result: &service.OpenAIForwardResult{Usage: service.OpenAIUsage{
				InputTokens:          10,
				CacheReadInputTokens: 20,
			}},
			latencyMs:         -1,
			switchCount:       -1,
			wantUncached:      0,
			wantRatio:         1,
			wantAvailable:     true,
			wantInconsistent:  true,
			wantStream:        false,
			wantUpstreamModel: "",
		},
		{
			name: "combined cache buckets exceed input",
			result: &service.OpenAIForwardResult{Usage: service.OpenAIUsage{
				InputTokens:              100,
				CacheReadInputTokens:     60,
				CacheCreationInputTokens: 50,
			}},
			wantUncached:      40,
			wantRatio:         0.6,
			wantAvailable:     true,
			wantInconsistent:  true,
			wantStream:        false,
			wantUpstreamModel: "",
		},
		{
			name: "combined cache buckets cannot overflow consistency check",
			result: &service.OpenAIForwardResult{Usage: service.OpenAIUsage{
				InputTokens:              maxInt,
				CacheReadInputTokens:     maxInt,
				CacheCreationInputTokens: maxInt,
			}},
			wantUncached:      0,
			wantRatio:         1,
			wantAvailable:     true,
			wantInconsistent:  true,
			wantStream:        false,
			wantUpstreamModel: "",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			core, logs := observer.New(zap.InfoLevel)
			log := zap.New(core).With(
				zap.String("request_id", "local-request-1"),
				zap.Int64("api_key_id", 7),
				zap.String("model", "gpt-5.6-luna"),
				zap.Bool("stream", tt.wantStream),
			)

			logOpenAIResponsesCacheObservation(log, tt.result, openAIResponsesCacheObservationContext{
				Platform:           service.PlatformOpenAI,
				AccountID:          11,
				AccountName:        "oauth-luna-1",
				AccountType:        string(service.AccountTypeOAuth),
				SwitchCount:        tt.switchCount,
				SameAccountRetries: 2,
				LatencyMs:          tt.latencyMs,
				InboundEndpoint:    "/v1/responses",
				UpstreamEndpoint:   "/v1/responses",
				UpstreamTransport:  string(service.OpenAIUpstreamTransportHTTPSSE),
				Passthrough:        true,
				SessionSource:      "body_prompt_cache_key",
				SessionHash:        "7a9d2e9d7cfb0b11",
			})

			entries := logs.FilterMessage(openAIResponsesCacheObservationEvent).All()
			require.Len(t, entries, 1)
			fields := entries[0].ContextMap()
			require.Equal(t, "local-request-1", fields["request_id"])
			require.EqualValues(t, 7, fields["api_key_id"])
			require.Equal(t, "gpt-5.6-luna", fields["model"])
			require.Equal(t, tt.wantStream, fields["stream"])
			require.Equal(t, service.PlatformOpenAI, fields["platform"])
			require.EqualValues(t, 11, fields["account_id"])
			require.Equal(t, "oauth-luna-1", fields["account_name"])
			require.Equal(t, string(service.AccountTypeOAuth), fields["account_type"])
			require.Equal(t, "/v1/responses", fields["upstream_endpoint"])
			require.Equal(t, string(service.OpenAIUpstreamTransportHTTPSSE), fields["upstream_transport"])
			require.Equal(t, "body_prompt_cache_key", fields["session_source"])
			require.Equal(t, "7a9d2e9d7cfb0b11", fields["session_hash_sha256"])
			require.Equal(t, tt.wantUpstreamModel, fields["upstream_model"])
			require.EqualValues(t, tt.wantUncached, fields["uncached_tokens"])
			require.InDelta(t, tt.wantRatio, fields["cache_hit_ratio"], 0.000001)
			require.Equal(t, tt.wantAvailable, fields["usage_available"])
			require.Equal(t, tt.wantInconsistent, fields["usage_inconsistent"])
			require.GreaterOrEqual(t, fields["latency_ms"], int64(0))
			require.GreaterOrEqual(t, fields["upstream_duration_ms"], int64(0))
			require.GreaterOrEqual(t, fields["switch_count"], int64(0))
			require.EqualValues(t, 2, fields["same_account_retry_count"])
			if tt.name == "non-stream cache hit" {
				require.Equal(t, service.HashOpenAICacheObservationValue("private-response-id"), fields["upstream_response_id_sha256"])
				require.Equal(t, service.OpenAICacheInputRelationAppendOnly, fields["input_relation"])
				require.EqualValues(t, 2, fields["common_prefix_item_count"])
				require.EqualValues(t, 2, fields["upstream_attempt_count"])
			}
			require.NotContains(t, fields, "prompt")
			require.NotContains(t, fields, "request_body")
			require.NotContains(t, fields, "response_body")
			require.NotContains(t, fields, "api_key")
			require.NotContains(t, fields, "access_token")
			require.NotContains(t, fields, "refresh_token")
			require.NotContains(t, fmt.Sprint(fields), "private-response-id")
		})
	}
}

func TestLogOpenAIResponsesCacheObservationNilInputs(t *testing.T) {
	core, logs := observer.New(zap.InfoLevel)
	log := zap.New(core)

	require.NotPanics(t, func() {
		logOpenAIResponsesCacheObservation(nil, &service.OpenAIForwardResult{}, openAIResponsesCacheObservationContext{})
		logOpenAIResponsesCacheObservation(log, nil, openAIResponsesCacheObservationContext{})
	})
	require.Empty(t, logs.All())
}
