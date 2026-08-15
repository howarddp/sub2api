//go:build unit

package service

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"
)

func TestBuildOpenAICacheForwardObservationHashesSensitiveValues(t *testing.T) {
	body := []byte(`{
		"model":"gpt-5.6-luna",
		"instructions":"stable system instructions",
		"input":"private user prompt",
		"prompt_cache_key":"private-cache-key",
		"prompt_cache_retention":"24h"
	}`)
	headers := http.Header{}
	headers.Set("session_id", "private-session")
	headers.Set("conversation_id", "private-conversation")

	got := buildOpenAICacheForwardObservation(body, "private-cache-key", headers)

	require.True(t, got.Available)
	require.True(t, got.PromptCacheKeyPresent)
	require.Equal(t, hashSensitiveValueForLog("private-cache-key"), got.PromptCacheKeyHash)
	require.Equal(t, hashSensitiveValueForLog("private-session"), got.ForwardedSessionIDHash)
	require.Equal(t, hashSensitiveValueForLog("private-conversation"), got.ForwardedConversationIDHash)
	require.NotEmpty(t, got.StablePrefixHash)
	require.Len(t, got.ForwardBodyHash, 16)
	require.True(t, got.PromptCacheRetentionPresent)
	require.False(t, got.PromptCacheOptionsPresent)
	require.False(t, got.PreviousResponseIDPresent)

	diagnostic := fmt.Sprintf("%+v", got)
	require.NotContains(t, diagnostic, "private-cache-key")
	require.NotContains(t, diagnostic, "private-session")
	require.NotContains(t, diagnostic, "private-conversation")
	require.NotContains(t, diagnostic, "private user prompt")
}

func TestOpenAICachePrefixTrackerClassifiesFinalInputRelations(t *testing.T) {
	svc := &OpenAIGatewayService{
		openaiCachePrefixTracker: newOpenAICachePrefixTracker(16, time.Hour),
	}
	account := &Account{ID: 11}
	headers := http.Header{
		"session_id":      []string{"private-session"},
		"conversation_id": []string{"private-conversation"},
	}
	firstBody := []byte(`{"model":"gpt-5.6-luna","instructions":"stable","prompt_cache_key":"cache-key","input":[{"role":"user","content":"alpha"}]}`)
	appendedBody := []byte(`{"model":"gpt-5.6-luna","instructions":"stable","prompt_cache_key":"cache-key","input":[{"role":"user","content":"alpha"},{"role":"assistant","content":"beta"},{"role":"user","content":"gamma"}]}`)
	mutatedBody := []byte(`{"model":"gpt-5.6-luna","instructions":"stable","prompt_cache_key":"cache-key","input":[{"role":"user","content":"changed"}]}`)

	first := svc.beginOpenAICacheForwardObservation(nil, account, firstBody, "cache-key", headers, false, false)
	svc.completeOpenAICacheForwardObservation(&first, &OpenAIUsage{InputTokens: 100, CacheReadInputTokens: 64})
	require.Equal(t, OpenAICacheInputRelationInitial, first.InputRelation)
	require.False(t, first.InputComparisonAvailable)
	require.Equal(t, 1, first.InputItemCount)

	rotatedHeaders := headers.Clone()
	rotatedHeaders.Set("session_id", "rotated-session")
	rotatedHeaders.Set("conversation_id", "rotated-conversation")
	appended := svc.beginOpenAICacheForwardObservation(nil, account, appendedBody, "cache-key", rotatedHeaders, false, false)
	svc.completeOpenAICacheForwardObservation(&appended, &OpenAIUsage{InputTokens: 140, CacheReadInputTokens: 96})
	require.True(t, appended.InputComparisonAvailable)
	require.Equal(t, OpenAICacheInputRelationAppendOnly, appended.InputRelation)
	require.Equal(t, 3, appended.InputItemCount)
	require.Equal(t, 1, appended.PreviousInputItemCount)
	require.Equal(t, 1, appended.CommonPrefixItemCount)
	require.Equal(t, 2, appended.AppendedInputItemCount)
	require.Equal(t, 100, appended.PreviousInputTokens)
	require.Equal(t, 64, appended.PreviousCachedTokens)

	truncated := svc.beginOpenAICacheForwardObservation(nil, account, firstBody, "cache-key", headers, false, false)
	svc.completeOpenAICacheForwardObservation(&truncated, &OpenAIUsage{InputTokens: 100})
	require.True(t, truncated.InputComparisonAvailable)
	require.Equal(t, OpenAICacheInputRelationTruncated, truncated.InputRelation)
	require.Equal(t, 1, truncated.CommonPrefixItemCount)

	mutated := svc.beginOpenAICacheForwardObservation(nil, account, mutatedBody, "cache-key", headers, false, false)
	svc.completeOpenAICacheForwardObservation(&mutated, &OpenAIUsage{InputTokens: 100})
	require.True(t, mutated.InputComparisonAvailable)
	require.Equal(t, OpenAICacheInputRelationMutated, mutated.InputRelation)
	require.Zero(t, mutated.CommonPrefixItemCount)
}

func TestOpenAICacheForwardObservationReportsStrippedInboundFields(t *testing.T) {
	svc := &OpenAIGatewayService{
		openaiCachePrefixTracker: newOpenAICachePrefixTracker(16, time.Hour),
	}
	account := &Account{ID: 11}
	body := []byte(`{"model":"gpt-5.6-luna","prompt_cache_key":"cache-key","prompt_cache_options":{"scope":"memory"},"input":"hello"}`)
	headers := http.Header{"session_id": []string{"session"}}

	got := svc.beginOpenAICacheForwardObservation(nil, account, body, "cache-key", headers, true, true)
	require.Equal(t, "stripped", got.PromptCacheRetentionAction)
	require.Equal(t, "forwarded", got.PromptCacheOptionsAction)
	require.False(t, got.PromptCacheRetentionPresent)
	require.True(t, got.PromptCacheOptionsPresent)
}

func TestOpenAIUsageCacheTokenStates(t *testing.T) {
	tests := []struct {
		name            string
		usageJSON       string
		wantRead        int
		wantReadState   OpenAICacheTokenState
		wantCreate      int
		wantCreateState OpenAICacheTokenState
	}{
		{
			name:            "fields absent",
			usageJSON:       `{"input_tokens":10,"output_tokens":2}`,
			wantReadState:   OpenAICacheTokenStateAbsent,
			wantCreateState: OpenAICacheTokenStateAbsent,
		},
		{
			name:            "fields explicitly zero",
			usageJSON:       `{"input_tokens":10,"input_tokens_details":{"cached_tokens":0,"cache_write_tokens":0}}`,
			wantReadState:   OpenAICacheTokenStateZero,
			wantCreateState: OpenAICacheTokenStateZero,
		},
		{
			name:            "fields positive",
			usageJSON:       `{"input_tokens":10,"input_tokens_details":{"cached_tokens":7,"cache_write_tokens":2}}`,
			wantRead:        7,
			wantReadState:   OpenAICacheTokenStatePositive,
			wantCreate:      2,
			wantCreateState: OpenAICacheTokenStatePositive,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, ok := openAIUsageFromGJSON(gjson.Parse(tt.usageJSON))
			require.True(t, ok)
			require.Equal(t, tt.wantRead, got.CacheReadInputTokens)
			require.Equal(t, tt.wantReadState, got.CacheReadInputTokensState)
			require.Equal(t, tt.wantCreate, got.CacheCreationInputTokens)
			require.Equal(t, tt.wantCreateState, got.CacheCreationInputTokensState)
		})
	}
}

func TestOpenAIRequestSessionSourcePriority(t *testing.T) {
	gin.SetMode(gin.TestMode)
	req := httptest.NewRequest(http.MethodPost, "/v1/responses", nil)
	req.Header.Set("X-OpenCode-Session", "header-session")
	c, _ := gin.CreateTestContext(httptest.NewRecorder())
	c.Request = req
	body := []byte(`{"model":"gpt-5.6-luna","prompt_cache_key":"body-key","input":"hello"}`)

	require.Equal(t, "header_x_opencode_session", OpenAIRequestSessionSource(c, body))

	c.Request.Header.Del("X-OpenCode-Session")
	require.Equal(t, "body_prompt_cache_key", OpenAIRequestSessionSource(c, body))
	require.Equal(t, "content_fallback", OpenAIRequestSessionSource(c, []byte(`{"model":"gpt-5.6-luna","input":"hello"}`)))
	require.Equal(t, "none", OpenAIRequestSessionSource(c, nil))
}
