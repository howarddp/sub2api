//go:build unit

package service

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"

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
