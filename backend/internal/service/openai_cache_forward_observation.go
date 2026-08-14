package service

import (
	"net/http"
	"strings"

	"github.com/tidwall/gjson"
)

// OpenAICacheTokenState describes how an upstream cache token counter appeared
// in the response. An empty value from response paths that do not use the shared
// parser is normalized to unknown by the observation logger.
type OpenAICacheTokenState string

const (
	OpenAICacheTokenStateUnknown  OpenAICacheTokenState = "unknown"
	OpenAICacheTokenStateAbsent   OpenAICacheTokenState = "absent"
	OpenAICacheTokenStateZero     OpenAICacheTokenState = "zero"
	OpenAICacheTokenStatePositive OpenAICacheTokenState = "positive"
)

// OpenAICacheForwardObservation is a privacy-safe description of the final
// successful upstream HTTP request. All identifier and content-derived values
// are one-way SHA-256 prefixes; raw values are never retained.
type OpenAICacheForwardObservation struct {
	Available                   bool
	PromptCacheKeyPresent       bool
	PromptCacheKeyHash          string
	ForwardedSessionIDHash      string
	ForwardedConversationIDHash string
	StablePrefixHash            string
	ForwardBodyHash             string
	PromptCacheRetentionPresent bool
	PromptCacheOptionsPresent   bool
	PreviousResponseIDPresent   bool
}

// HashOpenAICacheObservationValue returns the same short SHA-256 diagnostic
// fingerprint used by cache observations without exposing the raw value.
func HashOpenAICacheObservationValue(value string) string {
	return hashSensitiveValueForLog(value)
}

func buildOpenAICacheForwardObservation(body []byte, promptCacheKey string, headers http.Header) OpenAICacheForwardObservation {
	promptCacheKey = strings.TrimSpace(promptCacheKey)
	stablePrefix := deriveOpenAIStablePrefixSessionSeed(body)
	bodyHash := HashUsageRequestPayload(body)
	if len(bodyHash) > 16 {
		bodyHash = bodyHash[:16]
	}
	return OpenAICacheForwardObservation{
		Available:                   true,
		PromptCacheKeyPresent:       promptCacheKey != "",
		PromptCacheKeyHash:          hashSensitiveValueForLog(promptCacheKey),
		ForwardedSessionIDHash:      hashSensitiveValueForLog(headers.Get("session_id")),
		ForwardedConversationIDHash: hashSensitiveValueForLog(headers.Get("conversation_id")),
		StablePrefixHash:            hashSensitiveValueForLog(stablePrefix),
		ForwardBodyHash:             bodyHash,
		PromptCacheRetentionPresent: gjson.GetBytes(body, "prompt_cache_retention").Exists(),
		PromptCacheOptionsPresent:   gjson.GetBytes(body, "prompt_cache_options").Exists(),
		PreviousResponseIDPresent:   gjson.GetBytes(body, "previous_response_id").Exists(),
	}
}
