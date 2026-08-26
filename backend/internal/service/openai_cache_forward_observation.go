package service

import (
	"crypto/hmac"
	"crypto/rand"
	"crypto/sha256"
	"encoding/binary"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/tidwall/gjson"
)

const (
	OpenAICacheInputRelationUnknown    = "unknown"
	OpenAICacheInputRelationInitial    = "initial"
	OpenAICacheInputRelationSame       = "same"
	OpenAICacheInputRelationAppendOnly = "append_only"
	OpenAICacheInputRelationTruncated  = "truncated"
	OpenAICacheInputRelationMutated    = "mutated"

	openAICachePrefixTrackerDefaultMaxEntries = 1024
	openAICachePrefixTrackerDefaultTTL        = 6 * time.Hour
	openAICachePrefixTrackerMaxInputItems     = 2048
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
	PromptCacheRetentionAction  string
	PromptCacheOptionsAction    string
	InputComparisonAvailable    bool
	InputRelation               string
	InputItemCount              int
	PreviousInputItemCount      int
	CommonPrefixItemCount       int
	AppendedInputItemCount      int
	PreviousInputTokens         int
	PreviousCachedTokens        int
	UpstreamAttemptCount        int
	UpstreamRetryReasons        []string
	RequestMutationReasons      []string

	prefixComparison *openAICachePrefixComparison
}

type openAICachePrefixSnapshot struct {
	identity     [sha256.Size]byte
	staticPrefix [sha256.Size]byte
	inputItems   [][sha256.Size]byte
	inputCount   int
	inputUsable  bool
	sequence     uint64
}

type openAICachePrefixEntry struct {
	snapshot     *openAICachePrefixSnapshot
	inputTokens  int
	cachedTokens int
	lastTouched  time.Time
}

type openAICachePrefixComparison struct {
	current  *openAICachePrefixSnapshot
	previous *openAICachePrefixEntry
}

// openAICachePrefixTracker keeps only process-keyed HMAC digests of final
// outbound input items. It is deliberately bounded and ephemeral: a restart
// clears the diagnostic state, and raw prompt content is never retained.
type openAICachePrefixTracker struct {
	mu         sync.Mutex
	hmacKey    [sha256.Size]byte
	entries    map[[sha256.Size]byte]openAICachePrefixEntry
	maxEntries int
	ttl        time.Duration
	sequence   uint64
}

func newOpenAICachePrefixTracker(maxEntries int, ttl time.Duration) *openAICachePrefixTracker {
	if maxEntries <= 0 {
		maxEntries = openAICachePrefixTrackerDefaultMaxEntries
	}
	if ttl <= 0 {
		ttl = openAICachePrefixTrackerDefaultTTL
	}
	tracker := &openAICachePrefixTracker{
		entries:    make(map[[sha256.Size]byte]openAICachePrefixEntry),
		maxEntries: maxEntries,
		ttl:        ttl,
	}
	if _, err := rand.Read(tracker.hmacKey[:]); err != nil {
		// Cache diagnostics are optional. Fail closed instead of using a
		// predictable digest key if the process CSPRNG is unavailable.
		return nil
	}
	return tracker
}

func (t *openAICachePrefixTracker) digest(parts ...string) [sha256.Size]byte {
	mac := hmac.New(sha256.New, t.hmacKey[:])
	var size [8]byte
	for _, part := range parts {
		binary.BigEndian.PutUint64(size[:], uint64(len(part)))
		_, _ = mac.Write(size[:])
		_, _ = mac.Write([]byte(part))
	}
	var out [sha256.Size]byte
	copy(out[:], mac.Sum(nil))
	return out
}

func (t *openAICachePrefixTracker) begin(
	c *gin.Context,
	account *Account,
	body []byte,
	promptCacheKey string,
	headers http.Header,
	now time.Time,
) *openAICachePrefixComparison {
	if t == nil || account == nil || len(body) == 0 {
		return nil
	}
	if now.IsZero() {
		now = time.Now()
	}
	sessionID := strings.TrimSpace(headers.Get("session_id"))
	conversationID := strings.TrimSpace(headers.Get("conversation_id"))
	promptCacheKey = strings.TrimSpace(promptCacheKey)
	if promptCacheKey == "" && sessionID == "" && conversationID == "" {
		return nil
	}

	model := strings.TrimSpace(gjson.GetBytes(body, "model").String())
	identityKind := "prompt_cache_key"
	identityValue := promptCacheKey
	if identityValue == "" {
		identityKind = "conversation_id"
		identityValue = conversationID
	}
	if identityValue == "" {
		identityKind = "session_id"
		identityValue = sessionID
	}
	identity := t.digest(
		strconv.FormatInt(getAPIKeyIDFromContext(c), 10),
		strconv.FormatInt(account.ID, 10),
		model,
		identityKind,
		identityValue,
	)
	current := &openAICachePrefixSnapshot{
		identity:     identity,
		staticPrefix: t.digest(deriveOpenAIStablePrefixSessionSeed(body)),
	}
	input := gjson.GetBytes(body, "input")
	if input.Exists() {
		current.inputUsable = true
		if input.IsArray() {
			input.ForEach(func(_, item gjson.Result) bool {
				current.inputCount++
				if len(current.inputItems) < openAICachePrefixTrackerMaxInputItems {
					current.inputItems = append(current.inputItems, t.digest(item.Raw))
				}
				return true
			})
			if current.inputCount > openAICachePrefixTrackerMaxInputItems {
				current.inputUsable = false
				current.inputItems = nil
			}
		} else {
			current.inputCount = 1
			current.inputItems = append(current.inputItems, t.digest(input.Raw))
		}
	}

	t.mu.Lock()
	t.sequence++
	current.sequence = t.sequence
	var previous *openAICachePrefixEntry
	if entry, ok := t.entries[identity]; ok {
		if entry.lastTouched.IsZero() || now.Before(entry.lastTouched) || now.Sub(entry.lastTouched) <= t.ttl {
			entryCopy := entry
			previous = &entryCopy
		} else {
			delete(t.entries, identity)
		}
	}
	t.mu.Unlock()
	return &openAICachePrefixComparison{current: current, previous: previous}
}

func (t *openAICachePrefixTracker) complete(observation *OpenAICacheForwardObservation, inputTokens, cachedTokens int, now time.Time) {
	if t == nil || observation == nil || observation.prefixComparison == nil || observation.prefixComparison.current == nil {
		return
	}
	if now.IsZero() {
		now = time.Now()
	}
	comparison := observation.prefixComparison
	current := comparison.current
	observation.InputItemCount = current.inputCount
	observation.InputRelation = OpenAICacheInputRelationInitial

	if previous := comparison.previous; previous != nil && previous.snapshot != nil {
		observation.PreviousInputItemCount = previous.snapshot.inputCount
		observation.PreviousInputTokens = max(previous.inputTokens, 0)
		observation.PreviousCachedTokens = max(previous.cachedTokens, 0)
		if current.inputUsable && previous.snapshot.inputUsable {
			observation.InputComparisonAvailable = true
			staticSame := hmac.Equal(current.staticPrefix[:], previous.snapshot.staticPrefix[:])
			common := commonOpenAICacheInputPrefix(current.inputItems, previous.snapshot.inputItems)
			observation.CommonPrefixItemCount = common
			switch {
			case !staticSame:
				observation.InputRelation = OpenAICacheInputRelationMutated
			case common == len(current.inputItems) && common == len(previous.snapshot.inputItems):
				observation.InputRelation = OpenAICacheInputRelationSame
			case common == len(previous.snapshot.inputItems) && len(current.inputItems) > len(previous.snapshot.inputItems):
				observation.InputRelation = OpenAICacheInputRelationAppendOnly
				observation.AppendedInputItemCount = len(current.inputItems) - len(previous.snapshot.inputItems)
			case common == len(current.inputItems) && len(current.inputItems) < len(previous.snapshot.inputItems):
				observation.InputRelation = OpenAICacheInputRelationTruncated
			default:
				observation.InputRelation = OpenAICacheInputRelationMutated
			}
		} else {
			observation.InputRelation = OpenAICacheInputRelationUnknown
		}
	}

	t.mu.Lock()
	if existing, ok := t.entries[current.identity]; !ok || existing.snapshot == nil || existing.snapshot.sequence <= current.sequence {
		t.ensureCapacityLocked(now, current.identity)
		t.entries[current.identity] = openAICachePrefixEntry{
			snapshot:     current,
			inputTokens:  max(inputTokens, 0),
			cachedTokens: max(cachedTokens, 0),
			lastTouched:  now,
		}
	}
	t.mu.Unlock()
	observation.prefixComparison = nil
}

func (t *openAICachePrefixTracker) ensureCapacityLocked(now time.Time, incoming [sha256.Size]byte) {
	if _, ok := t.entries[incoming]; ok || len(t.entries) < t.maxEntries {
		return
	}
	for key, entry := range t.entries {
		if entry.lastTouched.IsZero() || now.Before(entry.lastTouched) || now.Sub(entry.lastTouched) > t.ttl {
			delete(t.entries, key)
		}
	}
	if len(t.entries) < t.maxEntries {
		return
	}
	var oldestKey [sha256.Size]byte
	var oldestTime time.Time
	found := false
	for key, entry := range t.entries {
		if !found || entry.lastTouched.Before(oldestTime) {
			oldestKey = key
			oldestTime = entry.lastTouched
			found = true
		}
	}
	if found {
		delete(t.entries, oldestKey)
	}
}

func commonOpenAICacheInputPrefix(current, previous [][sha256.Size]byte) int {
	limit := min(len(current), len(previous))
	for i := 0; i < limit; i++ {
		if !hmac.Equal(current[i][:], previous[i][:]) {
			return i
		}
	}
	return limit
}

func (s *OpenAIGatewayService) getOpenAICachePrefixTracker() *openAICachePrefixTracker {
	if s == nil {
		return nil
	}
	s.openaiCachePrefixTrackerOnce.Do(func() {
		if s.openaiCachePrefixTracker == nil {
			s.openaiCachePrefixTracker = newOpenAICachePrefixTracker(0, 0)
		}
	})
	return s.openaiCachePrefixTracker
}

func (s *OpenAIGatewayService) beginOpenAICacheForwardObservation(
	c *gin.Context,
	account *Account,
	body []byte,
	promptCacheKey string,
	headers http.Header,
	inboundRetentionPresent bool,
	inboundOptionsPresent bool,
) OpenAICacheForwardObservation {
	observation := buildOpenAICacheForwardObservation(body, promptCacheKey, headers)
	observation.PromptCacheRetentionAction = openAICacheFieldAction(inboundRetentionPresent, observation.PromptCacheRetentionPresent)
	observation.PromptCacheOptionsAction = openAICacheFieldAction(inboundOptionsPresent, observation.PromptCacheOptionsPresent)
	tracker := s.getOpenAICachePrefixTracker()
	observation.prefixComparison = tracker.begin(c, account, body, promptCacheKey, headers, time.Now())
	if observation.prefixComparison == nil {
		observation.InputRelation = OpenAICacheInputRelationUnknown
	}
	return observation
}

func (s *OpenAIGatewayService) completeOpenAICacheForwardObservation(observation *OpenAICacheForwardObservation, usage *OpenAIUsage) {
	if observation == nil || usage == nil {
		return
	}
	s.getOpenAICachePrefixTracker().complete(observation, usage.InputTokens, usage.CacheReadInputTokens, time.Now())
}

func openAICacheFieldAction(inboundPresent, forwardedPresent bool) string {
	switch {
	case inboundPresent && forwardedPresent:
		return "forwarded"
	case inboundPresent:
		return "stripped"
	case forwardedPresent:
		return "injected"
	default:
		return "absent"
	}
}

func appendOpenAICacheObservationReason(reasons []string, reason string) []string {
	reason = strings.TrimSpace(reason)
	if reason == "" {
		return reasons
	}
	for _, existing := range reasons {
		if existing == reason {
			return reasons
		}
	}
	return append(reasons, reason)
}

func normalizeOpenAICacheRejectedFieldReason(reason string) string {
	switch strings.TrimSpace(reason) {
	case "indexed namespace parameter rejection":
		return "indexed_namespace_parameter_rejection"
	case "max_output_tokens parameter rejection":
		return "max_output_tokens_parameter_rejection"
	default:
		return "rejected_field"
	}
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
