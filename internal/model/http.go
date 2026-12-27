package model

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"strconv"
	"strings"
	"time"
)

// HTTP calls an OpenAI-compatible chat endpoint. It makes one attempt; Retry
// adds more.
type HTTP struct {
	base    string
	key     string
	timeout time.Duration
	client  *http.Client
}

type temporaryError struct{ err error }

func (e temporaryError) Error() string { return e.err.Error() }
func (e temporaryError) Unwrap() error { return e.err }

// rateLimitError is an HTTP 429. After is the wait the provider asked for.
type rateLimitError struct{ After time.Duration }

func (rateLimitError) Error() string { return "endpoint returned HTTP 429" }

// NewHTTP reads the address and key for a named endpoint from the environment.
func NewHTTP(endpoint string, timeout time.Duration) (*HTTP, error) {
	prefix := "TRENCHES_ENDPOINT_" + strings.ToUpper(strings.ReplaceAll(endpoint, "-", "_"))
	base := strings.TrimRight(os.Getenv(prefix+"_URL"), "/")
	u, err := url.Parse(base)
	if err != nil || u.Host == "" || (u.Scheme != "http" && u.Scheme != "https") {
		return nil, fmt.Errorf("set %s_URL to an http(s) address", prefix)
	}
	return &HTTP{base, os.Getenv(prefix + "_API_KEY"), timeout, &http.Client{
		// Following a redirect could send prompts to an address nobody configured.
		CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
	}}, nil
}

func (h *HTTP) Complete(ctx context.Context, r Request) (Response, error) {
	body := map[string]any{
		"model": r.Model, "messages": r.Messages, "temperature": r.Temperature,
		"max_tokens": r.MaxTokens, "seed": r.Seed, "stream": false,
	}
	if r.Reasoning != "" {
		body["reasoning_effort"] = r.Reasoning
	}
	if r.JSONMode {
		body["response_format"] = map[string]string{"type": "json_object"}
	}
	raw, err := json.Marshal(body)
	if err != nil {
		return Response{}, err
	}
	callCtx, cancel := context.WithTimeout(ctx, h.timeout)
	defer cancel()
	req, err := http.NewRequestWithContext(callCtx, http.MethodPost, h.base+"/chat/completions", bytes.NewReader(raw))
	if err != nil {
		return Response{}, err
	}
	req.Header.Set("Content-Type", "application/json")
	if h.key != "" {
		req.Header.Set("Authorization", "Bearer "+h.key)
	}
	resp, err := h.client.Do(req)
	if err != nil {
		if ctx.Err() != nil {
			return Response{}, ctx.Err()
		}
		return Response{}, temporaryError{errors.New("request failed or timed out")}
	}
	defer resp.Body.Close()
	if resp.StatusCode == http.StatusTooManyRequests {
		seconds, _ := strconv.ParseFloat(resp.Header.Get("Retry-After"), 64)
		return Response{}, rateLimitError{time.Duration(min(max(seconds, 0), 1e6) * float64(time.Second))}
	}
	if resp.StatusCode >= 500 {
		return Response{}, temporaryError{fmt.Errorf("endpoint returned HTTP %d", resp.StatusCode)}
	}
	if resp.StatusCode == http.StatusBadRequest && r.JSONMode {
		// Some providers reject the model's own malformed JSON with a 400. That
		// is an unusable reply from the agent, not a mistake in our request.
		var e struct {
			Error struct {
				Code   string `json:"code"`
				Failed string `json:"failed_generation"`
			} `json:"error"`
		}
		data, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		if json.Unmarshal(data, &e) == nil && e.Error.Code == "json_validate_failed" {
			return Response{Text: clean(e.Error.Failed)}, nil
		}
	}
	if resp.StatusCode != http.StatusOK {
		// The body is left out: providers may echo keys or prompts in it.
		return Response{}, fmt.Errorf("endpoint returned HTTP %d; check the address, key and model ID", resp.StatusCode)
	}
	var out struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
		Usage struct {
			Prompt     int `json:"prompt_tokens"`
			Completion int `json:"completion_tokens"`
		} `json:"usage"`
	}
	data, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		if ctx.Err() != nil {
			return Response{}, ctx.Err()
		}
		return Response{}, temporaryError{errors.New("reply was cut off")}
	}
	if json.Unmarshal(data, &out) != nil || len(out.Choices) == 0 {
		return Response{}, temporaryError{errors.New("endpoint sent an unreadable reply")}
	}
	return Response{clean(out.Choices[0].Message.Content), max(out.Usage.Prompt, 0), max(out.Usage.Completion, 0)}, nil
}

// clean makes text safe to store: Postgres text cannot hold NUL bytes.
func clean(s string) string {
	return strings.ReplaceAll(strings.ToValidUTF8(s, "\uFFFD"), "\x00", "")
}

const (
	maxRateWaits = 5
	maxRateWait  = 2 * time.Minute // longer waits usually mean a daily limit
)

// Retry repeats temporary failures, waiting twice as long each time. Rate
// limits are different: it waits as told, and never gives the turn up as lost.
type Retry struct {
	Next    Client
	Retries int
	Backoff time.Duration
}

func (c Retry) Complete(ctx context.Context, r Request) (Response, error) {
	wait, rateWaits := c.Backoff, 0
	for attempt := 0; ; attempt++ {
		resp, err := c.Next.Complete(ctx, r)
		var limited rateLimitError
		if errors.As(err, &limited) {
			pause := max(limited.After, c.Backoff<<rateWaits)
			if rateWaits++; rateWaits > maxRateWaits || pause > maxRateWait {
				return Response{}, fmt.Errorf("%w (asked to wait %s); run the same command later to continue", ErrRateLimited, pause.Round(time.Second))
			}
			if err := sleep(ctx, pause); err != nil {
				return Response{}, err
			}
			attempt--
			continue
		}
		var temp temporaryError
		if err == nil || !errors.As(err, &temp) {
			return resp, err
		}
		if attempt >= c.Retries {
			return Response{}, unavailable(fmt.Sprintf("%v after %d attempts: %v", ErrUnavailable, attempt+1, err))
		}
		if err := sleep(ctx, wait); err != nil {
			return Response{}, err
		}
		wait *= 2
	}
}

func sleep(ctx context.Context, d time.Duration) error {
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-time.After(d):
		return nil
	}
}
