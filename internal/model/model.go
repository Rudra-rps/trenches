// Package model talks to language models and enforces caching and spending caps.
package model

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"time"

	"trenches/internal/config"
)

type Message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// Request holds everything that can affect a reply, and is the cache key.
type Request struct {
	Endpoint    string    `json:"endpoint"`
	Model       string    `json:"model"`
	Temperature float64   `json:"temperature"`
	MaxTokens   int       `json:"max_tokens"`
	JSONMode    bool      `json:"json_mode"`
	Seed        int64     `json:"seed"`
	Reasoning   string    `json:"reasoning_effort,omitempty"`
	Messages    []Message `json:"messages"`
}

func NewRequest(m config.Model, seed int64, messages ...Message) Request {
	return Request{m.Endpoint, m.ID, m.Temperature, m.MaxOutputTokens, m.JSONMode, seed, m.ReasoningEffort, messages}
}

func (r Request) Hash() string {
	raw, err := json.Marshal(r)
	if err != nil {
		panic(err) // strings and finite numbers only
	}
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:])
}

type Response struct {
	Text         string
	InputTokens  int
	OutputTokens int
}

type Client interface {
	Complete(ctx context.Context, r Request) (Response, error)
}

var (
	// ErrUnavailable means retries ran out. The turn is lost, the run goes on.
	ErrUnavailable = errors.New("model unavailable")
	// ErrRateLimited means the provider refused for longer than we wait. The run
	// stops and can be resumed; the turn is not recorded as lost.
	ErrRateLimited = errors.New("provider rate limit reached")
	// ErrBudget means a spending cap would be exceeded. The run stops.
	ErrBudget = errors.New("spending cap reached")
	// ErrCacheMiss means a replay needed a reply that was never stored.
	ErrCacheMiss = errors.New("no cached reply")
)

// unavailable is an ErrUnavailable with an exact message.
type unavailable string

func (u unavailable) Error() string   { return string(u) }
func (unavailable) Is(err error) bool { return err == ErrUnavailable }

// Result describes one structured question, including a corrective retry.
type Result[T any] struct {
	Value        T
	OK           bool
	Unavailable  bool
	Error        string
	Raw          string
	Hash         string // hash of the last request sent
	Attempts     int
	InputTokens  int
	OutputTokens int
	Latency      time.Duration
}

// Ask sends a request and parses the reply. An unusable reply gets one
// corrective retry. The returned error is non-nil only if the run must stop.
func Ask[T any](ctx context.Context, c Client, r Request, parse func(string) (T, error)) (Result[T], error) {
	var res Result[T]
	start := time.Now()
	for res.Attempts < 2 {
		res.Attempts++
		res.Hash = r.Hash()
		resp, err := c.Complete(ctx, r)
		res.Latency = time.Since(start)
		if errors.Is(err, ErrUnavailable) {
			res.Unavailable, res.Error = true, err.Error()
			return res, nil
		}
		if err != nil {
			return res, err
		}
		res.Raw = resp.Text
		res.InputTokens += resp.InputTokens
		res.OutputTokens += resp.OutputTokens
		value, err := parse(resp.Text)
		if err == nil {
			res.Value, res.OK, res.Error = value, true, ""
			return res, nil
		}
		res.Error = err.Error()
		r.Messages = append([]Message{}, r.Messages...)
		if resp.Text != "" { // some providers reject empty messages
			r.Messages = append(r.Messages, Message{"assistant", resp.Text})
		}
		r.Messages = append(r.Messages, Message{"user", fmt.Sprintf("That reply could not be used: %s. Reply again with only the JSON object described above.", err)})
	}
	return res, nil
}
