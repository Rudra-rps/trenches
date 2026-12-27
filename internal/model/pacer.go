package model

import (
	"context"
	"sync"
	"time"

	"trenches/internal/config"
)

// Pacer spreads calls out so that no window (normally a minute) goes over the
// provider's limits. Token use is estimated first and corrected afterwards.
type Pacer struct {
	next   Client
	limit  config.RateLimit
	window time.Duration
	mu     sync.Mutex
	recent []*paced
}

type paced struct {
	at     time.Time
	tokens int
}

func NewPacer(next Client, limit config.RateLimit, window time.Duration) *Pacer {
	return &Pacer{next: next, limit: limit, window: window}
}

func (p *Pacer) Complete(ctx context.Context, r Request) (Response, error) {
	bytes := 0
	for _, m := range r.Messages {
		bytes += len(m.Content)
	}
	call := &paced{tokens: bytes/3 + r.MaxTokens} // English averages about 4 bytes per token
	for {
		wait := p.admit(call)
		if wait <= 0 {
			break
		}
		if err := sleep(ctx, wait); err != nil {
			return Response{}, err
		}
	}
	resp, err := p.next.Complete(ctx, r)
	if used := resp.InputTokens + resp.OutputTokens; err == nil && used > 0 {
		p.mu.Lock()
		call.tokens = used
		p.mu.Unlock()
	}
	return resp, err
}

// admit records the call and returns 0, or returns how long to wait.
func (p *Pacer) admit(call *paced) time.Duration {
	p.mu.Lock()
	defer p.mu.Unlock()
	now := time.Now()
	for len(p.recent) > 0 && now.Sub(p.recent[0].at) >= p.window {
		p.recent = p.recent[1:]
	}
	tokens := call.tokens
	for _, x := range p.recent {
		tokens += x.tokens
	}
	over := (p.limit.RequestsPerMinute > 0 && len(p.recent) >= p.limit.RequestsPerMinute) ||
		(p.limit.TokensPerMinute > 0 && tokens > p.limit.TokensPerMinute)
	// A single call above the token limit is still sent; waiting cannot help.
	if over && len(p.recent) > 0 {
		return max(p.window-now.Sub(p.recent[0].at), time.Millisecond)
	}
	call.at = now
	p.recent = append(p.recent, call)
	return 0
}
