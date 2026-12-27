package model

import (
	"context"
	"errors"
	"fmt"
	"math"
	"sync"

	"trenches/internal/config"
)

// Usage is a running total. Money is in millionths of a US dollar.
type Usage struct {
	Calls, Tokens, MicroUSD int64
}

func (u Usage) add(v Usage) Usage {
	return Usage{u.Calls + v.Calls, u.Tokens + v.Tokens, u.MicroUSD + v.MicroUSD}
}

// Ledger durably records spending, so caps survive a crash.
type Ledger interface {
	Reserve(ctx context.Context, u Usage) (id int64, err error)
	Settle(ctx context.Context, id int64, u Usage) error
}

// Budget reserves the worst-case cost before each call, then records the real
// cost. Failed calls keep their reservation, since they may have been billed;
// calls refused by a rate limit do not.
type Budget struct {
	next     Client
	ledger   Ledger
	price    config.Model
	caps     config.Caps
	mu       sync.Mutex
	run, exp Usage
}

func NewBudget(next Client, ledger Ledger, price config.Model, caps config.Caps, run, experiment Usage) *Budget {
	return &Budget{next: next, ledger: ledger, price: price, caps: caps, run: run, exp: experiment}
}

func (b *Budget) cost(in, out int64) Usage {
	usd := float64(in)*b.price.InputUSDPerMTok + float64(out)*b.price.OutputUSDPerMTok
	return Usage{1, in + out, int64(math.Ceil(usd))}
}

func exceeds(u Usage, c config.Cap) bool {
	return u.Calls > c.Calls || u.Tokens > c.Tokens || float64(u.MicroUSD) > c.USD*1e6
}

func (b *Budget) Complete(ctx context.Context, r Request) (Response, error) {
	// A token covers at least one byte, so bytes plus overhead is an upper bound.
	in := int64(64)
	for _, m := range r.Messages {
		in += int64(len(m.Content)) + 16
	}
	worst := b.cost(in, int64(r.MaxTokens))

	b.mu.Lock()
	run, exp := b.run.add(worst), b.exp.add(worst)
	if exceeds(run, b.caps.Run) {
		b.mu.Unlock()
		return Response{}, fmt.Errorf("%w for this run", ErrBudget)
	}
	if exceeds(exp, b.caps.Experiment) {
		b.mu.Unlock()
		return Response{}, fmt.Errorf("%w for the experiment", ErrBudget)
	}
	b.run, b.exp = run, exp
	b.mu.Unlock()

	id, err := b.ledger.Reserve(ctx, worst)
	if err != nil {
		return Response{}, fmt.Errorf("record spending: %w", err)
	}
	resp, err := b.next.Complete(ctx, r)
	actual := worst
	var limited rateLimitError
	if errors.As(err, &limited) {
		actual = Usage{Calls: 1} // refused, so no tokens were used
	} else if err != nil {
		return resp, err
	}
	if resp.InputTokens+resp.OutputTokens > 0 { // some servers omit usage
		actual = b.cost(int64(resp.InputTokens), int64(resp.OutputTokens))
	}
	diff := Usage{0, actual.Tokens - worst.Tokens, actual.MicroUSD - worst.MicroUSD}
	b.mu.Lock()
	b.run, b.exp = b.run.add(diff), b.exp.add(diff)
	b.mu.Unlock()
	if err := b.ledger.Settle(ctx, id, actual); err != nil {
		return Response{}, fmt.Errorf("record spending: %w", err)
	}
	return resp, err
}

// Store keeps replies. Put returns the reply that ended up stored, which is an
// earlier one if two processes asked the same question at once.
type Store interface {
	Get(ctx context.Context, hash string) (Response, bool, error)
	Put(ctx context.Context, hash, model string, r Response) (Response, error)
}

// Cache answers repeated requests from storage. With Next nil it is a replay:
// a missing reply is an error, and requests in Failed (hash to message) fail
// exactly as they did before.
type Cache struct {
	Next   Client
	Store  Store
	Failed map[string]string
}

func (c Cache) Complete(ctx context.Context, r Request) (Response, error) {
	hash := r.Hash()
	if message, failed := c.Failed[hash]; failed && c.Next == nil {
		return Response{}, unavailable(message)
	}
	resp, ok, err := c.Store.Get(ctx, hash)
	if err != nil {
		return Response{}, fmt.Errorf("read reply cache: %w", err)
	}
	if ok {
		return resp, nil
	}
	if c.Next == nil {
		return Response{}, fmt.Errorf("%w for request %s", ErrCacheMiss, hash[:12])
	}
	resp, err = c.Next.Complete(ctx, r)
	if err != nil {
		return Response{}, err
	}
	resp, err = c.Store.Put(ctx, hash, r.Model, resp)
	if err != nil {
		return Response{}, fmt.Errorf("write reply cache: %w", err)
	}
	return resp, nil
}
