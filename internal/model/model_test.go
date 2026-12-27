package model

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"trenches/internal/config"
)

type memLedger struct{ reserved, settled atomic.Int64 }

func (l *memLedger) Reserve(context.Context, Usage) (int64, error) { return l.reserved.Add(1), nil }
func (l *memLedger) Settle(context.Context, int64, Usage) error    { l.settled.Add(1); return nil }

const okReply = `{"choices":[{"message":{"content":"hi\u0000"}}],"usage":{"prompt_tokens":10,"completion_tokens":5}}`

// serve answers each call with the next status; the last one repeats.
func serve(t *testing.T, delay time.Duration, statuses ...int) (Client, *atomic.Int64) {
	t.Helper()
	var calls atomic.Int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := int(calls.Add(1))
		time.Sleep(delay)
		status := statuses[min(n, len(statuses))-1]
		if r.Header.Get("Authorization") != "Bearer sekret" {
			status = 401
		}
		w.Header().Set("Location", "/elsewhere")
		w.WriteHeader(status)
		if status == 200 {
			fmt.Fprint(w, okReply)
		} else {
			fmt.Fprint(w, "echo sekret")
		}
	}))
	t.Cleanup(srv.Close)
	t.Setenv("TRENCHES_ENDPOINT_TEST_URL", srv.URL)
	t.Setenv("TRENCHES_ENDPOINT_TEST_API_KEY", "sekret")
	h, err := NewHTTP("test", 100*time.Millisecond)
	if err != nil {
		t.Fatal(err)
	}
	return Retry{h, 2, time.Millisecond}, &calls
}

func TestHTTPFailures(t *testing.T) {
	cases := []struct {
		name        string
		delay       time.Duration
		statuses    []int
		calls       int64
		ok, recover bool // recover: the turn is lost but the run continues
	}{
		{"success", 0, []int{200}, 1, true, false},
		{"rate limited then fine", 0, []int{429, 200}, 2, true, false},
		{"server down", 0, []int{503}, 3, false, true},
		{"timeout", 200 * time.Millisecond, []int{200}, 3, false, true},
		{"bad request", 0, []int{400}, 1, false, false},
		{"redirect not followed", 0, []int{302}, 1, false, false},
	}
	for _, x := range cases {
		t.Run(x.name, func(t *testing.T) {
			c, calls := serve(t, x.delay, x.statuses...)
			resp, err := c.Complete(context.Background(), Request{})
			if (err == nil) != x.ok || errors.Is(err, ErrUnavailable) != x.recover || calls.Load() != x.calls {
				t.Fatalf("err %v after %d calls", err, calls.Load())
			}
			if x.ok && (resp.Text != "hi" || resp.InputTokens != 10) {
				t.Errorf("unexpected reply %+v", resp)
			}
			if err != nil && strings.Contains(err.Error(), "sekret") {
				t.Error("error message leaks the key")
			}
		})
	}
}

func TestBudgetStopsBeforeCalling(t *testing.T) {
	c, calls := serve(t, 0, 200)
	roomy := config.Cap{Calls: 100, Tokens: 1e6, USD: 1}
	req := Request{MaxTokens: 100, Messages: []Message{{"user", "hello"}}}
	price := config.Model{InputUSDPerMTok: 1, OutputUSDPerMTok: 2}
	for name, caps := range map[string]config.Caps{
		"run calls":        {Run: config.Cap{Calls: 1, Tokens: 1e6, USD: 1}, Experiment: roomy},
		"experiment calls": {Run: roomy, Experiment: config.Cap{Calls: 1, Tokens: 1e6, USD: 1}},
		// One call reserves 85 + 100 tokens but uses 15, so only the second is refused.
		"tokens": {Run: config.Cap{Calls: 100, Tokens: 199, USD: 1}, Experiment: roomy},
		"money":  {Run: config.Cap{Calls: 100, Tokens: 1e6, USD: 0.000300}, Experiment: roomy},
	} {
		t.Run(name, func(t *testing.T) {
			before, led := calls.Load(), &memLedger{}
			b := NewBudget(c, led, price, caps, Usage{}, Usage{})
			if _, err := b.Complete(context.Background(), req); err != nil {
				t.Fatal(err)
			}
			if _, err := b.Complete(context.Background(), req); !errors.Is(err, ErrBudget) {
				t.Fatalf("second call: got %v, want a cap error", err)
			}
			if calls.Load()-before != 1 || led.reserved.Load() != 1 || led.settled.Load() != 1 {
				t.Error("the refused call must not reach the model or ledger")
			}
		})
	}
}

func TestAskCorrectsOnce(t *testing.T) {
	c, calls := serve(t, 0, 200)
	res, err := Ask(context.Background(), c, Request{}, func(string) (int, error) { return 0, errors.New("nope") })
	if err != nil || res.OK || res.Unavailable || res.Attempts != 2 || calls.Load() != 2 || res.InputTokens != 20 {
		t.Fatalf("got %+v, %v after %d calls", res, err, calls.Load())
	}
}

func handler(t *testing.T, h http.HandlerFunc) (*HTTP, *atomic.Int64) {
	t.Helper()
	var calls atomic.Int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { calls.Add(1); h(w, r) }))
	t.Cleanup(srv.Close)
	t.Setenv("TRENCHES_ENDPOINT_TEST_URL", srv.URL)
	c, err := NewHTTP("test", time.Second)
	if err != nil {
		t.Fatal(err)
	}
	return c, &calls
}

func TestRateLimitNeverLosesATurn(t *testing.T) {
	for _, x := range []struct {
		after string
		calls int64
	}{{"3600", 1}, {"", maxRateWaits + 1}} { // a daily limit stops at once
		h, calls := handler(t, func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Retry-After", x.after)
			w.WriteHeader(429)
		})
		_, err := Retry{h, 2, time.Millisecond}.Complete(context.Background(), Request{})
		if !errors.Is(err, ErrRateLimited) || errors.Is(err, ErrUnavailable) || calls.Load() != x.calls {
			t.Errorf("retry-after %q: got %v after %d calls", x.after, err, calls.Load())
		}
	}
}

func TestRejectedJSONIsAnUnusableReply(t *testing.T) {
	h, _ := handler(t, func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(400)
		fmt.Fprint(w, `{"error":{"code":"json_validate_failed","failed_generation":"{oops"}}`)
	})
	if resp, err := h.Complete(context.Background(), Request{JSONMode: true}); err != nil || resp.Text != "{oops" {
		t.Errorf("got %+v, %v", resp, err)
	}
	if _, err := h.Complete(context.Background(), Request{}); err == nil {
		t.Error("without JSON mode a 400 is our mistake and must stop the run")
	}
}

type constant Response

func (c constant) Complete(context.Context, Request) (Response, error) { return Response(c), nil }

func TestPacer(t *testing.T) {
	const window = 200 * time.Millisecond
	for name, x := range map[string]struct {
		limit   config.RateLimit
		calls   int
		windows int // full windows that must pass
	}{
		"no limit":      {config.RateLimit{}, 50, 0},
		"requests":      {config.RateLimit{RequestsPerMinute: 2}, 5, 2},
		"actual tokens": {config.RateLimit{TokensPerMinute: 100}, 5, 1}, // 20 used per call, 30 estimated: 4 fit
		"huge call":     {config.RateLimit{TokensPerMinute: 1}, 2, 1},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			p := NewPacer(constant{InputTokens: 15, OutputTokens: 5}, x.limit, window)
			start := time.Now()
			for range x.calls {
				if _, err := p.Complete(context.Background(), Request{MaxTokens: 30}); err != nil {
					t.Fatal(err)
				}
			}
			if took := time.Since(start); took < time.Duration(x.windows)*window || took > time.Duration(x.windows+1)*window {
				t.Errorf("took %v, want between %d and %d windows", took, x.windows, x.windows+1)
			}
		})
	}
}
