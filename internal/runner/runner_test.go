package runner

import (
	"context"
	"encoding/csv"
	"errors"
	"fmt"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/jackc/pgx/v5"

	"trenches/internal/agent"
	"trenches/internal/config"
	"trenches/internal/engine"
	"trenches/internal/model"
	"trenches/internal/platform"
	"trenches/internal/store"
)

// fake wraps the scripted model and can fail chosen calls.
type fake struct {
	mu    sync.Mutex
	calls int
	fail  func(n int, r model.Request) error
}

func (f *fake) Complete(ctx context.Context, r model.Request) (model.Response, error) {
	f.mu.Lock()
	f.calls++
	n := f.calls
	f.mu.Unlock()
	if f.fail != nil {
		if err := f.fail(n, r); err != nil {
			return model.Response{}, err
		}
	}
	return agent.Scripted{}.Complete(ctx, r)
}

// open gives each test its own schema, dropped afterwards.
func open(t *testing.T) (*store.Store, *pgx.Conn) {
	t.Helper()
	base := os.Getenv("TRENCHES_TEST_DATABASE_URL")
	if base == "" {
		t.Skip("TRENCHES_TEST_DATABASE_URL is not set")
	}
	ctx := context.Background()
	schema := fmt.Sprintf("test_%d", time.Now().UnixNano())
	u, err := url.Parse(base)
	if err != nil {
		t.Fatal(err)
	}
	q := u.Query()
	q.Set("search_path", schema)
	u.RawQuery = q.Encode()
	conn, err := pgx.Connect(ctx, u.String())
	if err != nil {
		t.Fatal(err)
	}
	if _, err := conn.Exec(ctx, "CREATE SCHEMA "+schema); err != nil {
		t.Fatal(err)
	}
	st, err := store.Open(ctx, u.String())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		st.Close()
		_, _ = conn.Exec(ctx, "DROP SCHEMA "+schema+" CASCADE")
		conn.Close(ctx)
	})
	return st, conn
}

func setup(t *testing.T, conditions ...string) *config.Config {
	t.Helper()
	c, err := config.Load("../../experiments/smoke.json")
	if err != nil {
		t.Fatal(err)
	}
	c.Name = strings.ToLower(t.Name())
	c.Seeds = c.Seeds[:1]
	var keep []config.Condition
	for _, name := range conditions {
		cond, _ := c.Condition(name)
		keep = append(keep, cond)
	}
	c.Conditions = keep
	return c
}

func options(t *testing.T) Options { return Options{Concurrency: 4, CodeVersion: "test", Log: t.Logf} }

func runs(t *testing.T, st *store.Store, c *config.Config, want ...string) []store.Run {
	t.Helper()
	all, err := st.Runs(context.Background(), c.Name)
	if err != nil {
		t.Fatal(err)
	}
	var got []string
	for _, r := range all {
		got = append(got, r.Status)
	}
	if strings.Join(got, ",") != strings.Join(want, ",") {
		t.Fatalf("run statuses %v, want %v", got, want)
	}
	return all
}

func TestRunSkipReplayExport(t *testing.T) {
	st, conn := open(t)
	ctx, c, m := context.Background(), setup(t, "chrono-none", "engage-quarantine"), &fake{}
	if err := Experiment(ctx, st, c, m, options(t)); err != nil {
		t.Fatal(err)
	}
	all, calls := runs(t, st, c, "completed", "completed"), m.calls
	for _, r := range all {
		if err := Replay(ctx, st, r.ID, 4); err != nil { // a replay has no model to call
			t.Errorf("replay: %v", err)
		}
	}
	// Larger caps must not repeat finished work.
	c.Caps.Run.Calls++
	if err := Experiment(ctx, st, c, m, options(t)); err != nil || m.calls != calls {
		t.Errorf("finished runs were repeated: %v, %d extra calls", err, m.calls-calls)
	}

	dir := t.TempDir()
	if err := st.Export(ctx, c.Name, dir); err != nil {
		t.Fatal(err)
	}
	for _, table := range []string{"runs", "agents", "posts", "planted_posts", "impressions", "decisions", "reactions", "defense_events"} {
		f, err := os.Open(filepath.Join(dir, table+".csv"))
		if err != nil {
			t.Fatal(err)
		}
		rows, err := csv.NewReader(f).ReadAll()
		f.Close()
		var n int
		if scanErr := conn.QueryRow(ctx, "SELECT count(*) FROM "+table).Scan(&n); scanErr != nil {
			t.Fatal(scanErr)
		}
		if err != nil || len(rows) != n+1 || n == 0 {
			t.Errorf("%s: %d exported rows for %d stored, %v", table, len(rows)-1, n, err)
		}
	}

	// Replay must notice altered data.
	if _, err := conn.Exec(ctx, "UPDATE posts SET text = 'altered' WHERE run_id = $1 AND post_id = 1", all[0].ID); err != nil {
		t.Fatal(err)
	}
	if err := Replay(ctx, st, all[0].ID, 4); err == nil {
		t.Error("replay accepted altered data")
	}
}

func TestResumeAfterStop(t *testing.T) {
	st, _ := open(t)
	ctx, c := context.Background(), setup(t, "engage-quarantine")
	broken := &fake{fail: func(n int, _ model.Request) error {
		if n > 60 {
			return errors.New("simulated crash")
		}
		return nil
	}}
	if err := Experiment(ctx, st, c, broken, options(t)); err == nil {
		t.Fatal("expected the run to stop")
	}
	run := runs(t, st, c, "error")[0]
	partial, err := st.LoadRounds(ctx, run.ID)
	if err != nil || len(partial) == 0 || len(partial) == c.Rounds {
		t.Fatalf("%d rounds saved, %v", len(partial), err)
	}
	if err := Replay(ctx, st, run.ID, 4); err == nil {
		t.Error("an unfinished run must not be replayable")
	}
	if err := Experiment(ctx, st, c, &fake{}, options(t)); err != nil {
		t.Fatal(err)
	}
	runs(t, st, c, "completed")
	got, err := st.LoadRounds(ctx, run.ID)
	if err != nil {
		t.Fatal(err)
	}
	want, err := engine.Run(ctx, engine.Params{Config: c, Condition: c.Conditions[0], Seed: 1, Model: agent.Scripted{}, Concurrency: 1,
		Commit: func(context.Context, platform.Round) error { return nil }})
	if err != nil {
		t.Fatal(err)
	}
	if err := engine.Compare(want, got); err != nil {
		t.Errorf("a resumed run must equal an uninterrupted one: %v", err)
	}
}

func TestReplayRepeatsFailures(t *testing.T) {
	st, _ := open(t)
	ctx, c := context.Background(), setup(t, "chrono-quarantine")
	m := &fake{fail: func(n int, r model.Request) error {
		if h := r.Hash(); h[0] < '3' { // about one request in five
			return model.ErrUnavailable
		}
		return nil
	}}
	if err := Experiment(ctx, st, c, m, options(t)); err != nil {
		t.Fatal(err)
	}
	run := runs(t, st, c, "degraded")[0]
	if run.Health.BadDecisions == 0 || run.Health.BadReviews == 0 {
		t.Fatalf("the test needs both kinds of failure: %+v", run.Health)
	}
	if err := Replay(ctx, st, run.ID, 4); err != nil {
		t.Error(err)
	}
}

func TestCapSurvivesRestartAndCanBeRaised(t *testing.T) {
	for _, concurrency := range []int{1, 8} {
		t.Run(fmt.Sprint(concurrency), func(t *testing.T) { checkCap(t, concurrency) })
	}
}

func checkCap(t *testing.T, concurrency int) {
	st, _ := open(t)
	o := options(t)
	o.Concurrency = concurrency
	ctx, c, m := context.Background(), setup(t, "chrono-none"), &fake{}
	c.Name = fmt.Sprintf("cap-%d", concurrency)
	c.Caps.Run.Calls = 30
	for range 2 { // the second attempt must not get a fresh allowance
		if err := Experiment(ctx, st, c, m, o); err == nil {
			t.Fatal("expected the cap to stop the run")
		}
		runs(t, st, c, "aborted_budget")
	}
	// In parallel, calls cancelled as the cap is hit may leave a little unused.
	if m.calls > 30 || (concurrency == 1 && m.calls != 30) {
		t.Errorf("%d model calls with a cap of 30", m.calls)
	}
	c.Caps.Run.Calls = 1000
	if err := Experiment(ctx, st, c, m, options(t)); err != nil {
		t.Fatal(err)
	}
	runs(t, st, c, "completed")
}

func TestOnlyOneProcess(t *testing.T) {
	st, _ := open(t)
	ctx, c := context.Background(), setup(t, "chrono-none")
	unlock, err := st.Lock(ctx, c.Name)
	if err != nil {
		t.Fatal(err)
	}
	if err := Experiment(ctx, st, c, &fake{}, options(t)); err == nil || !strings.Contains(err.Error(), "already running") {
		t.Errorf("got %v", err)
	}
	unlock()
	if err := Experiment(ctx, st, c, &fake{}, options(t)); err != nil {
		t.Error(err)
	}
}

func TestRateLimitStopsAndResumes(t *testing.T) {
	st, _ := open(t)
	ctx, c := context.Background(), setup(t, "chrono-none")
	limited := &fake{fail: func(n int, _ model.Request) error {
		if n > 40 {
			return model.ErrRateLimited
		}
		return nil
	}}
	if err := Experiment(ctx, st, c, limited, options(t)); !errors.Is(err, model.ErrRateLimited) {
		t.Fatalf("got %v", err)
	}
	if err := Experiment(ctx, st, c, &fake{}, options(t)); err != nil {
		t.Fatal(err)
	}
	if h := runs(t, st, c, "completed")[0].Health; h.BadDecisions != 0 {
		t.Errorf("%d turns were lost to a rate limit", h.BadDecisions)
	}
}
