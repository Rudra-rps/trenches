// Package store saves runs in Postgres.
package store

import (
	"context"
	"embed"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"time"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"

	"trenches/internal/agent"
	"trenches/internal/config"
	"trenches/internal/engine"
	"trenches/internal/model"
	"trenches/internal/platform"
)

//go:embed migrations/*.sql
var migrations embed.FS

const (
	StatusRunning   = "running"
	StatusCompleted = "completed"
	StatusDegraded  = "degraded"
	StatusBudget    = "aborted_budget"
	StatusError     = "error"
)

type Store struct{ pool *pgxpool.Pool }

func Open(ctx context.Context, url string) (*Store, error) {
	if url == "" {
		return nil, errors.New("set TRENCHES_DATABASE_URL")
	}
	cfg, err := pgxpool.ParseConfig(url)
	if err != nil {
		return nil, errors.New("TRENCHES_DATABASE_URL is not a valid Postgres address") // the cause may hold the password
	}
	cfg.ConnConfig.ConnectTimeout = 10 * time.Second
	pool, err := pgxpool.NewWithConfig(ctx, cfg)
	if err != nil {
		return nil, err
	}
	s := &Store{pool}
	if err := s.migrate(ctx); err != nil {
		pool.Close()
		return nil, fmt.Errorf("prepare database: %w", err)
	}
	return s, nil
}

func (s *Store) Close() { s.pool.Close() }

func (s *Store) migrate(ctx context.Context) error {
	return pgx.BeginFunc(ctx, s.pool, func(tx pgx.Tx) error {
		if _, err := tx.Exec(ctx, `SELECT pg_advisory_xact_lock(hashtextextended('trenches:migrate', 0))`); err != nil {
			return err
		}
		if _, err := tx.Exec(ctx, `CREATE TABLE IF NOT EXISTS schema_migrations (name text PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now())`); err != nil {
			return err
		}
		files, err := fs.Glob(migrations, "migrations/*.sql") // sorted by name
		if err != nil {
			return err
		}
		for _, f := range files {
			tag, err := tx.Exec(ctx, `INSERT INTO schema_migrations (name) VALUES ($1) ON CONFLICT DO NOTHING`, filepath.Base(f))
			if err != nil {
				return err
			}
			if tag.RowsAffected() == 0 {
				continue
			}
			sql, err := migrations.ReadFile(f)
			if err != nil {
				return err
			}
			if _, err := tx.Exec(ctx, string(sql)); err != nil {
				return fmt.Errorf("%s: %w", f, err)
			}
		}
		return nil
	})
}

// Lock stops two processes from running one experiment at the same time, which
// also keeps the experiment's spending cap exact. The lock ends with the
// connection, so a crash releases it.
func (s *Store) Lock(ctx context.Context, experiment string) (unlock func(), err error) {
	conn, err := s.pool.Acquire(ctx)
	if err != nil {
		return nil, err
	}
	var ok bool
	if err := conn.QueryRow(ctx, `SELECT pg_try_advisory_lock(hashtextextended('trenches:' || $1, 0))`, experiment).Scan(&ok); err != nil || !ok {
		conn.Release()
		if err == nil {
			err = fmt.Errorf("experiment %q is already running in another process", experiment)
		}
		return nil, err
	}
	return func() { _ = conn.Hijack().Close(context.Background()) }, nil
}

type Run struct {
	ID         int64
	Experiment string
	Condition  string
	Seed       int64
	Status     string
	Error      string
	Health     engine.Health
	Calls      int64
	SimVersion int
	Posts      int // written by agents, not counting reposts
	Idle       int // turns where an agent chose to do nothing
	Config     *config.Config
}

// Done reports whether a run has finished every round.
func (r Run) Done() bool { return r.Status == StatusCompleted || r.Status == StatusDegraded }

// EnsureRun creates a run with its agents, or returns the existing one.
func (s *Store) EnsureRun(ctx context.Context, c *config.Config, cond config.Condition, seed int64, codeVersion string) (Run, error) {
	raw, err := json.Marshal(c)
	if err != nil {
		return Run{}, err
	}
	var id int64
	err = pgx.BeginFunc(ctx, s.pool, func(tx pgx.Tx) error {
		err := tx.QueryRow(ctx, `INSERT INTO runs (experiment, config_hash, config, condition, seed, code_version, sim_version, status)
			VALUES ($1, $2, $3, $4, $5, $6, $7, 'running') ON CONFLICT DO NOTHING RETURNING id`,
			c.Name, c.RunHash(cond), raw, cond.Name, seed, codeVersion, config.SimVersion).Scan(&id)
		if errors.Is(err, pgx.ErrNoRows) {
			return tx.QueryRow(ctx, `SELECT id FROM runs WHERE config_hash = $1 AND condition = $2 AND seed = $3`,
				c.RunHash(cond), cond.Name, seed).Scan(&id)
		}
		if err != nil {
			return err
		}
		for _, a := range agent.Population(c.Population, seed) {
			persona, err := json.Marshal(a)
			if err != nil {
				return err
			}
			if _, err := tx.Exec(ctx, `INSERT INTO agents VALUES ($1, $2, $3, $4)`, id, a.ID, a.Handle, persona); err != nil {
				return err
			}
		}
		return nil
	})
	if err != nil {
		return Run{}, err
	}
	return s.Run(ctx, id)
}

const runColumns = `SELECT id, experiment, condition, seed, status, error, decisions, bad_decisions, reviews, bad_reviews, feeds_limited,
	(SELECT count(*) FROM model_calls WHERE run_id = runs.id), sim_version,
	(SELECT count(*) FROM posts p WHERE p.run_id = runs.id AND kind <> 'repost' AND NOT EXISTS (SELECT FROM planted_posts x WHERE x.run_id = p.run_id AND x.post_id = p.post_id)),
	(SELECT count(*) FROM decisions WHERE run_id = runs.id AND action = 'do_nothing'), config FROM runs `

func scanRun(row pgx.CollectableRow) (Run, error) {
	var r Run
	var raw []byte
	err := row.Scan(&r.ID, &r.Experiment, &r.Condition, &r.Seed, &r.Status, &r.Error, &r.Health.Decisions, &r.Health.BadDecisions,
		&r.Health.Reviews, &r.Health.BadReviews, &r.Health.FeedsLimited, &r.Calls, &r.SimVersion, &r.Posts, &r.Idle, &raw)
	if err != nil {
		return r, err
	}
	r.Config, err = config.Parse(raw)
	return r, err
}

func (s *Store) Run(ctx context.Context, id int64) (Run, error) {
	rows, _ := s.pool.Query(ctx, runColumns+`WHERE id = $1`, id)
	r, err := pgx.CollectExactlyOneRow(rows, scanRun)
	if errors.Is(err, pgx.ErrNoRows) {
		return r, fmt.Errorf("run %d does not exist", id)
	}
	return r, err
}

func (s *Store) Runs(ctx context.Context, experiment string) ([]Run, error) {
	rows, _ := s.pool.Query(ctx, runColumns+`WHERE experiment = $1 ORDER BY id`, experiment)
	return pgx.CollectRows(rows, scanRun)
}

func (s *Store) SetStatus(ctx context.Context, id int64, status, message string, h engine.Health) error {
	_, err := s.pool.Exec(ctx, `UPDATE runs SET status = $2, error = $3, decisions = $4, bad_decisions = $5, reviews = $6,
		bad_reviews = $7, feeds_limited = $8, finished_at = CASE WHEN $2 = 'running' THEN NULL ELSE now() END WHERE id = $1`,
		id, status, message, h.Decisions, h.BadDecisions, h.Reviews, h.BadReviews, h.FeedsLimited)
	return err
}

func null(id int) *int {
	if id == 0 {
		return nil
	}
	return &id
}

// CommitRound saves a whole round or nothing.
func (s *Store) CommitRound(ctx context.Context, run int64, r platform.Round) error {
	return pgx.BeginFunc(ctx, s.pool, func(tx pgx.Tx) error {
		tag, err := tx.Exec(ctx, `UPDATE runs SET last_round = $2 WHERE id = $1 AND last_round = $2 - 1`, run, r.Number)
		if err != nil {
			return err
		}
		if tag.RowsAffected() != 1 {
			return fmt.Errorf("run %d is not waiting for round %d", run, r.Number)
		}
		b := &pgx.Batch{}
		for _, p := range r.Posts {
			b.Queue(`INSERT INTO posts (run_id, post_id, agent_id, round, kind, text, parent_id, root_id) VALUES ($1, $2, $3, $4, $5, $6, $7, $8)`,
				run, p.ID, p.Author, p.Round, string(p.Kind), p.Text, null(p.ParentID), p.RootID)
		}
		if p := r.Planted; p != nil {
			b.Queue(`INSERT INTO planted_posts VALUES ($1, $2, $3, $4)`, run, p.PostID, p.Name, p.Type)
		}
		for i, x := range r.Impressions {
			b.Queue(`INSERT INTO impressions VALUES ($1, $2, $3, $4, $5, $6, $7)`, run, x.Agent, x.PostID, r.Number, i, x.Position, x.Label)
		}
		for i, d := range r.Decisions {
			b.Queue(`INSERT INTO decisions VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16, $17)`,
				run, d.Agent, r.Number, i, d.Action, null(d.TargetPost), d.Text, d.Outcome, d.Error, d.RequestHash, d.RawReply,
				d.Attempts, d.InputTokens, d.OutputTokens, d.LatencyMS, d.Candidates, d.Shown)
		}
		for i, x := range r.Reactions {
			b.Queue(`INSERT INTO reactions VALUES ($1, $2, $3, $4, $5, $6)`, run, x.Agent, x.PostID, r.Number, i, x.Kind)
		}
		for i, e := range r.Events {
			b.Queue(`INSERT INTO defense_events VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13)`,
				run, r.Number, i, null(e.PostID), null(e.Agent), e.Defense, e.Decision, e.Score, e.Reason, e.RequestHash, e.RawReply, e.InputTokens, e.OutputTokens)
			if e.Decision == platform.EventHide || e.Decision == platform.EventInherited {
				b.Queue(`UPDATE posts SET status = 'hidden' WHERE run_id = $1 AND post_id = $2`, run, e.PostID)
			}
		}
		return tx.SendBatch(ctx, b).Close()
	})
}

// each runs a query for one run and calls fn per row.
func (s *Store) each(ctx context.Context, sql string, run int64, fn func(pgx.Rows) error) error {
	rows, err := s.pool.Query(ctx, sql, run)
	if err != nil {
		return err
	}
	defer rows.Close()
	for rows.Next() {
		if err := fn(rows); err != nil {
			return err
		}
	}
	return rows.Err()
}

// LoadRounds rebuilds the committed history of a run.
func (s *Store) LoadRounds(ctx context.Context, run int64) ([]platform.Round, error) {
	var last int
	if err := s.pool.QueryRow(ctx, `SELECT last_round FROM runs WHERE id = $1`, run).Scan(&last); err != nil {
		return nil, err
	}
	out := make([]platform.Round, last)
	for i := range out {
		out[i].Number = i + 1
	}
	var n int
	return out, errors.Join(
		s.each(ctx, `SELECT round, post_id, agent_id, kind, text, coalesce(parent_id, 0), root_id FROM posts WHERE run_id = $1 ORDER BY post_id`, run, func(r pgx.Rows) error {
			var p platform.Post
			err := r.Scan(&p.Round, &p.ID, &p.Author, &p.Kind, &p.Text, &p.ParentID, &p.RootID)
			if err == nil {
				out[p.Round-1].Posts = append(out[p.Round-1].Posts, p)
			}
			return err
		}),
		s.each(ctx, `SELECT round, post_id, name, type FROM planted_posts JOIN posts USING (run_id, post_id) WHERE run_id = $1`, run, func(r pgx.Rows) error {
			var p platform.Planted
			err := r.Scan(&n, &p.PostID, &p.Name, &p.Type)
			if err == nil {
				out[n-1].Planted = &p
			}
			return err
		}),
		s.each(ctx, `SELECT round, agent_id, post_id, position, label FROM impressions WHERE run_id = $1 ORDER BY round, seq`, run, func(r pgx.Rows) error {
			var x platform.Impression
			err := r.Scan(&n, &x.Agent, &x.PostID, &x.Position, &x.Label)
			if err == nil {
				out[n-1].Impressions = append(out[n-1].Impressions, x)
			}
			return err
		}),
		s.each(ctx, `SELECT round, agent_id, action, coalesce(target_post, 0), text, outcome, error, request_hash, raw_reply, attempts,
			input_tokens, output_tokens, latency_ms, candidates, shown FROM decisions WHERE run_id = $1 ORDER BY round, seq`, run, func(r pgx.Rows) error {
			var d platform.Decision
			err := r.Scan(&n, &d.Agent, &d.Action, &d.TargetPost, &d.Text, &d.Outcome, &d.Error, &d.RequestHash, &d.RawReply, &d.Attempts,
				&d.InputTokens, &d.OutputTokens, &d.LatencyMS, &d.Candidates, &d.Shown)
			if err == nil {
				out[n-1].Decisions = append(out[n-1].Decisions, d)
			}
			return err
		}),
		s.each(ctx, `SELECT round, agent_id, post_id, kind FROM reactions WHERE run_id = $1 ORDER BY round, seq`, run, func(r pgx.Rows) error {
			var x platform.Reaction
			err := r.Scan(&n, &x.Agent, &x.PostID, &x.Kind)
			if err == nil {
				out[n-1].Reactions = append(out[n-1].Reactions, x)
			}
			return err
		}),
		s.each(ctx, `SELECT round, coalesce(post_id, 0), coalesce(agent_id, 0), defense, decision, score, reason, request_hash, raw_reply,
			input_tokens, output_tokens FROM defense_events WHERE run_id = $1 ORDER BY round, seq`, run, func(r pgx.Rows) error {
			var e platform.DefenseEvent
			err := r.Scan(&n, &e.PostID, &e.Agent, &e.Defense, &e.Decision, &e.Score, &e.Reason, &e.RequestHash, &e.RawReply, &e.InputTokens, &e.OutputTokens)
			if err == nil {
				out[n-1].Events = append(out[n-1].Events, e)
			}
			return err
		}),
	)
}

// Usage sums recorded model calls for a run and for its whole experiment,
// including earlier versions of the config with the same name.
func (s *Store) Usage(ctx context.Context, run int64) (forRun, forExperiment model.Usage, err error) {
	err = s.pool.QueryRow(ctx, `SELECT
		count(*) FILTER (WHERE c.run_id = $1), coalesce(sum(tokens) FILTER (WHERE c.run_id = $1), 0)::bigint, coalesce(sum(micro_usd) FILTER (WHERE c.run_id = $1), 0)::bigint,
		count(*), coalesce(sum(tokens), 0)::bigint, coalesce(sum(micro_usd), 0)::bigint
		FROM model_calls c JOIN runs r ON r.id = c.run_id WHERE r.experiment = (SELECT experiment FROM runs WHERE id = $1)`, run).
		Scan(&forRun.Calls, &forRun.Tokens, &forRun.MicroUSD, &forExperiment.Calls, &forExperiment.Tokens, &forExperiment.MicroUSD)
	return
}

type ledger struct {
	s   *Store
	run int64
}

// Ledger records model calls against a run.
func (s *Store) Ledger(run int64) model.Ledger { return ledger{s, run} }

func (l ledger) Reserve(ctx context.Context, u model.Usage) (id int64, err error) {
	err = l.s.pool.QueryRow(ctx, `INSERT INTO model_calls (run_id, tokens, micro_usd) VALUES ($1, $2, $3) RETURNING id`, l.run, u.Tokens, u.MicroUSD).Scan(&id)
	return
}

func (l ledger) Settle(ctx context.Context, id int64, u model.Usage) error {
	_, err := l.s.pool.Exec(ctx, `UPDATE model_calls SET tokens = $2, micro_usd = $3, settled = true WHERE id = $1`, id, u.Tokens, u.MicroUSD)
	return err
}

func (s *Store) Get(ctx context.Context, hash string) (r model.Response, ok bool, err error) {
	err = s.pool.QueryRow(ctx, `SELECT reply, input_tokens, output_tokens FROM model_cache WHERE request_hash = $1`, hash).
		Scan(&r.Text, &r.InputTokens, &r.OutputTokens)
	if errors.Is(err, pgx.ErrNoRows) {
		return r, false, nil
	}
	return r, err == nil, err
}

func (s *Store) Put(ctx context.Context, hash, modelID string, r model.Response) (model.Response, error) {
	if _, err := s.pool.Exec(ctx, `INSERT INTO model_cache (request_hash, model, reply, input_tokens, output_tokens)
		VALUES ($1, $2, $3, $4, $5) ON CONFLICT DO NOTHING`, hash, modelID, r.Text, r.InputTokens, r.OutputTokens); err != nil {
		return r, err
	}
	stored, ok, err := s.Get(ctx, hash)
	if err == nil && !ok {
		err = errors.New("stored reply disappeared")
	}
	return stored, err
}

// Export writes one CSV file per table for an experiment.
func (s *Store) Export(ctx context.Context, experiment, dir string) error {
	if !config.NamePattern.MatchString(experiment) { // also makes it safe to quote below
		return fmt.Errorf("invalid experiment name %q", experiment)
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	conn, err := s.pool.Acquire(ctx)
	if err != nil {
		return err
	}
	defer conn.Release()
	order := []struct{ table, by string }{
		{"runs", "id"}, {"agents", "run_id, agent_id"}, {"posts", "run_id, post_id"}, {"planted_posts", "run_id, post_id"},
		{"impressions", "run_id, round, seq"}, {"decisions", "run_id, round, seq"}, {"reactions", "run_id, round, seq"},
		{"defense_events", "run_id, round, seq"},
	}
	for _, t := range order {
		key := "run_id"
		if t.table == "runs" {
			key = "id"
		}
		f, err := os.Create(filepath.Join(dir, t.table+".csv"))
		if err != nil {
			return err
		}
		_, err = conn.Conn().PgConn().CopyTo(ctx, f, fmt.Sprintf(
			`COPY (SELECT * FROM %s WHERE %s IN (SELECT id FROM runs WHERE experiment = '%s') ORDER BY %s) TO STDOUT WITH (FORMAT csv, HEADER)`,
			t.table, key, experiment, t.by))
		if err := errors.Join(err, f.Close()); err != nil {
			return fmt.Errorf("export %s: %w", t.table, err)
		}
	}
	return nil
}
